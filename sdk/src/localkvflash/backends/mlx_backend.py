"""Apple Silicon MLX Backend for LocalKVFlash.

Universal model-agnostic backend supporting all Top-10 open-source LLM families and
127+ mlx-lm architectures (GQA, MLA, MoE, SWA/Rotating, Chunked/iRoPE, Linear/SSM
hybrids, and VLM wrappers) with tiered RAM/SSD KV/State caching and cold-table offloading.
"""

from __future__ import annotations

import importlib.metadata
import json
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.models as mlx_models
from mlx_lm.models.cache import CacheList, KVCache, QuantizedKVCache, make_prompt_cache
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import (
    _get_classes,
    infer_quant_config,
    load_config,
    load_model as mlx_load_model,
    maybe_set_recommended_wired_limit,
)

from localkvflash.backends.accelerators import (
    AsyncPipelineAccelerator,
    DFlash2Accelerator,
    Eagle3Accelerator,
    NativeMTPAccelerator,
    PromptLookupAccelerator,
    StandardDraftAccelerator,
    async_decode_loop,
    load_accelerator,
    tap_target_layers,
)
from localkvflash.backends.accelerators.dflash2 import (
    _get_target_components,
    forward_target_with_hidden,
)
from localkvflash.backends.base import CacheBackend, GenerationMetrics, GenerationResult
from localkvflash.config import LFConfig
from localkvflash.core.cold_table_store import (
    ColdTableHandle,
    detect_offloadable_cold_tables,
    install_cold_table_offloading,
)
from localkvflash.core.fingerprint import compute_model_fingerprint
from localkvflash.core.model_compat import (
    ModelArchProfile,
    inspect_model_architecture,
    resolve_family_spec,
    resolve_safe_kv_group_size,
)
from localkvflash.core.profiles import ModelProfile, collect_mlx_remappings, match_profile
from localkvflash.core.scheduler import TieredCacheScheduler
from localkvflash.core.self_probe import ProbeReport, run_mlx_self_probe


def _sample_next_token_mx(logits: mx.array, temperature: float, top_p: float) -> mx.array:
    """Return un-evaluated MLX scalar token array for ``mx.async_eval`` pipelining."""
    last = logits[:, -1, :] if logits.ndim == 3 else logits
    if temperature <= 0.0:
        return mx.argmax(last, axis=-1)[0]
    scaled = last.astype(mx.float32) / float(temperature)
    probs = mx.softmax(scaled, axis=-1)
    if 0.0 < top_p < 1.0:
        sorted_idx = mx.argsort(-probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, sorted_idx, axis=-1)
        cum_probs = mx.cumsum(sorted_probs, axis=-1)
        mask = cum_probs - sorted_probs <= top_p
        filtered = mx.where(mask, sorted_probs, 0.0)
        filtered = filtered / (mx.sum(filtered, axis=-1, keepdims=True) + 1e-12)
        choice = mx.random.categorical(mx.log(filtered + 1e-12))[0]
        return sorted_idx[0, choice]
    return mx.random.categorical(mx.log(probs + 1e-12))[0]


def _sample_next_token(logits: mx.array, temperature: float, top_p: float) -> int:
    """Sample next token ID from last-step logits `(1, vocab)` or `(1, seq, vocab)`."""
    return int(_sample_next_token_mx(logits, temperature=temperature, top_p=top_p).item())


class MLXBackend(CacheBackend):
    """Deeply optimized Apple Silicon MLX backend with tiered SSD KV/State caching."""

    name = "mlx"

    def __init__(
        self,
        config: LFConfig,
        scheduler: Optional[TieredCacheScheduler] = None,
        prefill_step_size: int = 512,
        kv_group_size: int = 64,
        kv_bits: int = 8,
    ) -> None:
        self.config = config
        self.prefill_step_size = max(64, prefill_step_size)
        self.kv_group_size = kv_group_size
        self.kv_bits = kv_bits

        self.scheduler = scheduler or TieredCacheScheduler(
            config=config,
            on_ram_evict=self.clear_device_cache,
            as_mlx=True,
        )

        self.model: Any = None
        self.tokenizer: Any = None
        self.model_path: Optional[Path] = None
        self.model_config: dict[str, Any] = {}
        self._fingerprint: str = ""
        self._eos_token_ids: set[int] = set()
        self._native_q8_enabled: bool = False
        self._cold_table_stores: list[ColdTableHandle] = []
        self.arch_profile: Optional[ModelArchProfile] = None
        self.active_profile: Optional[ModelProfile] = None
        self.probe_report: Optional[ProbeReport] = None
        self._quantize_cache_list_indices: tuple[int, ...] = (0,)
        self.accelerator: Any = PromptLookupAccelerator()
        self.draft_model_path: Optional[Path] = None

    def attach_draft_model(
        self,
        draft_path: str | Path | None,
        *,
        num_draft_tokens: int = 3,
        dflash_block_size: int | None = None,
        enable_prompt_lookup: bool = True,
    ) -> dict[str, Any]:
        """Attach an open-source speculative draft (DFlash2/DFlash/EAGLE-3/Standard) or auto zero-VRAM tier."""
        with self.scheduler.inference_lock:
            if not draft_path:
                self.draft_model_path = None
                self.accelerator = load_accelerator(
                    None,
                    target_model=self.model,
                    target_model_path=self.model_path,
                    enable_prompt_lookup=enable_prompt_lookup,
                    auto_stack=True,
                )
                self.clear_device_cache()
                return self.accelerator_info()
            p = Path(draft_path).expanduser().resolve()
            self.accelerator = load_accelerator(
                p,
                target_model=self.model,
                target_model_path=self.model_path,
                num_draft_tokens=num_draft_tokens,
                dflash_block_size=dflash_block_size,
                enable_prompt_lookup=enable_prompt_lookup,
                auto_stack=True,
            )
            self.draft_model_path = p if getattr(self.accelerator, "draft_path", None) or isinstance(self.accelerator, StandardDraftAccelerator) else None
            return self.accelerator_info()

    def accelerator_info(self) -> dict[str, Any]:
        if self.accelerator is None:
            return {"mode": "async_eval", "draft_model": None}
        return self.accelerator.status()

    def unload_model(self) -> None:
        """Eject currently loaded model & draft weights, immediately returning 100% RAM."""
        with self.scheduler.inference_lock:
            self.scheduler.evict_all_hot(persist=True)
            for store in self._cold_table_stores:
                store.close()
            self._cold_table_stores.clear()
            self.model = None
            self.tokenizer = None
            self.model_path = None
            self.model_config = {}
            self._fingerprint = ""
            self._eos_token_ids = set()
            self.arch_profile = None
            self.active_profile = None
            self.probe_report = None
            self.accelerator = AsyncPipelineAccelerator()
            self.draft_model_path = None
            self.clear_device_cache()

    def _register_remappings(self) -> None:
        remapping = getattr(mlx_models, "MODEL_REMAPPING", {})
        # Apply remappings from built-in and external ~/.localkvflash/profiles/*.yaml
        try:
            import pkgutil

            mods = {m.name for m in pkgutil.iter_modules(mlx_models.__path__)}
            for src_type, dst_mod in collect_mlx_remappings().items():
                if dst_mod in mods and src_type not in remapping:
                    remapping[src_type] = dst_mod
            if "qwen4_exp" in mods and "qwen4_moe" not in remapping:
                remapping["qwen4_moe"] = "qwen4_exp"
        except Exception:
            pass

    def load(self, model_path: str) -> None:
        """Load any mlx-lm open-source model with automatic cold-table offloading & wired limit tuning."""
        self._register_remappings()
        maybe_set_recommended_wired_limit()

        root = Path(model_path).expanduser().resolve()
        self.model_path = root
        index_file = root / "model.safetensors.index.json"

        use_selective_loader = False
        weight_map: dict[str, str] = {}
        if index_file.exists():
            idx_data = json.loads(index_file.read_text(encoding="utf-8"))
            weight_map = idx_data.get("weight_map", {})
            unique_files = set(weight_map.values())
            # Custom shard names (not matched by mlx-lm's `model*.safetensors` glob) require index loading
            has_custom_shards = any(not fn.startswith("model") for fn in unique_files)
            has_cold_tables = False
            if self.config.memory.offload_cold_tables:
                detected = detect_offloadable_cold_tables(root, weight_map)
                has_cold_tables = bool(detected["sharded"] or detected["single_per_layer"])
            use_selective_loader = has_custom_shards or has_cold_tables

        if use_selective_loader:
            cfg = load_config(root)
            model_class, model_args_class = _get_classes(config=cfg)
            model_args = model_args_class.from_dict(cfg)
            model = model_class(model_args)

            # Phase 2A: Model-agnostic offloading of giant sparse lookup tables (>= 512 MiB) to SSD
            offloaded_keys: set[str] = set()
            if self.config.memory.offload_cold_tables:
                self._cold_table_stores = install_cold_table_offloading(
                    model=model,
                    model_dir=root,
                    weight_map=weight_map,
                    quantization=cfg.get("quantization"),
                    direct_io=self.config.ssd.direct_io,
                    max_cached_rows=self.config.memory.cold_table_cache_rows,
                )
                for s in self._cold_table_stores:
                    offloaded_keys.update(s.offloaded_keys)

            # Load only non-offloaded safetensors weights
            needed_keys_by_file: dict[str, set[str]] = {}
            for k, wf in weight_map.items():
                if k in offloaded_keys:
                    continue
                needed_keys_by_file.setdefault(wf, set()).add(k)

            weights: dict[str, mx.array] = {}
            for wf in sorted(needed_keys_by_file):
                loaded = mx.load(str(root / wf))
                keep = needed_keys_by_file[wf]
                if len(keep) == len(loaded):
                    weights.update(loaded)
                else:
                    for k in keep:
                        if k in loaded:
                            weights[k] = loaded[k]
                del loaded

            # Preserve mlx-lm VLM/language_model prefix folding detection (e.g. `.ngram_embedding.shards.` check)
            dummy_fold_key: Optional[str] = None
            if offloaded_keys:
                sample_k = sorted(offloaded_keys)[0]
                if sample_k.startswith(("language_model.", "model.language_model.")):
                    dummy_fold_key = f"{sample_k}._lkvf_fold_marker"
                    weights[dummy_fold_key] = mx.zeros((1,), dtype=mx.uint8)

            if hasattr(model, "sanitize"):
                weights = model.sanitize(weights)

            if dummy_fold_key is not None:
                weights.pop(dummy_fold_key, None)
                if dummy_fold_key.startswith("language_model."):
                    weights.pop(dummy_fold_key[len("language_model.") :], None)
                elif dummy_fold_key.startswith("model.language_model."):
                    weights.pop("model." + dummy_fold_key[len("model.language_model.") :], None)

            # Drop verified-identity (=1.0) ngram_embedding.weight_scale exported by some QAT checkpoints
            for k in [k for k in weights if k.endswith("ngram_embedding.weight_scale")]:
                val = weights[k]
                mx.eval(val)
                if float(mx.max(mx.abs(val - 1.0)).item()) < 1e-6:
                    weights.pop(k)

            quantization = cfg.get("quantization")
            if quantization is not None:

                def class_predicate(p: str, m: Any) -> Any:
                    if p in quantization:
                        return quantization[p]
                    if f"language_model.{p}" in quantization:
                        return quantization[f"language_model.{p}"]
                    if not hasattr(m, "to_quantized"):
                        return False
                    if f"{p}.scales" not in weights:
                        return False
                    return infer_quant_config(p, m, weights)

                nn.quantize(
                    model,
                    group_size=quantization["group_size"],
                    bits=quantization["bits"],
                    mode=quantization.get("mode", "affine"),
                    class_predicate=class_predicate,
                )

            model.load_weights(list(weights.items()), strict=True)
            del weights
            mx.eval(model.parameters())
            mx.clear_cache()
            model.eval()
            tokenizer = load_tokenizer(root, eos_token_ids=cfg.get("eos_token_id"))
            self.model = model
            self.tokenizer = tokenizer
            self.model_config = cfg
        else:
            # Universal path: delegates directly to mlx_lm.utils.load_model supporting all 127+ models
            # (Qwen, DeepSeek, Llama 3/4, Gemma 2/3/4, Mistral, GLM, Phi, MiniMax, Kimi, GPT-OSS, VLMs,
            #  MXFP4/MXFP8/FP8/AWQ/GPTQ/NVFP4/BitNet checkpoints).
            model, cfg = mlx_load_model(root, lazy=False)
            mx.clear_cache()
            tokenizer = load_tokenizer(root, eos_token_ids=cfg.get("eos_token_id"))
            self.model = model
            self.tokenizer = tokenizer
            self.model_config = cfg

        # Resolve EOS tokens (supports both top-level and VLM text_config)
        eos_sources = [
            self.model_config.get("eos_token_id"),
            self.model_config.get("text_config", {}).get("eos_token_id"),
        ]
        self._eos_token_ids = set()
        for eos in eos_sources:
            if isinstance(eos, int):
                self._eos_token_ids.add(eos)
            elif isinstance(eos, list):
                self._eos_token_ids |= {int(x) for x in eos}
        if hasattr(self.tokenizer, "eos_token_ids") and self.tokenizer.eos_token_ids:
            self._eos_token_ids |= {int(x) for x in self.tokenizer.eos_token_ids}
        elif getattr(self.tokenizer, "eos_token_id", None) is not None:
            self._eos_token_ids.add(int(self.tokenizer.eos_token_id))

        # Match declarative YAML profile (built-in + external ~/.localkvflash/profiles/)
        m_type = str(self.model_config.get("model_type", "unknown"))
        self.active_profile = match_profile(m_type, explicit_profile=self.config.hardware.profile)
        if self.active_profile is not None:
            self._quantize_cache_list_indices = self.active_profile.quantize_cache_list_sub_indices

        # Decide native 8-bit QuantizedKVCache usage + verify head_dim divisibility across any model
        qmode = self.config.effective_kv_quantization()
        if self.active_profile is not None and self.active_profile.quantize_kv is False:
            qmode = "none"
        if qmode == "native_q8":
            safe_gs = resolve_safe_kv_group_size(self.model_config, preferred=self.kv_group_size)
            if safe_gs is not None:
                self.kv_group_size = safe_gs
                self._native_q8_enabled = True
            else:
                self._native_q8_enabled = False
                qmode = "int8"
        else:
            self._native_q8_enabled = False

        try:
            mlx_lm_ver = importlib.metadata.version("mlx-lm")
        except importlib.metadata.PackageNotFoundError:
            mlx_lm_ver = "unknown"

        self._fingerprint = compute_model_fingerprint(
            model_path=root,
            quant_mode=qmode,
            backend_name=self.name,
            backend_version=mlx_lm_ver,
            extra={
                "block_tokens": str(self.config.ssd.block_tokens),
                "kv_bits": str(self.kv_bits if self._native_q8_enabled else 0),
                "kv_group_size": str(self.kv_group_size if self._native_q8_enabled else 0),
            },
        )

        # First-load Self-Probe for unknown / future open-source architectures
        if resolve_family_spec(m_type) is None:
            self.probe_report = run_mlx_self_probe(
                model=self.model,
                model_fp=self._fingerprint,
                model_type=m_type,
                make_cache_fn=self.make_empty_cache,
                codecs=self.scheduler.codecs,
                index=self.scheduler.index,
                requested_quant_mode=qmode,
            )
            if not self.probe_report.native_q8_ok and self._native_q8_enabled:
                self._native_q8_enabled = False
                qmode = self.probe_report.recommended_quant_mode
                self._fingerprint = compute_model_fingerprint(
                    model_path=root,
                    quant_mode=qmode,
                    backend_name=self.name,
                    backend_version=mlx_lm_ver,
                    extra={
                        "block_tokens": str(self.config.ssd.block_tokens),
                        "kv_bits": "0",
                        "kv_group_size": "0",
                    },
                )

        # Introspect runtime prompt_cache structure to produce a universal ModelArchProfile
        sample_cache = self.make_empty_cache()
        self.arch_profile = inspect_model_architecture(
            model=self.model,
            model_config=self.model_config,
            prompt_cache=sample_cache,
            codecs=self.scheduler.codecs,
            native_kv_quant_enabled=self._native_q8_enabled,
            kv_group_size=self.kv_group_size,
            kv_bits=self.kv_bits,
            cold_tables_offloaded_bytes=sum(s.total_bytes_offloaded for s in self._cold_table_stores),
            cold_table_names=[s.table_name for s in self._cold_table_stores],
        )

        # Materialize any lazy model buffers (e.g. Gemma 4 RoPE / softcap / MoE tables) on the
        # loading thread so subsequent FastAPI/anyio worker threads never hit MLX cross-thread
        # "There is no Stream(gpu, 1) in current thread" errors.
        try:
            _warm_cache = self.make_empty_cache()
            _warm_out = self.model(mx.array([[1]], dtype=mx.int32), cache=_warm_cache)
            mx.eval(_warm_out)
            del _warm_out, _warm_cache
            mx.clear_cache()
        except Exception:
            pass

        # Auto-select zero-VRAM accelerator (Built-in MTP if present -> PromptLookup+async_eval)
        # External drafts (DFlash2/DFlash/EAGLE-3/Standard) can override via attach_draft_model().
        if self.draft_model_path is None:
            self.accelerator = load_accelerator(
                None,
                target_model=self.model,
                target_model_path=self.model_path,
                enable_prompt_lookup=True,
                auto_stack=True,
            )

    def architecture_info(self) -> dict[str, Any]:
        if self.arch_profile is None:
            return {"backend": self.name}
        info = self.arch_profile.to_dict()
        info["backend"] = self.name
        if self.active_profile is not None:
            info["profile"] = self.active_profile.name
        if self.probe_report is not None:
            info["self_probe"] = self.probe_report.to_dict()
        return info

    def cold_table_summary(self) -> dict[str, Any]:
        return {
            "tables": [s.stats() for s in self._cold_table_stores],
            "total_bytes_offloaded": sum(s.total_bytes_offloaded for s in self._cold_table_stores),
        }

    def model_fingerprint(self) -> str:
        if not self._fingerprint:
            raise RuntimeError("Model not loaded yet")
        return self._fingerprint

    def make_empty_cache(self) -> list[Any]:
        if self.model is None:
            raise RuntimeError("Model not loaded yet")
        caches = make_prompt_cache(self.model)
        if self._native_q8_enabled:
            caches = self._convert_to_native_q8(caches)
        return caches

    def _convert_to_native_q8(self, caches: list[Any]) -> list[Any]:
        """Enable native 8-bit QuantizedKVCache on main KV layers while preserving Indexer/State."""
        out: list[Any] = []
        for lc in caches:
            if isinstance(lc, CacheList):
                new_subs = []
                for s_idx, sub in enumerate(lc.caches):
                    if s_idx in self._quantize_cache_list_indices and isinstance(sub, KVCache):
                        if sub.offset == 0:
                            new_subs.append(
                                QuantizedKVCache(group_size=self.kv_group_size, bits=self.kv_bits)
                            )
                        else:
                            new_subs.append(
                                sub.to_quantized(group_size=self.kv_group_size, bits=self.kv_bits)
                            )
                    else:
                        new_subs.append(sub)
                lc.caches = new_subs
                out.append(lc)
            elif isinstance(lc, KVCache):
                if lc.offset == 0:
                    out.append(QuantizedKVCache(group_size=self.kv_group_size, bits=self.kv_bits))
                else:
                    out.append(lc.to_quantized(group_size=self.kv_group_size, bits=self.kv_bits))
            else:
                out.append(lc)
        return out

    def clear_device_cache(self) -> None:
        mx.clear_cache()

    def active_memory_bytes(self) -> int:
        return int(mx.get_active_memory())

    def encode_messages(
        self,
        messages: Sequence[dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> list[int]:
        if self.tokenizer is None:
            raise RuntimeError("Model not loaded yet")
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            ids = self.tokenizer.apply_chat_template(
                list(messages),
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
            if isinstance(ids, str):
                return list(self.tokenizer.encode(ids))
            return [int(x) for x in ids]
        # Plain text fallback
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        if add_generation_prompt:
            parts.append("assistant:")
        return self.encode_text("\n".join(parts))

    def encode_text(self, text: str) -> list[int]:
        if self.tokenizer is None:
            raise RuntimeError("Model not loaded yet")
        return [int(x) for x in self.tokenizer.encode(text)]

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        if self.tokenizer is None:
            raise RuntimeError("Model not loaded yet")
        return str(self.tokenizer.decode(list(token_ids)))

    def prefill_only(
        self,
        session_id: str,
        prompt_tokens: Sequence[int],
        boundary_kind: str = "turn_end",
        persist: bool = True,
        title: str = "",
    ) -> tuple[mx.array, GenerationMetrics]:
        """Run prefix restore + chunked prefill and return last-token logits + metrics."""
        if self.model is None:
            raise RuntimeError("Model not loaded yet")

        tokens = [int(t) for t in prompt_tokens]
        if not tokens:
            raise ValueError("prompt_tokens must not be empty")

        with self.scheduler.inference_lock:
            self.scheduler.touch_activity()
            t_start = time.perf_counter()
            res = self.scheduler.restore_prefix(
                session_id=session_id,
                model_fp=self._fingerprint,
                token_ids=tokens,
                make_empty_cache_fn=self.make_empty_cache,
            )
            prompt_cache = res.prompt_cache
            assert prompt_cache is not None
            matched = res.matched_tokens

            # Edge case: 100% of prompt_tokens matched -> we need logits for the final token.
            # If matched == len(tokens), evaluate the last token only if needed; otherwise prefill remaining.
            t_pf0 = time.perf_counter()
            remaining = tokens[matched:]
            if not remaining:
                # Already cached up to the exact final token: re-evaluate 0 tokens is impossible for logits
                # unless we feed a single dummy/last token; callers expecting next-token logits should include >=1 new token.
                # For safety, if cache is empty or caller passed exact same prompt, feed last token on a fresh step only if cache offset == 0.
                logits = self.model(mx.array([[tokens[-1]]]), cache=prompt_cache)
                mx.eval(logits)
                tokens_after = list(tokens) + [tokens[-1]]
                prefill_count = 1
            else:
                logits = None
                step = self.prefill_step_size
                for off in range(0, len(remaining), step):
                    chunk = remaining[off : off + step]
                    x = mx.array(chunk)[None, :]
                    logits = self.model(x, cache=prompt_cache)
                    mx.eval(logits)
                tokens_after = list(tokens)
                prefill_count = len(remaining)
            pf_sec = time.perf_counter() - t_pf0
            ttft = time.perf_counter() - t_start

            self.scheduler.register_hot_session(
                session_id=session_id,
                model_fp=self._fingerprint,
                token_ids=tokens_after,
                prompt_cache=prompt_cache,
                title=title,
            )
            if persist:
                self.scheduler.persist_session(session_id, boundary_kind=boundary_kind)

            metrics = GenerationMetrics(
                session_id=session_id,
                restore_source=res.source,
                total_prompt_tokens=len(tokens),
                matched_tokens=matched,
                prefill_tokens=prefill_count,
                decode_tokens=0,
                restore_io_seconds=res.io_seconds,
                restore_decode_seconds=res.decode_seconds,
                prefill_seconds=pf_sec,
                ttft_seconds=ttft,
                decode_seconds=0.0,
                decode_tps=0.0,
                bytes_read=res.bytes_read,
                active_memory_bytes=self.active_memory_bytes(),
            )
            assert logits is not None
            return logits, metrics

    def stream_generate(
        self,
        session_id: str,
        prompt_tokens: Sequence[int],
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        persist_after_turn: bool = True,
        title: str = "",
        persist_async: bool = False,
        cancel_event: Optional[threading.Event] = None,
        prefix_boundary_tokens: int = 0,
    ) -> Iterator[tuple[str, Optional[GenerationMetrics]]]:
        """Restore prefix from RAM/SSD, chunked-prefill delta, accelerated decode, and persist turn."""
        if self.model is None:
            raise RuntimeError("Model not loaded yet")

        tokens = [int(t) for t in prompt_tokens]
        if not tokens:
            raise ValueError("prompt_tokens must not be empty")

        with self.scheduler.inference_lock:
            self.scheduler.touch_activity()
            t_start = time.perf_counter()
            res = self.scheduler.restore_prefix(
                session_id=session_id,
                model_fp=self._fingerprint,
                token_ids=tokens,
                make_empty_cache_fn=self.make_empty_cache,
            )
            prompt_cache = res.prompt_cache
            assert prompt_cache is not None
            matched = res.matched_tokens
            remaining = tokens[matched:]

            use_dflash2 = (
                isinstance(self.accelerator, DFlash2Accelerator)
                and self.accelerator.can_accelerate(self.model, prompt_cache)
            )
            use_mtp = (
                not use_dflash2
                and isinstance(self.accelerator, NativeMTPAccelerator)
                and self.accelerator.can_accelerate(self.model, prompt_cache)
            )
            use_eagle3 = (
                not use_dflash2
                and not use_mtp
                and isinstance(self.accelerator, Eagle3Accelerator)
                and self.accelerator.can_accelerate(self.model, prompt_cache)
            )
            use_std_draft = (
                not use_dflash2
                and not use_mtp
                and not use_eagle3
                and isinstance(self.accelerator, StandardDraftAccelerator)
                and self.accelerator.can_accelerate(prompt_cache)
            )
            use_prompt_lookup = (
                not use_dflash2
                and not use_mtp
                and not use_eagle3
                and not use_std_draft
                and isinstance(self.accelerator, PromptLookupAccelerator)
                and self.accelerator.can_accelerate(self.model, prompt_cache)
            )

            active_accel_mode = (
                self.accelerator.mode
                if (use_dflash2 or use_mtp or use_eagle3 or use_std_draft or use_prompt_lookup)
                else "async_eval"
            )

            sample_mx = lambda lg: _sample_next_token_mx(lg, temperature=temperature, top_p=top_p)

            # Chunked prefill for uncached suffix
            t_pf0 = time.perf_counter()
            logits = None
            dflash_hidden: Optional[mx.array] = None
            mtp_hidden: Optional[mx.array] = None
            eagle3_hidden: Optional[mx.array] = None
            prefill_count = 0

            # Shared Agent `system + tools` boundary checkpointing:
            # If a clean system+tools prefix exists inside `remaining` (>= 128 tok),
            # pause chunked prefill exactly at `prefix_boundary_tokens` and persist a
            # reusable `system_prompt` checkpoint so future sessions skip re-prefilling it!
            save_sys_boundary = (
                persist_after_turn
                and 128 <= prefix_boundary_tokens < len(tokens)
                and matched < prefix_boundary_tokens
            )

            def _eval_prefill_span(
                span_tokens: list[int],
                capture_final_hidden: bool,
            ) -> tuple[mx.array, Optional[mx.array], Optional[mx.array], Optional[mx.array], int]:
                nonlocal logits
                df_h = None
                m_h = None
                e3_h = None
                cnt = 0
                step = self.prefill_step_size
                for off in range(0, len(span_tokens), step):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    chunk = span_tokens[off : off + step]
                    is_last = capture_final_hidden and ((off + step) >= len(span_tokens))
                    x = mx.array(chunk)[None, :]
                    if is_last and use_dflash2:
                        logits, df_h, _ = forward_target_with_hidden(
                            self.model,
                            x,
                            prompt_cache,
                            self.accelerator.cfg.target_layer_ids,
                            capture_rollback=False,
                            hyper_collapse_mode=self.accelerator.hyper_collapse_mode,
                            layer_index_offset=self.accelerator.layer_index_offset,
                        )
                        mx.eval(logits, df_h)
                    elif is_last and use_mtp:
                        inner_m, _, _ = _get_target_components(self.model)
                        last_idx = len(inner_m.layers) - 1
                        logits, cap_m, _ = tap_target_layers(
                            self.model, x, prompt_cache, [last_idx], capture_rollback=False
                        )
                        m_h = cap_m[last_idx]
                        mx.eval(logits, m_h)
                    elif is_last and use_eagle3:
                        aux_ids = self.accelerator.cfg.aux_layer_ids
                        logits, cap_e, _ = tap_target_layers(
                            self.model, x, prompt_cache, aux_ids, capture_rollback=False
                        )
                        e3_h = mx.concatenate([cap_e[i] for i in aux_ids], axis=-1)
                        mx.eval(logits, e3_h)
                    else:
                        logits = self.model(x, cache=prompt_cache)
                        mx.eval(logits)
                    cnt += len(chunk)
                return logits, df_h, m_h, e3_h, cnt

            if use_std_draft:
                # StandardDraftAccelerator handles prefill of remaining tokens internally
                pf_sec = 0.0
                ttft = time.perf_counter() - t_start
                prefill_count = len(remaining)
                generated: list[int] = []
                full_tokens = list(tokens)
                prev_text = ""
                t_dec0 = time.perf_counter()
                tok_iter = self.accelerator.decode_loop(
                    target_model=self.model,
                    target_cache=prompt_cache,
                    prompt_suffix_tokens=remaining or tokens[-1:],
                    sample_fn=sample_mx,
                    max_tokens=max_tokens,
                    eos_token_ids=self._eos_token_ids,
                    cancel_event=cancel_event,
                )
                for tok_id in tok_iter:
                    if tok_id in self._eos_token_ids:
                        break
                    generated.append(tok_id)
                    full_tokens.append(tok_id)
                    cur_text = self.decode_tokens(generated)
                    delta = cur_text[len(prev_text) :]
                    prev_text = cur_text
                    if delta:
                        yield delta, None
                dec_sec = time.perf_counter() - t_dec0
            else:
                if remaining:
                    if save_sys_boundary:
                        sys_delta = tokens[matched:prefix_boundary_tokens]
                        user_delta = tokens[prefix_boundary_tokens:]
                        if sys_delta:
                            logits, _, _, _, c1 = _eval_prefill_span(sys_delta, capture_final_hidden=False)
                            prefill_count += c1
                            if cancel_event is None or not cancel_event.is_set():
                                self.scheduler.register_hot_session(
                                    session_id=session_id,
                                    model_fp=self._fingerprint,
                                    token_ids=tokens[:prefix_boundary_tokens],
                                    prompt_cache=prompt_cache,
                                    title=title or "system_prefix",
                                )
                                self.scheduler.persist_session(
                                    session_id,
                                    boundary_kind="system_prompt",
                                    gc_old_checkpoints=False,
                                )
                        if user_delta and (cancel_event is None or not cancel_event.is_set()):
                            logits, dflash_hidden, mtp_hidden, eagle3_hidden, c2 = _eval_prefill_span(
                                user_delta, capture_final_hidden=True
                            )
                            prefill_count += c2
                    else:
                        logits, dflash_hidden, mtp_hidden, eagle3_hidden, c1 = _eval_prefill_span(
                            remaining, capture_final_hidden=True
                        )
                        prefill_count += c1
                else:
                    all_trimmable = all(
                        getattr(lc, "is_trimmable", lambda: False)() for lc in prompt_cache
                    )
                    if all_trimmable and len(tokens) > 0:
                        for lc in prompt_cache:
                            lc.trim(1)
                        logits, dflash_hidden, mtp_hidden, eagle3_hidden, c1 = _eval_prefill_span(
                            [tokens[-1]], capture_final_hidden=True
                        )
                        prefill_count = c1
                    else:
                        raise ValueError(
                            "Prompt matched 100% of cached hybrid state with 0 new tokens; "
                            "append at least 1 new token (e.g. assistant turn prompt) to continue."
                        )
                pf_sec = time.perf_counter() - t_pf0

                # For non-truncatable hybrid/SWA models (Qwen4 / Gemma4) on long prompts, save a
                # prompt-boundary checkpoint BEFORE decode so thinking models whose chat template
                # strips <think> blocks on Turn 2 still hit 100% of the shared prompt from SSD!
                if (
                    persist_after_turn
                    and prefill_count >= 1024
                    and self.scheduler.codecs.has_non_truncatable_layers(prompt_cache)
                ):
                    self.scheduler.register_hot_session(
                        session_id=session_id,
                        model_fp=self._fingerprint,
                        token_ids=tokens,
                        prompt_cache=prompt_cache,
                        title=title,
                    )
                    self.scheduler.persist_session(
                        session_id,
                        boundary_kind="system_prompt",
                        gc_old_checkpoints=False,
                    )

                if cancel_event is not None and cancel_event.is_set():
                    dec_sec = 0.0
                    generated = []
                    full_tokens = list(tokens)
                    ttft = time.perf_counter() - t_start
                else:
                    assert logits is not None
                    first_tok_mx = sample_mx(logits)
                    ttft = time.perf_counter() - t_start

                    generated = []
                    full_tokens = list(tokens)
                    prev_text = ""
                    t_dec0 = time.perf_counter()

                    if use_dflash2 and dflash_hidden is not None:
                        first_tok_id = int(first_tok_mx.item())
                        tok_iter = self.accelerator.decode_loop(
                            target_model=self.model,
                            target_cache=prompt_cache,
                            initial_hidden=dflash_hidden,
                            first_token=first_tok_id,
                            sample_fn=sample_mx,
                            max_tokens=max_tokens,
                            eos_token_ids=self._eos_token_ids,
                            temperature=temperature,
                            cancel_event=cancel_event,
                        )
                    elif use_mtp and mtp_hidden is not None:
                        first_tok_id = int(first_tok_mx.item())
                        tok_iter = self.accelerator.decode_loop(
                            target_model=self.model,
                            target_cache=prompt_cache,
                            initial_hidden=mtp_hidden,
                            first_token=first_tok_id,
                            sample_fn=sample_mx,
                            max_tokens=max_tokens,
                            eos_token_ids=self._eos_token_ids,
                            temperature=temperature,
                            cancel_event=cancel_event,
                        )
                    elif use_eagle3 and eagle3_hidden is not None:
                        first_tok_id = int(first_tok_mx.item())
                        tok_iter = self.accelerator.decode_loop(
                            target_model=self.model,
                            target_cache=prompt_cache,
                            initial_aux_hidden=eagle3_hidden,
                            first_token=first_tok_id,
                            sample_fn=sample_mx,
                            max_tokens=max_tokens,
                            eos_token_ids=self._eos_token_ids,
                            temperature=temperature,
                            cancel_event=cancel_event,
                        )
                    elif use_prompt_lookup:
                        tok_iter = self.accelerator.decode_loop(
                            target_model=self.model,
                            target_cache=prompt_cache,
                            prompt_tokens=tokens,
                            first_token=first_tok_mx,
                            sample_fn=sample_mx,
                            max_tokens=max_tokens,
                            eos_token_ids=self._eos_token_ids,
                            temperature=temperature,
                            cancel_event=cancel_event,
                        )
                    else:
                        tok_iter = async_decode_loop(
                            model=self.model,
                            cache=prompt_cache,
                            first_token=first_tok_mx,
                            sample_fn=sample_mx,
                            max_tokens=max_tokens,
                            eos_token_ids=self._eos_token_ids,
                            cancel_event=cancel_event,
                        )

                    for tok_id in tok_iter:
                        if tok_id in self._eos_token_ids:
                            break
                        generated.append(tok_id)
                        full_tokens.append(tok_id)
                        cur_text = self.decode_tokens(generated)
                        delta = cur_text[len(prev_text) :]
                        prev_text = cur_text
                        if delta:
                            yield delta, None

                    # Sync prompt_cache offset cleanly to match len(full_tokens) if needed
                    cache_len = None
                    for lc in prompt_cache:
                        if hasattr(lc, "offset") and isinstance(lc.offset, int):
                            cache_len = lc.offset
                            break
                        if isinstance(lc, CacheList) and lc.caches and hasattr(lc.caches[0], "offset"):
                            cache_len = lc.caches[0].offset
                            break
                    if cache_len is not None and cache_len < len(full_tokens):
                        missing = full_tokens[cache_len:]
                        if missing:
                            _ = self.model(mx.array([missing]), cache=prompt_cache)
                            mx.eval(_)
                    dec_sec = time.perf_counter() - t_dec0

            decode_count = len(generated)
            # Decode TPS excludes the first token already produced by prefill
            decode_tps = (max(0, decode_count - 1) / dec_sec) if (dec_sec > 0 and decode_count > 1) else 0.0

            self.scheduler.register_hot_session(
                session_id=session_id,
                model_fp=self._fingerprint,
                token_ids=full_tokens,
                prompt_cache=prompt_cache,
                title=title,
            )
            if persist_after_turn:
                if persist_async:
                    self.scheduler.persist_session_async(session_id, boundary_kind="turn_end")
                else:
                    self.scheduler.persist_session(session_id, boundary_kind="turn_end")

            accel_status = self.accelerator_info()
            avg_step = float(accel_status.get("avg_tokens_per_step") or 1.0)
            metrics = GenerationMetrics(
                session_id=session_id,
                restore_source=res.source,
                total_prompt_tokens=len(tokens),
                matched_tokens=matched,
                prefill_tokens=prefill_count,
                decode_tokens=decode_count,
                restore_io_seconds=res.io_seconds,
                restore_decode_seconds=res.decode_seconds,
                prefill_seconds=pf_sec,
                ttft_seconds=ttft,
                decode_seconds=dec_sec,
                decode_tps=decode_tps,
                bytes_read=res.bytes_read,
                active_memory_bytes=self.active_memory_bytes(),
                accelerator_mode=active_accel_mode,
                avg_tokens_per_step=avg_step if avg_step > 0 else 1.0,
            )
            yield "", metrics

    def generate(
        self,
        session_id: str,
        prompt_tokens: Sequence[int],
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        persist_after_turn: bool = True,
        title: str = "",
        prefix_boundary_tokens: int = 0,
    ) -> GenerationResult:
        chunks: list[str] = []
        final_metrics: Optional[GenerationMetrics] = None
        for delta, metrics in self.stream_generate(
            session_id=session_id,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            persist_after_turn=persist_after_turn,
            title=title,
            prefix_boundary_tokens=prefix_boundary_tokens,
        ):
            if delta:
                chunks.append(delta)
            if metrics is not None:
                final_metrics = metrics
        assert final_metrics is not None
        text = "".join(chunks)
        return GenerationResult(
            text=text,
            token_ids=self.encode_text(text),
            metrics=final_metrics,
        )

    def close(self, run_lifecycle_cleanup: bool = False) -> None:
        self.scheduler.close(run_lifecycle_cleanup=run_lifecycle_cleanup)
        for store in self._cold_table_stores:
            store.close()
        self._cold_table_stores.clear()
        self.model = None
        self.clear_device_cache()
