"""Cross-platform llama.cpp GGUF Backend for Windows, Linux, and macOS (Phase 3).

Provides tiered VRAM <-> RAM <-> NVMe SSD KV/State persistence for any GGUF model
(Qwen, DeepSeek, Llama, Gemma, Mistral, GLM, Phi, MiniMax, Mamba/SSM hybrids) using
`llama-cpp-python` state snapshots stored in LocalKVFlash's 4 KiB page-aligned SlabStore.
"""

from __future__ import annotations

from datetime import datetime
import importlib.metadata
import time
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np

from localkvflash.backends.base import CacheBackend, GenerationMetrics, GenerationResult
from localkvflash.config import LFConfig
from localkvflash.core.fingerprint import compute_model_fingerprint
from localkvflash.core.scheduler import TieredCacheScheduler
from localkvflash.server.tool_parser import inject_tools_fallback_prompt


class LlamaStateSnapshot:
    """Lightweight cache wrapper exposing `.state` for GenericStateCodec serialization."""

    def __init__(self, state_bytes: Optional[bytes] = None, n_tokens: int = 0) -> None:
        self._buf: Optional[np.ndarray] = (
            np.frombuffer(state_bytes, dtype=np.uint8).copy() if state_bytes is not None else None
        )
        self.offset = int(n_tokens)

    @property
    def state(self) -> Any:
        return (self._buf, self.offset)

    @state.setter
    def state(self, val: Any) -> None:
        if isinstance(val, (tuple, list)) and len(val) >= 2:
            self._buf = val[0]
            self.offset = int(val[1])
        else:
            self._buf = val

    @property
    def raw_bytes(self) -> bytes:
        return self._buf.tobytes() if self._buf is not None else b""

    @property
    def nbytes(self) -> int:
        return int(self._buf.nbytes) if self._buf is not None else 0


class LlamaCppBackend(CacheBackend):
    """Cross-platform GGUF backend (Windows / Linux / macOS) backed by TieredCacheScheduler."""

    name = "llama_cpp"

    def __init__(
        self,
        config: LFConfig,
        scheduler: Optional[TieredCacheScheduler] = None,
        n_ctx: int = 32768,
        n_gpu_layers: int = -1,
        n_batch: int = 512,
        llama_cls: Optional[Any] = None,
    ) -> None:
        self.config = config
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.n_batch = n_batch
        self._llama_cls = llama_cls

        self.scheduler = scheduler or TieredCacheScheduler(
            config=config,
            on_ram_evict=self.clear_device_cache,
            as_mlx=False,
        )
        self.llm: Any = None
        self.model_path: Optional[Path] = None
        self._fingerprint: str = ""
        self._model_size_bytes: int = 0
        self._active_session_id: Optional[str] = None
        self._compiled_chat_template: Optional[tuple[str, Any]] = None

    def load(self, model_path: str) -> None:
        root = Path(model_path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"GGUF model file not found: {root}")
        self.model_path = root
        self._model_size_bytes = root.stat().st_size if root.is_file() else 0

        if self._llama_cls is None:
            try:
                from llama_cpp import Llama

                self._llama_cls = Llama
            except ImportError as exc:
                raise RuntimeError(
                    "llama-cpp-python is not installed. Install with: "
                    "`pip install 'localkvflash[llama-cpp]'` or `pip install llama-cpp-python`."
                ) from exc

        # Enable 8-bit KV cache quantization inside llama.cpp ONLY when GPU offload is actually
        # active (Metal / CUDA / Vulkan). On CPU-only builds (n_gpu_layers=0 or no GPU offload),
        # flash_attn=True + quantized V (Q8_0) can emit zeroed logits on some architectures.
        gpu_offload_active = self.n_gpu_layers != 0
        if gpu_offload_active:
            try:
                import llama_cpp as _lc

                supports_gpu = getattr(_lc, "llama_supports_gpu_offload", None)
                if callable(supports_gpu) and not bool(supports_gpu()):
                    gpu_offload_active = False
            except Exception:
                pass

        qmode = self.config.effective_kv_quantization()
        kwargs: dict[str, Any] = {
            "model_path": str(root),
            "n_ctx": self.n_ctx,
            "n_gpu_layers": self.n_gpu_layers,
            "n_batch": self.n_batch,
            "verbose": False,
        }
        if gpu_offload_active and qmode in ("native_q8", "int8"):
            # GGML_TYPE_Q8_0 = 8 in llama.cpp (requires flash_attn=True for quantized V on Metal/CUDA)
            kwargs["type_k"] = 8
            kwargs["type_v"] = 8
            kwargs["flash_attn"] = True

        try:
            self.llm = self._llama_cls(**kwargs)
        except (TypeError, ValueError):
            kwargs.pop("type_k", None)
            kwargs.pop("type_v", None)
            kwargs.pop("flash_attn", None)
            self.llm = self._llama_cls(**kwargs)

        try:
            ver = importlib.metadata.version("llama-cpp-python")
        except importlib.metadata.PackageNotFoundError:
            ver = "custom"

        self._fingerprint = compute_model_fingerprint(
            model_path=root,
            quant_mode=qmode,
            backend_name=self.name,
            backend_version=ver,
            extra={"n_ctx": str(self.n_ctx)},
        )

    def model_fingerprint(self) -> str:
        if not self._fingerprint:
            raise RuntimeError("GGUF model not loaded yet")
        return self._fingerprint

    def make_empty_cache(self) -> list[Any]:
        return [LlamaStateSnapshot()]

    def clear_device_cache(self) -> None:
        if self.llm is not None and hasattr(self.llm, "reset"):
            try:
                self.llm.reset()
            except Exception:
                pass
        self._active_session_id = None

    def active_memory_bytes(self) -> int:
        return self._model_size_bytes + self.scheduler.current_hot_ram_bytes()

    def _resolve_special_token_str(self, kind: str) -> str:
        """Resolve BOS/EOS token string from llama.cpp runtime or GGUF metadata."""
        if self.llm is None:
            return ""
        tok_id: Optional[int] = None
        fn = getattr(self.llm, f"token_{kind}", None)
        if callable(fn):
            try:
                val = int(fn())
                if val >= 0:
                    tok_id = val
            except Exception:
                tok_id = None
        if tok_id is not None and hasattr(self.llm, "detokenize"):
            try:
                raw = self.llm.detokenize([tok_id], special=True)
            except TypeError:
                try:
                    raw = self.llm.detokenize([tok_id])
                except Exception:
                    raw = b""
            except Exception:
                raw = b""
            if isinstance(raw, (bytes, bytearray)):
                text = raw.decode("utf-8", errors="ignore")
            else:
                text = str(raw or "")
            if text:
                return text
        metadata = getattr(self.llm, "metadata", None)
        if isinstance(metadata, dict):
            tokens = metadata.get("tokenizer.ggml.tokens")
            meta_id = metadata.get(f"tokenizer.ggml.{kind}_token_id")
            if isinstance(tokens, (list, tuple)) and meta_id is not None:
                try:
                    idx = int(meta_id)
                    if 0 <= idx < len(tokens):
                        return str(tokens[idx])
                except Exception:
                    pass
        return ""

    def _render_native_chat_template(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
    ) -> Optional[str]:
        """Render native GGUF ``tokenizer.chat_template`` with sandboxed Jinja2."""
        metadata = getattr(self.llm, "metadata", None)
        if not isinstance(metadata, dict):
            return None
        template_str = metadata.get("tokenizer.chat_template")
        if not isinstance(template_str, str) or not template_str.strip():
            return None
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError:
            return None

        if self._compiled_chat_template and self._compiled_chat_template[0] == template_str:
            tmpl = self._compiled_chat_template[1]
        else:
            try:
                env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
                env.globals["raise_exception"] = self._jinja_raise_exception
                env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
                tmpl = env.from_string(template_str)
                self._compiled_chat_template = (template_str, tmpl)
            except Exception:
                return None

        bos_str = self._resolve_special_token_str("bos")
        eos_str = self._resolve_special_token_str("eos")
        from localkvflash.server.tool_parser import normalize_messages_for_chat_template

        clean_msgs = [
            {**dict(m), "content": "" if m.get("content") is None else m.get("content")}
            for m in normalize_messages_for_chat_template(messages)
        ]

        extra_ctx = dict(chat_template_kwargs or {})

        if tools:
            if "tools" in template_str:
                try:
                    return str(
                        tmpl.render(
                            messages=clean_msgs,
                            add_generation_prompt=add_generation_prompt,
                            bos_token=bos_str,
                            eos_token=eos_str,
                            tools=list(tools),
                            **extra_ctx,
                        )
                    )
                except Exception:
                    pass
            # Template does not support `tools` (or raised on tool schema): inject fallback prompt
            clean_msgs = inject_tools_fallback_prompt(clean_msgs, tools)

        try:
            return str(
                tmpl.render(
                    messages=clean_msgs,
                    add_generation_prompt=add_generation_prompt,
                    bos_token=bos_str,
                    eos_token=eos_str,
                    **extra_ctx,
                )
            )
        except Exception:
            return None

    @staticmethod
    def _jinja_raise_exception(message: str) -> None:
        raise ValueError(message)

    def _render_arch_fallback_template(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool,
        tools: Optional[Sequence[dict[str, Any]]] = None,
    ) -> str:
        """Architecture-aware chat template fallback when GGUF lacks ``tokenizer.chat_template``."""
        eff_msgs = inject_tools_fallback_prompt(messages, tools) if tools else [dict(m) for m in messages]
        metadata = getattr(self.llm, "metadata", None)
        meta = metadata if isinstance(metadata, dict) else {}
        arch = str(meta.get("general.architecture", "") or "").lower()
        name = str(meta.get("general.name", "") or (self.model_path.name if self.model_path else "")).lower()

        if "gemma" in arch or "gemma" in name:
            parts: list[str] = []
            for m in eff_msgs:
                role = str(m.get("role", "user"))
                if role == "assistant":
                    role = "model"
                parts.append(f"<start_of_turn>{role}\n{m.get('content') or ''}<end_of_turn>")
            if add_generation_prompt:
                parts.append("<start_of_turn>model\n")
            return "\n".join(parts)

        if "llama" in arch and (
            "llama-3" in name or "llama3" in name or "3." in name or "3-" in name
        ):
            parts = ["<|begin_of_text|>"]
            for m in eff_msgs:
                role = str(m.get("role", "user"))
                parts.append(
                    f"<|start_header_id|>{role}<|end_header_id|>\n\n{m.get('content') or ''}<|eot_id|>"
                )
            if add_generation_prompt:
                parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return "".join(parts)

        if "mistral" in arch or "mistral" in name or "mixtral" in name:
            sys_prefix = ""
            parts = []
            for m in eff_msgs:
                role = str(m.get("role", "user"))
                content = str(m.get("content") or "")
                if role == "system":
                    sys_prefix = f"{sys_prefix}\n\n{content}".strip()
                elif role == "user":
                    body = f"{sys_prefix}\n\n{content}".strip() if sys_prefix else content
                    sys_prefix = ""
                    parts.append(f"[INST] {body} [/INST]")
                elif role == "assistant":
                    parts.append(f" {content}</s>")
                else:
                    parts.append(f"[INST] [{role}] {content} [/INST]")
            return "".join(parts)

        if "deepseek" in arch or "deepseek" in name:
            parts = ["<｜begin▁of▁sentence｜>"]
            for m in eff_msgs:
                role = str(m.get("role", "user"))
                content = str(m.get("content") or "")
                if role == "system":
                    parts.append(f"{content}\n\n")
                elif role == "user":
                    parts.append(f"<｜User｜>{content}")
                elif role == "assistant":
                    parts.append(f"<｜Assistant｜>{content}<｜end▁of▁sentence｜>")
                else:
                    parts.append(f"<｜User｜>[{role}] {content}")
            if add_generation_prompt:
                parts.append("<｜Assistant｜>")
            return "".join(parts)

        # Default ChatML (Qwen / Yi / GLM / MiniMax / Hermes / generic)
        parts = []
        for m in eff_msgs:
            parts.append(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content') or ''}<|im_end|>")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

    def encode_messages(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = True,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
    ) -> list[int]:
        if self.llm is None:
            raise RuntimeError("GGUF model not loaded yet")
        text = self._render_native_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
        )
        if text is None:
            text = self._render_arch_fallback_template(
                messages, add_generation_prompt=add_generation_prompt, tools=tools
            )

        bos_str = self._resolve_special_token_str("bos")
        explicit_bos_prefixes = ("<|begin_of_text|>", "<bos>", "<s>", "<｜begin▁of▁sentence｜>")
        has_bos = bool(
            (bos_str and text.startswith(bos_str))
            or any(text.startswith(p) for p in explicit_bos_prefixes)
        )
        # ChatML models (e.g., Qwen) typically do not prepend a separate BOS before <|im_start|>
        add_bos = (not has_bos) and (not text.startswith("<|im_start|>"))
        try:
            return [
                int(t)
                for t in self.llm.tokenize(text.encode("utf-8"), add_bos=add_bos, special=True)
            ]
        except TypeError:
            return self.encode_text(text)

    def encode_text(self, text: str) -> list[int]:
        if self.llm is None:
            raise RuntimeError("GGUF model not loaded yet")
        return [int(t) for t in self.llm.tokenize(text.encode("utf-8"), add_bos=True)]

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        if self.llm is None:
            raise RuntimeError("GGUF model not loaded yet")
        raw = self.llm.detokenize([int(t) for t in token_ids])
        return raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)

    def _capture_state(self, n_tokens: int) -> list[Any]:
        if hasattr(self.llm, "save_state"):
            st = self.llm.save_state()
            data = getattr(st, "llama_state", None)
            if isinstance(data, (bytes, bytearray)):
                return [LlamaStateSnapshot(bytes(data), n_tokens=n_tokens)]
            if hasattr(data, "tobytes"):
                return [LlamaStateSnapshot(data.tobytes(), n_tokens=n_tokens)]
            if data is not None:
                try:
                    return [LlamaStateSnapshot(bytes(data), n_tokens=n_tokens)]
                except Exception:
                    pass
        return [LlamaStateSnapshot(b"", n_tokens=n_tokens)]

    def _load_state_into_llm(self, cache_list: list[Any], prefix_tokens: Sequence[int] = ()) -> None:
        if not cache_list:
            return
        snap = cache_list[0]
        raw = snap.raw_bytes if isinstance(snap, LlamaStateSnapshot) else b""
        if not raw:
            return
        n_tok = int(snap.offset) if getattr(snap, "offset", 0) > 0 else len(prefix_tokens)

        # Direct C++ KV state restore avoids LlamaState signature drift across llama-cpp-python
        # versions and avoids allocating a full (n_ctx, n_vocab) scores buffer.
        ctx_obj = getattr(self.llm, "_ctx", None)
        if ctx_obj is not None and getattr(ctx_obj, "ctx", None) is not None:
            import ctypes
            import llama_cpp as _lc

            set_state_fn = getattr(_lc, "llama_state_set_data", None) or getattr(_lc, "llama_set_state_data", None)
            if set_state_fn is not None:
                state_size = len(raw)
                c_buf = (ctypes.c_uint8 * state_size).from_buffer_copy(raw)
                written = int(set_state_fn(ctx_obj.ctx, c_buf, state_size))
                if written != state_size:
                    raise RuntimeError(f"llama_state_set_data failed: wrote {written}/{state_size} bytes")
                if hasattr(self.llm, "input_ids") and prefix_tokens:
                    n_copy = min(len(prefix_tokens), len(self.llm.input_ids))
                    self.llm.input_ids[:n_copy] = np.asarray(prefix_tokens[:n_copy], dtype=np.int32)
                self.llm.n_tokens = n_tok
                self.llm._requires_eval = True
                return

        if hasattr(self.llm, "load_state"):
            try:
                from llama_cpp import LlamaState

                scores_arr = getattr(self.llm, "_scores", None)
                scores = np.zeros_like(scores_arr) if scores_arr is not None else np.zeros((max(1, n_tok), 1), dtype=np.float32)
                in_ids = getattr(self.llm, "input_ids", None)
                if in_ids is not None:
                    input_ids = np.zeros_like(in_ids)
                    if prefix_tokens:
                        n_copy = min(len(prefix_tokens), len(input_ids))
                        input_ids[:n_copy] = np.asarray(prefix_tokens[:n_copy], dtype=np.int32)
                else:
                    input_ids = np.asarray(prefix_tokens or [0], dtype=np.int32)
                st = LlamaState(
                    input_ids=input_ids,
                    scores=scores,
                    n_tokens=n_tok,
                    llama_state=raw,
                    llama_state_size=len(raw),
                    seed=int(getattr(self.llm, "_seed", 42)),
                )
                self.llm.load_state(st)
            except Exception:
                self.llm.load_state(raw)

    def unload_model(self) -> None:
        with self.scheduler.inference_lock:
            self.scheduler.evict_all_hot(persist=True)
            self.llm = None
            self._model_size_bytes = 0
            self._active_session_id = None

    def accelerator_info(self) -> dict[str, Any]:
        enabled = getattr(self, "accelerator_enabled", True)
        stats = getattr(self, "_pld_stats", None)
        avg = round(stats.avg_tokens_per_step, 2) if (enabled and stats is not None) else 1.0
        return {
            "mode": "prompt_lookup" if enabled else "none",
            "draft_model": None,
            "avg_tokens_per_step": avg,
            "enabled": enabled,
        }

    @staticmethod
    def _kv_seq_rm(ctx: Any, p0: int, p1: int) -> None:
        if hasattr(ctx, "kv_cache_seq_rm"):
            ctx.kv_cache_seq_rm(-1, p0, p1)
        elif hasattr(ctx, "memory_seq_rm"):
            ctx.memory_seq_rm(-1, p0, p1)
        else:
            raise AttributeError("llama.cpp context exposes neither kv_cache_seq_rm nor memory_seq_rm")

    def _verify_gguf_batch_greedy(self, verify_ids: list[int]) -> list[int]:
        """Verify ``[anchor, d1, ..., dk]`` in ONE Metal/CPU batch and return argmax preds."""
        import ctypes

        ctx = self.llm._ctx
        batch = self.llm._batch
        n_vocab = int(self.llm._n_vocab)
        n_past = int(self.llm.n_tokens)
        n_tok = len(verify_ids)
        self._kv_seq_rm(ctx, n_past, -1)
        batch.set_batch(batch=verify_ids, n_past=n_past, logits_all=True)
        ctx.decode(batch)
        if hasattr(self.llm, "input_ids"):
            self.llm.input_ids[n_past : n_past + n_tok] = verify_ids
        self.llm.n_tokens = n_past + n_tok
        self.llm._requires_eval = False

        preds: list[int] = []
        for i in range(n_tok):
            ptr = ctx.get_logits_ith(i)
            arr = np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)), shape=(n_vocab,))
            preds.append(int(np.argmax(arr)))
        return preds

    def stream_generate(
        self,
        session_id: str,
        prompt_tokens: Sequence[int],
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        persist_after_turn: bool = True,
        title: str = "",
        cancel_event: Any = None,
        prefix_boundary_tokens: int = 0,
    ) -> Iterator[tuple[str, Optional[GenerationMetrics]]]:
        if self.llm is None:
            raise RuntimeError("GGUF model not loaded yet")

        from localkvflash.backends.accelerators.governor import (
            SpeculationGovernor,
            SpeculationStats,
        )
        from localkvflash.backends.accelerators.prompt_lookup import NGramMatcher

        if not hasattr(self, "_pld_stats"):
            self._pld_stats = SpeculationStats()

        tokens = [int(t) for t in prompt_tokens]
        with self.scheduler.inference_lock:
            self.scheduler.touch_activity()
            t0 = time.perf_counter()
            res = self.scheduler.restore_prefix(
                session_id=session_id,
                model_fp=self._fingerprint,
                token_ids=tokens,
                make_empty_cache_fn=self.make_empty_cache,
            )
            matched = res.matched_tokens
            if res.source in ("ram", "ssd") and res.prompt_cache:
                if self._active_session_id != session_id or res.source == "ssd":
                    self._load_state_into_llm(res.prompt_cache, tokens[:matched])
            else:
                if hasattr(self.llm, "reset"):
                    self.llm.reset()
                matched = 0

            remaining = tokens[matched:]
            save_sys_boundary = (
                persist_after_turn
                and 128 <= prefix_boundary_tokens < len(tokens)
                and matched < prefix_boundary_tokens
            )
            t_pf0 = time.perf_counter()
            if remaining and hasattr(self.llm, "eval"):
                if save_sys_boundary:
                    sys_delta = tokens[matched:prefix_boundary_tokens]
                    user_delta = tokens[prefix_boundary_tokens:]
                    if sys_delta:
                        self.llm.eval(sys_delta)
                        sys_snap = self._capture_state(prefix_boundary_tokens)
                        self.scheduler.register_hot_session(
                            session_id=session_id,
                            model_fp=self._fingerprint,
                            token_ids=list(tokens[:prefix_boundary_tokens]),
                            prompt_cache=sys_snap,
                            title=title or "system_prefix",
                        )
                        self.scheduler.persist_session(
                            session_id,
                            boundary_kind="system_prompt",
                            gc_old_checkpoints=False,
                        )
                    if user_delta:
                        self.llm.eval(user_delta)
                else:
                    self.llm.eval(remaining)
            pf_sec = time.perf_counter() - t_pf0

            # Persist prompt-boundary checkpoint for long GGUF prompts so multi-turn follow-ups
            # (even with thinking-tag stripping or truncation) restore 100% of prompt state from SSD.
            if persist_after_turn and len(remaining) >= 1024:
                prompt_snap = self._capture_state(len(tokens))
                self.scheduler.register_hot_session(
                    session_id=session_id,
                    model_fp=self._fingerprint,
                    token_ids=list(tokens),
                    prompt_cache=prompt_snap,
                    title=title,
                )
                self.scheduler.persist_session(
                    session_id,
                    boundary_kind="system_prompt",
                    gc_old_checkpoints=False,
                )

            eos_id = int(self.llm.token_eos()) if hasattr(self.llm, "token_eos") else -1
            generated: list[int] = []
            prev_text = ""
            ttft = 0.0
            t_dec0 = 0.0

            can_pld = (
                getattr(self, "accelerator_enabled", True)
                and temperature <= 0.0
                and hasattr(self.llm, "_ctx")
                and hasattr(self.llm, "_batch")
                and hasattr(self.llm, "_n_vocab")
                and hasattr(getattr(self.llm, "_ctx", None), "get_logits_ith")
            )
            matcher = NGramMatcher(tokens, ngram_orders=(5, 4, 3), min_draft_len=2) if can_pld else None
            governor = SpeculationGovernor(initial_draft_len=6, min_draft_len=3, max_draft_len=10) if can_pld else None

            if can_pld and max_tokens > 0:
                first_tok = int(self.llm.sample(temp=temperature, top_p=top_p))
                ttft = time.perf_counter() - t0
                t_dec0 = time.perf_counter()
                if first_tok != eos_id:
                    generated.append(first_tok)
                    assert matcher is not None and governor is not None
                    matcher.append(first_tok)
                    cur_text = self.decode_tokens(generated)
                    delta = cur_text[len(prev_text) :]
                    prev_text = cur_text
                    if delta:
                        yield delta, None

                    cur_tok = first_tok
                    while len(generated) < max_tokens:
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        rem_budget = max_tokens - len(generated)
                        draft: list[int] = []
                        if rem_budget >= 2 and governor.should_speculate():
                            draft = matcher.propose(min(governor.current_draft_len, rem_budget))

                        if draft:
                            n_past_before = int(self.llm.n_tokens)
                            verify_ids = [cur_tok] + draft
                            try:
                                preds = self._verify_gguf_batch_greedy(verify_ids)
                            except Exception:
                                can_pld = False
                                draft = []
                                try:
                                    self._kv_seq_rm(self.llm._ctx, n_past_before, -1)
                                except Exception:
                                    pass
                                self.llm.n_tokens = n_past_before
                                preds = []

                        if draft:
                            accepted = 0
                            for i in range(len(draft)):
                                if preds[i] == draft[i]:
                                    accepted += 1
                                else:
                                    break
                            committed = 1 + accepted
                            bonus = int(preds[accepted])
                            if len(verify_ids) - committed > 0:
                                self._kv_seq_rm(self.llm._ctx, n_past_before + committed, -1)
                                self.llm.n_tokens = n_past_before + committed
                            governor.record(len(draft), accepted)
                            self._pld_stats.steps += 1
                            self._pld_stats.draft_proposed += len(draft)
                            self._pld_stats.draft_accepted += accepted
                            self._pld_stats.tokens_emitted += accepted + 1

                            confirmed = draft[:accepted] + [bonus]
                            stopped = False
                            for t_id in confirmed:
                                if t_id == eos_id or len(generated) >= max_tokens:
                                    stopped = True
                                    break
                                generated.append(t_id)
                                matcher.append(t_id)
                                cur_text = self.decode_tokens(generated)
                                delta = cur_text[len(prev_text) :]
                                prev_text = cur_text
                                if delta:
                                    yield delta, None
                            if stopped:
                                break
                            cur_tok = bonus
                        else:
                            self.llm.eval([cur_tok])
                            nxt = int(self.llm.sample(temp=temperature, top_p=top_p))
                            self._pld_stats.fallback_steps += 1
                            self._pld_stats.tokens_emitted += 1
                            if nxt == eos_id:
                                break
                            generated.append(nxt)
                            matcher.append(nxt)
                            cur_text = self.decode_tokens(generated)
                            delta = cur_text[len(prev_text) :]
                            prev_text = cur_text
                            if delta:
                                yield delta, None
                            cur_tok = nxt
                    # Evaluate final generated token so saved state aligns with full_tokens
                    if generated and int(self.llm.n_tokens) < len(tokens) + len(generated):
                        self.llm.eval([generated[-1]])
            else:
                for step_i in range(max_tokens):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    tok = int(self.llm.sample(temp=temperature, top_p=top_p))
                    if step_i == 0:
                        ttft = time.perf_counter() - t0
                        t_dec0 = time.perf_counter()
                    if tok == eos_id:
                        break
                    generated.append(tok)
                    cur_text = self.decode_tokens(generated)
                    delta = cur_text[len(prev_text) :]
                    prev_text = cur_text
                    if delta:
                        yield delta, None
                    if hasattr(self.llm, "eval"):
                        self.llm.eval([tok])

            dec_sec = (time.perf_counter() - t_dec0) if t_dec0 > 0 else 0.0
            decode_count = len(generated)
            decode_tps = (max(0, decode_count - 1) / dec_sec) if (dec_sec > 0 and decode_count > 1) else 0.0
            full_tokens = list(tokens) + generated

            snap_cache = self._capture_state(len(full_tokens))
            self._active_session_id = session_id
            self.scheduler.register_hot_session(
                session_id=session_id,
                model_fp=self._fingerprint,
                token_ids=full_tokens,
                prompt_cache=snap_cache,
                title=title,
            )
            if persist_after_turn:
                self.scheduler.persist_session(session_id, boundary_kind="turn_end")

            metrics = GenerationMetrics(
                session_id=session_id,
                restore_source=res.source,
                total_prompt_tokens=len(tokens),
                matched_tokens=matched,
                prefill_tokens=len(remaining),
                decode_tokens=decode_count,
                restore_io_seconds=res.io_seconds,
                restore_decode_seconds=res.decode_seconds,
                prefill_seconds=pf_sec,
                ttft_seconds=ttft or (time.perf_counter() - t0),
                decode_seconds=dec_sec,
                decode_tps=decode_tps,
                bytes_read=res.bytes_read,
                active_memory_bytes=self.active_memory_bytes(),
                accelerator_mode="prompt_lookup" if can_pld else "none",
                avg_tokens_per_step=round(self._pld_stats.avg_tokens_per_step, 2) if can_pld and self._pld_stats.tokens_emitted else 1.0,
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
        final_m: Optional[GenerationMetrics] = None
        for delta, m in self.stream_generate(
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
            if m is not None:
                final_m = m
        assert final_m is not None
        text = "".join(chunks)
        return GenerationResult(text=text, token_ids=self.encode_text(text), metrics=final_m)

    def architecture_info(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model_type": "gguf",
            "family": "gguf_universal",
            "family_display": "GGUF Universal (llama.cpp — Windows / Linux / macOS)",
            "layer_count": 0,
            "checkpoint_strategy": "hybrid_semantic",
            "n_ctx": self.n_ctx,
            "n_gpu_layers": self.n_gpu_layers,
        }

    def close(self, run_lifecycle_cleanup: bool = False) -> None:
        self.scheduler.close(run_lifecycle_cleanup=run_lifecycle_cleanup)
        self.llm = None
        self._active_session_id = None
