"""Tier 2 open-source accelerator: Native Built-in MTP (Multi-Token Prediction).

Zero extra download & zero extra VRAM when a target model already ships built-in
MTP heads (e.g., DeepSeek V3/V3.2, Qwen3.5/Qwen4 native MTP, GLM-4.7/5, MiniMax-M2).

- Safely probes the loaded MLX target model for live MTP modules (``mtp``,
  ``mtp_layers``, ``nextn_predict_layers``).
- Supports BOTH multi-module MTP stacks AND recursive multi-step drafting
  (``k = 2..3``) with per-layer MTP KV caching on single-layer multi-step MTP
  heads (such as Qwen4 / Qwen3.5), raising tokens/cycle beyond shallow 1-step heads.
- Runs on the unified ``SpeculativeEngine`` with wall-clock ``SpeculationGovernor``,
  vectorized greedy & Leviathan rejection sampling, and full quad-telemetry.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

try:
    import mlx.core as mx
except ImportError:  # Non-Apple-Silicon platforms (Windows / Linux GGUF)
    mx = None  # type: ignore[assignment]

from localkvflash.backends.accelerators.dflash2 import _get_target_components
from localkvflash.backends.accelerators.engine import (
    Drafter,
    DraftProposal,
    SpeculativeEngine,
)
from localkvflash.backends.accelerators.governor import (
    SpeculationGovernor,
    is_cache_speculation_safe,
)
from localkvflash.core.sampling import logits_to_probs_mx, probs_to_safe_logprobs_mx

logger = logging.getLogger(__name__)


def find_native_mtp_modules(target_model: Any) -> list[Any]:
    """Locate live built-in MTP / drafter head modules attached to ``target_model`` (if any)."""
    inner, _, _ = _get_target_components(target_model)
    for owner in (target_model, inner, getattr(target_model, "language_model", None)):
        if owner is None:
            continue
        for attr in (
            "mtp_layers",
            "nextn_predict_layers",
            "mtp",
            "drafter_layers",
            "drafter",
            "draft_head",
            "assistant",
        ):
            mod = getattr(owner, attr, None)
            if mod is None:
                continue
            if isinstance(mod, (list, tuple)) and len(mod) > 0:
                return list(mod)
            if callable(mod):
                return [mod]
    return []


@dataclass
class _MTPSession:
    embed: Any
    lm_head_fn: Callable[[mx.array], mx.array]
    last_layer_idx: int
    cur_hidden: Any
    mtp_caches: list[Any]
    cache_supported: list[bool]
    last_anchor_token: int = 0
    step0_committed_in_cache: bool = False


def _iter_mtp_cache_leaves(cache_obj: Any) -> list[Any]:
    """Flatten a single KVCache, CacheList, or list[CacheList/KVCache] into trimmable leaves."""
    if cache_obj is None:
        return []
    leaves: list[Any] = []
    items = cache_obj if isinstance(cache_obj, list) else [cache_obj]
    for item in items:
        if item is None:
            continue
        if type(item).__name__ == "CacheList" and hasattr(item, "caches"):
            for sub in item.caches:
                if sub is not None:
                    leaves.append(sub)
        else:
            leaves.append(item)
    return leaves


def _snapshot_cache_offsets(cache_obj: Any) -> list[tuple[Any, int]]:
    return [
        (leaf, int(leaf.offset))
        for leaf in _iter_mtp_cache_leaves(cache_obj)
        if hasattr(leaf, "offset")
    ]


def _trim_cache_to_target(offsets: list[tuple[Any, int]], keep_extra: int = 0) -> None:
    for leaf, pre_off in offsets:
        target_off = pre_off + keep_extra
        delta = int(leaf.offset) - target_off
        if delta > 0 and hasattr(leaf, "trim") and getattr(leaf, "is_trimmable", lambda: False)():
            leaf.trim(delta)


class NativeMTPAccelerator(Drafter):
    """Zero-download speculative decoder driven by target model's built-in MTP heads."""

    def __init__(
        self,
        mtp_modules: list[Any],
        *,
        num_draft_tokens: int | None = None,
    ) -> None:
        super().__init__(name="mtp", draft_precision="native")
        self.mtp_modules = list(mtp_modules)
        # Allow recursive multi-step drafting (up to k=3) even when a model ships a single shared MTP layer
        default_k = max(len(self.mtp_modules), 2) if self.mtp_modules else 1
        self.num_draft_tokens = int(num_draft_tokens or min(default_k, 3))
        self.max_draft_tokens = max(self.num_draft_tokens, min(max(len(self.mtp_modules), 3), 4))

    @classmethod
    def try_attach(
        cls,
        target_model: Any,
        *,
        target_model_path: Any = None,
        model_config: dict[str, Any] | None = None,
    ) -> "NativeMTPAccelerator | None":
        mods = find_native_mtp_modules(target_model)
        if not mods and target_model_path is not None:
            from localkvflash.backends.accelerators.mtp_loader import (
                has_standalone_mtp_weights,
                load_standalone_mtp_heads,
            )

            if has_standalone_mtp_weights(target_model_path):
                cfg = model_config or {}
                standalone_heads = load_standalone_mtp_heads(target_model, target_model_path, cfg)
                if standalone_heads:
                    try:
                        setattr(
                            target_model,
                            "mtp",
                            standalone_heads[0] if len(standalone_heads) == 1 else standalone_heads,
                        )
                        setattr(target_model, "_lkvf_standalone_mtp", True)
                    except Exception:
                        pass
                    mods = standalone_heads
        if not mods:
            return None
        logger.info("Detected %d built-in native MTP head(s) on target model", len(mods))
        return cls(mods)

    @property
    def mode(self) -> str:
        return "mtp"

    @property
    def _uses_raw_hyper_hidden(self) -> bool:
        return bool(self.mtp_modules and getattr(self.mtp_modules[0], "wants_raw_hyper_hidden", False))

    @property
    def _uses_protocol_head(self) -> bool:
        return bool(self.mtp_modules and hasattr(self.mtp_modules[0], "make_cache"))

    def tap_layer_ids(self, target_model: Any) -> list[int]:
        inner, _, _ = _get_target_components(target_model)
        if hasattr(inner, "layers") and inner.layers:
            return [len(inner.layers) - 1]
        return []

    def tap_options(self) -> dict[str, Any]:
        if self._uses_raw_hyper_hidden:
            return {"hyper_collapse_mode": "raw"}
        return {}

    def can_accelerate(self, target_model: Any, target_cache: list[Any]) -> bool:
        if not self.mtp_modules:
            return False
        inner, _, _ = _get_target_components(target_model)
        if not hasattr(inner, "layers") or not inner.layers:
            return False
        return is_cache_speculation_safe(target_model, target_cache)

    def make_governor(self) -> SpeculationGovernor:
        return SpeculationGovernor(
            initial_draft_len=self.num_draft_tokens,
            min_draft_len=1,
            max_draft_len=self.max_draft_tokens,
            max_consecutive_misses=4,
            cooldown_tokens=12,
            max_cooldown_tokens=64,
            min_throughput_ratio=0.98,
            throughput_window=5,
        )

    def _make_mtp_caches(self) -> list[Any]:
        caches: list[Any] = []
        for mod in self.mtp_modules:
            if hasattr(mod, "make_cache") and callable(mod.make_cache):
                try:
                    caches.append(mod.make_cache())
                    continue
                except Exception:
                    pass
            try:
                from mlx_lm.models.cache import KVCache

                caches.append(KVCache())
            except Exception:
                caches.append(None)
        return caches

    def begin_session(
        self,
        *,
        target_model: Any,
        target_cache: list[Any],
        prompt_tokens: Sequence[int],
        initial_hidden: Any,
        first_token: int,
    ) -> _MTPSession:
        inner, embed, lm_head_fn = _get_target_components(target_model)
        last_idx = len(inner.layers) - 1
        h = initial_hidden[last_idx] if isinstance(initial_hidden, dict) else initial_hidden
        mtp_caches = self._make_mtp_caches()
        cache_supported = [c is not None for c in mtp_caches]

        # Prefill standalone MTP KV cache over the prompt tail when full-sequence hidden is available
        if (
            self._uses_protocol_head
            and h is not None
            and len(prompt_tokens) > 1
            and int(h.shape[1]) > 1
            and cache_supported
            and cache_supported[0]
        ):
            try:
                n_h = int(h.shape[1])
                # Align hidden states [0 .. n_h-2] with shifted tokens [tail_start+1 .. end]
                tail_toks = list(prompt_tokens[-n_h:])
                if len(tail_toks) == n_h and n_h > 1:
                    emb_shift = embed(mx.array([tail_toks[1:]], dtype=mx.int32))
                    _ = self.mtp_modules[0](h[:, :-1, :], emb_shift, cache=mtp_caches[0])
            except Exception as exc:
                logger.debug("MTP prompt prefill skipped (%s)", exc)
                mtp_caches = self._make_mtp_caches()

        return _MTPSession(
            embed=embed,
            lm_head_fn=lm_head_fn,
            last_layer_idx=last_idx,
            cur_hidden=h[:, -1:, :] if h is not None else None,
            mtp_caches=mtp_caches,
            cache_supported=cache_supported,
            last_anchor_token=int(first_token),
            step0_committed_in_cache=False,
        )

    def _run_mtp_layer(
        self,
        session: _MTPSession,
        mod_idx: int,
        mtp_head: Any,
        fused: mx.array,
    ) -> mx.array:
        layer = getattr(mtp_head, "transformer_layer", None) or getattr(mtp_head, "layer", None)
        if layer is None:
            return fused
        c = session.mtp_caches[mod_idx] if session.cache_supported[mod_idx] else None
        if c is not None:
            try:
                return layer(fused, mask=None, cache=c)
            except Exception:
                session.cache_supported[mod_idx] = False
                session.mtp_caches[mod_idx] = None
        return layer(fused, mask=None, cache=None)

    def _predict_next_from_mtp(
        self,
        session: _MTPSession,
        mod_idx: int,
        mtp_head: Any,
        prev_hidden: mx.array,
        tok_emb: mx.array,
        temperature: float,
        top_p: float,
        top_k: int = 0,
        min_p: float = 0.0,
    ) -> tuple[int, mx.array, Any | None]:
        """Run one MTP head step and return ``(draft_token_id, next_hidden, optional_probs)``."""
        if hasattr(mtp_head, "make_cache"):
            c = session.mtp_caches[mod_idx] if session.cache_supported[mod_idx] else None
            out_h, mixed_h = mtp_head(prev_hidden, tok_emb, cache=c)
            logits = session.lm_head_fn(mixed_h)
        elif hasattr(mtp_head, "eh_proj"):
            e = mtp_head.enorm(tok_emb) if hasattr(mtp_head, "enorm") else tok_emb
            h = mtp_head.hnorm(prev_hidden) if hasattr(mtp_head, "hnorm") else prev_hidden
            fused = mtp_head.eh_proj(mx.concatenate([e, h], axis=-1))
            out_h = self._run_mtp_layer(session, mod_idx, mtp_head, fused)
            if hasattr(mtp_head, "shared_head") and callable(mtp_head.shared_head):
                logits = mtp_head.shared_head(out_h)
            else:
                normed = mtp_head.norm(out_h) if hasattr(mtp_head, "norm") else out_h
                logits = session.lm_head_fn(normed)
        else:
            out = mtp_head(prev_hidden, tok_emb)
            if isinstance(out, tuple):
                out_h, logits = out[0], out[1]
            else:
                out_h = out
                logits = session.lm_head_fn(out_h)

        last_lg = logits[:, -1, :]  # [1, V]
        if temperature > 0.0:
            probs = logits_to_probs_mx(
                last_lg, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p
            )[0]
            tok_id = int(mx.random.categorical(probs_to_safe_logprobs_mx(probs)).item())
            return tok_id, out_h, probs
        tok_id = int(mx.argmax(last_lg, axis=-1).item())
        return tok_id, out_h, None

    def propose(
        self,
        session: _MTPSession,
        *,
        anchor_token: int,
        max_k: int,
        temperature: float,
        top_p: float,
        top_k: int = 0,
        min_p: float = 0.0,
    ) -> DraftProposal:
        if session.cur_hidden is None or max_k <= 0:
            return DraftProposal(tokens=[])
        k = min(int(max_k), self.max_draft_tokens)
        pre_snapshots = [_snapshot_cache_offsets(c) for c in session.mtp_caches]
        draft_tokens: list[int] = []
        probs_list: list[Any] = []
        h_step = session.cur_hidden
        t_step = anchor_token
        session.step0_committed_in_cache = False

        try:
            for step in range(k):
                mod_idx = min(step, len(self.mtp_modules) - 1)
                tok_emb = session.embed(mx.array([[t_step]], dtype=mx.int32))
                d_tok, h_step, p_step = self._predict_next_from_mtp(
                    session,
                    mod_idx,
                    self.mtp_modules[mod_idx],
                    h_step,
                    tok_emb,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                )
                draft_tokens.append(d_tok)
                if p_step is not None:
                    probs_list.append(p_step)
                t_step = d_tok
        except Exception as exc:
            logger.warning("Native MTP draft step failed (%s); falling back to single step", exc)
            draft_tokens = []
            probs_list = []
        finally:
            # For standalone protocol MTP heads: step 0 ran on ground-truth (cur_hidden, anchor_token),
            # so when draft_tokens is non-empty we keep position +1 in cache (saves 1 MTP pass/cycle!)
            # and trim only recursive steps 1..k-1.
            keep_step0 = bool(self._uses_protocol_head and draft_tokens)
            session.step0_committed_in_cache = keep_step0
            for idx, snap in enumerate(pre_snapshots):
                _trim_cache_to_target(snap, keep_extra=1 if (keep_step0 and idx == 0) else 0)

        draft_probs = mx.stack(probs_list, axis=0) if (probs_list and len(probs_list) == len(draft_tokens)) else None
        return DraftProposal(tokens=draft_tokens, draft_probs=draft_probs)

    def on_commit(
        self,
        session: _MTPSession,
        *,
        verify_ids: list[int],
        committed_len: int,
        bonus_token: int,
        captured_hidden: dict[int, Any],
    ) -> None:
        step_h = captured_hidden.get(session.last_layer_idx)
        session.last_anchor_token = int(bonus_token)
        if step_h is None:
            session.step0_committed_in_cache = False
            return
        # Advance primary MTP KV cache over newly accepted tokens with ground-truth target hidden states
        if session.cache_supported and session.cache_supported[0]:
            mtp0 = self.mtp_modules[0]
            if hasattr(mtp0, "make_cache"):
                try:
                    if session.step0_committed_in_cache:
                        # verify_ids[0] (anchor) was already committed during propose() step 0!
                        if committed_len > 1:
                            c_embs = session.embed(mx.array([verify_ids[1:committed_len]], dtype=mx.int32))
                            h_in = step_h[:, : committed_len - 1, :]
                            _ = mtp0(h_in, c_embs, cache=session.mtp_caches[0])
                    else:
                        # Commit all committed_len positions [prev_hidden, step_h[:, :committed_len-1]]
                        if session.cur_hidden is not None:
                            h_parts = [session.cur_hidden]
                            if committed_len > 1:
                                h_parts.append(step_h[:, : committed_len - 1, :])
                            h_in = mx.concatenate(h_parts, axis=1) if len(h_parts) > 1 else h_parts[0]
                            c_embs = session.embed(mx.array([verify_ids[:committed_len]], dtype=mx.int32))
                            _ = mtp0(h_in, c_embs, cache=session.mtp_caches[0])
                except Exception as exc:
                    logger.debug("Standalone MTP cache commit reset (%s)", exc)
                    session.mtp_caches = self._make_mtp_caches()
            elif committed_len > 1 and hasattr(mtp0, "eh_proj") and (
                hasattr(mtp0, "transformer_layer") or hasattr(mtp0, "layer")
            ):
                try:
                    c_embs = session.embed(mx.array([verify_ids[: committed_len - 1]], dtype=mx.int32))
                    e = mtp0.enorm(c_embs) if hasattr(mtp0, "enorm") else c_embs
                    h_in = mtp0.hnorm(step_h[:, : committed_len - 1, :]) if hasattr(mtp0, "hnorm") else step_h[:, : committed_len - 1, :]
                    fused = mtp0.eh_proj(mx.concatenate([e, h_in], axis=-1))
                    _ = self._run_mtp_layer(session, 0, mtp0, fused)
                except Exception:
                    session.cache_supported[0] = False
                    session.mtp_caches[0] = None
        session.step0_committed_in_cache = False
        session.cur_hidden = step_h[:, committed_len - 1 : committed_len, :]

    def on_fallback_step(
        self,
        session: _MTPSession,
        *,
        emitted_token: int,
        captured_hidden: dict[int, Any] | None = None,
        reanchored: bool = False,
    ) -> None:
        prev_anchor = session.last_anchor_token
        session.last_anchor_token = int(emitted_token)
        session.step0_committed_in_cache = False
        if captured_hidden and session.last_layer_idx in captured_hidden:
            if reanchored:
                session.mtp_caches = self._make_mtp_caches()
            elif (
                self._uses_protocol_head
                and session.cur_hidden is not None
                and session.cache_supported
                and session.cache_supported[0]
            ):
                # Keep MTP cache synchronized during 2-token baseline calibration
                try:
                    emb_prev = session.embed(mx.array([[prev_anchor]], dtype=mx.int32))
                    _ = self.mtp_modules[0](session.cur_hidden, emb_prev, cache=session.mtp_caches[0])
                except Exception:
                    session.mtp_caches = self._make_mtp_caches()
            session.cur_hidden = captured_hidden[session.last_layer_idx][:, -1:, :]
        elif not captured_hidden:
            session.cur_hidden = None

    def decode_loop(
        self,
        *,
        target_model: Any,
        target_cache: list[Any],
        initial_hidden: Any,
        first_token: int,
        sample_fn: Callable[[mx.array], mx.array],
        max_tokens: int,
        eos_token_ids: set[int],
        temperature: float = 0.0,
        top_p: float = 0.95,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[int]:
        return SpeculativeEngine.run(
            self,
            target_model=target_model,
            target_cache=target_cache,
            prompt_tokens=(),
            initial_hidden=initial_hidden,
            first_token=first_token,
            sample_fn=sample_fn,
            max_tokens=max_tokens,
            eos_token_ids=eos_token_ids,
            temperature=temperature,
            top_p=top_p,
            cancel_event=cancel_event,
        )

    def status(self) -> dict[str, Any]:
        return {
            **super().status(),
            "mode": self.mode,
            "draft_model": f"built-in ({len(self.mtp_modules)} MTP head(s), k≤{self.max_draft_tokens})",
            **self.stats.to_telemetry(
                draft_precision=self.draft_precision,
                precision_warning=self.precision_warning,
                baseline_tps_est=self._last_baseline_tps,
            ),
        }
