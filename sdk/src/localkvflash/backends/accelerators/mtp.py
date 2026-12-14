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
    _apply_top_p_probs,
)
from localkvflash.backends.accelerators.governor import (
    SpeculationGovernor,
    is_cache_speculation_safe,
)

logger = logging.getLogger(__name__)


def find_native_mtp_modules(target_model: Any) -> list[Any]:
    """Locate live built-in MTP head modules attached to ``target_model`` (if any)."""
    inner, _, _ = _get_target_components(target_model)
    for owner in (target_model, inner, getattr(target_model, "language_model", None)):
        if owner is None:
            continue
        for attr in ("mtp_layers", "nextn_predict_layers", "mtp"):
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
    def try_attach(cls, target_model: Any) -> "NativeMTPAccelerator | None":
        mods = find_native_mtp_modules(target_model)
        if not mods:
            return None
        logger.info("Detected %d built-in native MTP head(s) on target model", len(mods))
        return cls(mods)

    @property
    def mode(self) -> str:
        return "mtp"

    def tap_layer_ids(self, target_model: Any) -> list[int]:
        inner, _, _ = _get_target_components(target_model)
        if hasattr(inner, "layers") and inner.layers:
            return [len(inner.layers) - 1]
        return []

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
        try:
            from mlx_lm.models.cache import KVCache

            return [KVCache() for _ in self.mtp_modules]
        except Exception:
            return [None for _ in self.mtp_modules]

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
        return _MTPSession(
            embed=embed,
            lm_head_fn=lm_head_fn,
            last_layer_idx=last_idx,
            cur_hidden=h[:, -1:, :] if h is not None else None,
            mtp_caches=self._make_mtp_caches(),
            cache_supported=[True for _ in self.mtp_modules],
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
    ) -> tuple[int, mx.array, Any | None]:
        """Run one MTP head step and return ``(draft_token_id, next_hidden, optional_probs)``."""
        if hasattr(mtp_head, "eh_proj"):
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
            probs = _apply_top_p_probs(last_lg, temperature=temperature, top_p=top_p)[0]
            tok_id = int(mx.random.categorical(mx.log(probs + 1e-12)).item())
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
    ) -> DraftProposal:
        if session.cur_hidden is None or max_k <= 0:
            return DraftProposal(tokens=[])
        k = min(int(max_k), self.max_draft_tokens)
        pre_offsets = [
            int(c.offset) if (c is not None and hasattr(c, "offset")) else 0
            for c in session.mtp_caches
        ]
        draft_tokens: list[int] = []
        probs_list: list[Any] = []
        h_step = session.cur_hidden
        t_step = anchor_token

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
            # Always trim speculative entries from MTP caches; committed hidden states re-anchor cleanly
            for c, pre_off in zip(session.mtp_caches, pre_offsets, strict=True):
                if c is not None and hasattr(c, "offset") and hasattr(c, "trim"):
                    delta = int(c.offset) - pre_off
                    if delta > 0 and c.is_trimmable():
                        c.trim(delta)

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
        if step_h is None:
            return
        # Advance primary MTP KV cache over committed prefix tokens if transformer_layer uses cache
        if committed_len > 1 and session.cache_supported and session.cache_supported[0]:
            mtp0 = self.mtp_modules[0]
            if hasattr(mtp0, "eh_proj") and (hasattr(mtp0, "transformer_layer") or hasattr(mtp0, "layer")):
                try:
                    c_embs = session.embed(mx.array([verify_ids[: committed_len - 1]], dtype=mx.int32))
                    e = mtp0.enorm(c_embs) if hasattr(mtp0, "enorm") else c_embs
                    h_in = mtp0.hnorm(step_h[:, : committed_len - 1, :]) if hasattr(mtp0, "hnorm") else step_h[:, : committed_len - 1, :]
                    fused = mtp0.eh_proj(mx.concatenate([e, h_in], axis=-1))
                    _ = self._run_mtp_layer(session, 0, mtp0, fused)
                except Exception:
                    session.cache_supported[0] = False
                    session.mtp_caches[0] = None
        session.cur_hidden = step_h[:, committed_len - 1 : committed_len, :]

    def on_fallback_step(
        self,
        session: _MTPSession,
        *,
        emitted_token: int,
        captured_hidden: dict[int, Any] | None = None,
        reanchored: bool = False,
    ) -> None:
        if captured_hidden and session.last_layer_idx in captured_hidden:
            if reanchored:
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
