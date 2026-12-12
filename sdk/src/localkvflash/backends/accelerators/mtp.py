"""Tier 2 open-source accelerator: Native Built-in MTP (Multi-Token Prediction).

Zero extra download & zero extra VRAM when a target model already ships built-in
MTP heads (e.g., DeepSeek V3/V3.2, Qwen3.5/Qwen4 native MTP, GLM-4.7/5, MiniMax-M2).

- Safely probes the loaded MLX target model for live MTP modules (``mtp``,
  ``mtp_layers``, ``nextn_predict_layers``).
- Uses ``governor.tap_target_layers`` + ``SpeculationGovernor`` + ``rollback_caches``
  for 100% lossless greedy equivalence.
- Strictly fail-safe: if MTP weights were stripped during quantization or an
  unsupported custom signature is encountered, returns ``can_accelerate() == False``
  and never breaks model loading or generation.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Iterator

try:
    import mlx.core as mx
except ImportError:  # Non-Apple-Silicon platforms (Windows / Linux GGUF)
    mx = None  # type: ignore[assignment]

from localkvflash.backends.accelerators.dflash2 import _get_target_components
from localkvflash.backends.accelerators.governor import (
    SpeculationGovernor,
    SpeculationStats,
    is_cache_speculation_safe,
    rollback_caches,
    snapshot_rotating_caches,
    tap_target_layers,
)
from localkvflash.core.kernel import BasePlugin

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


class NativeMTPAccelerator(BasePlugin):
    """Zero-download speculative decoder driven by target model's built-in MTP heads."""

    def __init__(
        self,
        mtp_modules: list[Any],
        *,
        num_draft_tokens: int | None = None,
    ) -> None:
        super().__init__(name="mtp", kind="accelerator")
        self.mtp_modules = list(mtp_modules)
        self.num_draft_tokens = int(num_draft_tokens or max(1, len(self.mtp_modules)))
        self.stats = SpeculationStats()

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

    def can_accelerate(self, target_model: Any, target_cache: list[Any]) -> bool:
        if not self.mtp_modules:
            return False
        inner, _, _ = _get_target_components(target_model)
        if not hasattr(inner, "layers") or not inner.layers:
            return False
        return is_cache_speculation_safe(target_model, target_cache)

    def _predict_next_from_mtp(
        self,
        mtp_head: Any,
        prev_hidden: mx.array,
        tok_emb: mx.array,
        lm_head_fn: Callable[[mx.array], mx.array],
    ) -> tuple[int, mx.array]:
        """Run one MTP head step and return ``(draft_token_id, next_hidden)``."""
        # Standard DeepSeek-V3 / Qwen3.5 / GLM MTP head structure:
        #   enorm(tok_emb) + hnorm(prev_hidden) -> eh_proj -> transformer block -> shared_head/norm -> lm_head
        if hasattr(mtp_head, "eh_proj"):
            e = mtp_head.enorm(tok_emb) if hasattr(mtp_head, "enorm") else tok_emb
            h = mtp_head.hnorm(prev_hidden) if hasattr(mtp_head, "hnorm") else prev_hidden
            fused = mtp_head.eh_proj(mx.concatenate([e, h], axis=-1))
            if hasattr(mtp_head, "transformer_layer"):
                out_h = mtp_head.transformer_layer(fused, mask=None, cache=None)
            elif hasattr(mtp_head, "layer"):
                out_h = mtp_head.layer(fused, mask=None, cache=None)
            else:
                out_h = fused
            if hasattr(mtp_head, "shared_head") and callable(mtp_head.shared_head):
                logits = mtp_head.shared_head(out_h)
            else:
                normed = mtp_head.norm(out_h) if hasattr(mtp_head, "norm") else out_h
                logits = lm_head_fn(normed)
            tok_id = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            return tok_id, out_h

        # Direct callable MTP head: `mtp_head(prev_hidden, tok_emb)` -> hidden or logits
        out = mtp_head(prev_hidden, tok_emb)
        if isinstance(out, tuple):
            out_h, logits = out[0], out[1]
        else:
            out_h = out
            logits = lm_head_fn(out_h)
        tok_id = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        return tok_id, out_h

    def decode_loop(
        self,
        *,
        target_model: Any,
        target_cache: list[Any],
        initial_hidden: mx.array,
        first_token: int,
        sample_fn: Callable[[mx.array], mx.array],
        max_tokens: int,
        eos_token_ids: set[int],
        temperature: float = 0.0,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[int]:
        if max_tokens <= 0:
            return

        inner, embed, lm_head_fn = _get_target_components(target_model)
        last_layer_idx = len(inner.layers) - 1
        governor = SpeculationGovernor(
            initial_draft_len=self.num_draft_tokens,
            min_draft_len=1,
            max_draft_len=max(1, len(self.mtp_modules)),
            max_consecutive_misses=5,
            cooldown_tokens=6,
        )

        emitted = 1
        yield first_token
        if first_token in eos_token_ids or emitted >= max_tokens:
            return

        current_token = first_token
        cur_hidden = initial_hidden[:, -1:, :]

        while emitted < max_tokens:
            if cancel_event is not None and cancel_event.is_set():
                break

            draft_tokens: list[int] = []
            if governor.should_speculate() and (max_tokens - emitted) >= 2:
                k = min(governor.current_draft_len, len(self.mtp_modules), max_tokens - emitted)
                h_step = cur_hidden
                t_step = current_token
                try:
                    for idx in range(k):
                        tok_emb = embed(mx.array([[t_step]], dtype=mx.int32))
                        d_tok, h_step = self._predict_next_from_mtp(
                            self.mtp_modules[idx], h_step, tok_emb, lm_head_fn
                        )
                        draft_tokens.append(d_tok)
                        t_step = d_tok
                except Exception as exc:
                    logger.warning("Native MTP draft step failed (%s); falling back to single step", exc)
                    draft_tokens = []

            verify_ids_list = [current_token] + draft_tokens
            block_len = len(verify_ids_list)
            verify_ids = mx.array([verify_ids_list], dtype=mx.int32)
            rotating_snaps = snapshot_rotating_caches(target_cache)

            target_logits, captured, rollback_traces = tap_target_layers(
                target_model,
                verify_ids,
                target_cache,
                [last_layer_idx],
                capture_rollback=bool(draft_tokens),
            )
            step_hidden = captured[last_layer_idx]

            if temperature <= 0.0:
                target_preds = [int(x) for x in mx.argmax(target_logits[0], axis=-1).tolist()]
            else:
                target_preds = [
                    int(sample_fn(target_logits[:, i : i + 1, :]).item())
                    for i in range(block_len)
                ]

            accepted = 0
            for i in range(len(draft_tokens)):
                if target_preds[i] == draft_tokens[i]:
                    accepted += 1
                else:
                    break

            committed_len = 1 + accepted
            bonus_token = int(target_preds[accepted])

            if block_len - committed_len > 0:
                rollback_caches(
                    target_cache,
                    committed_len=committed_len,
                    block_len=block_len,
                    rotating_snaps=rotating_snaps,
                    qwen4_traces=rollback_traces,
                )

            cur_hidden = step_hidden[:, committed_len - 1 : committed_len, :]
            if draft_tokens:
                governor.record(len(draft_tokens), accepted)
                self.stats.steps += 1
                self.stats.draft_proposed += len(draft_tokens)
                self.stats.draft_accepted += accepted
            else:
                self.stats.fallback_steps += 1
            self.stats.tokens_emitted += accepted + 1

            confirmed = draft_tokens[:accepted] + [bonus_token]
            stopped = False
            for tok_id in confirmed:
                if emitted >= max_tokens:
                    stopped = True
                    break
                emitted += 1
                yield tok_id
                if tok_id in eos_token_ids:
                    stopped = True
                    break
            if stopped:
                break
            current_token = bonus_token

    def status(self) -> dict[str, Any]:
        return {
            **super().status(),
            "mode": self.mode,
            "draft_model": f"built-in ({len(self.mtp_modules)} MTP head(s))",
            "avg_tokens_per_step": round(self.stats.avg_tokens_per_step, 2),
            "accept_rate": round(self.stats.accept_rate, 3),
        }
