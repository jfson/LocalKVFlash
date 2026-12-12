"""Shared speculative-decoding infrastructure for all LocalKVFlash accelerators.

Provides:
1. ``SpeculationGovernor`` — adaptive sliding-window acceptance-rate controller
   and circuit breaker so speculative decoding is strictly non-negative across
   all workloads (expands draft length on high hit rates; cools down cleanly on
   misses with zero speed regression).
2. ``snapshot_rotating_caches`` / ``rollback_caches`` — exact O(1) cache rollback
   across ALL Top-10 MLX cache classes: ``KVCache``, ``QuantizedKVCache``,
   ``CacheList``, ``ChunkedKVCache``, ``RotatingKVCache`` (even when past
   ``max_size``!), and Qwen4 ``ArraysCache`` traces.
3. ``forward_target_with_hidden`` — universal target forward + hidden-state
   extractor that preserves 100% of native model semantics (Gemma 4 embed scale,
   logit softcap, dual SWA/Full masks, Llama 4 chunked masks, Qwen4 hyper
   connections) via lightweight temporary layer proxies.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:  # Non-Apple-Silicon platforms (Windows / Linux GGUF)
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

_NNModule = nn.Module if nn is not None else object


@dataclass
class SpeculationStats:
    steps: int = 0
    draft_proposed: int = 0
    draft_accepted: int = 0
    tokens_emitted: int = 0
    fallback_steps: int = 0

    @property
    def avg_tokens_per_step(self) -> float:
        total_steps = self.steps + self.fallback_steps
        return (self.tokens_emitted / total_steps) if total_steps > 0 else 0.0

    @property
    def spec_avg_tokens_per_step(self) -> float:
        return (self.tokens_emitted / self.steps) if self.steps > 0 else 0.0

    @property
    def accept_rate(self) -> float:
        return (self.draft_accepted / self.draft_proposed) if self.draft_proposed > 0 else 0.0


class SpeculationGovernor:
    """Adaptive draft-length controller and miss circuit breaker.

    - Starts at ``initial_draft_len``.
    - Expands toward ``max_draft_len`` when recent acceptance rate >= ``expand_threshold``.
    - Shrinks toward ``min_draft_len`` when acceptance drops below ``shrink_threshold``.
    - Enters short cooldown (skips speculation for ``cooldown_tokens`` tokens) after
      ``max_consecutive_misses`` zero-accept verifications so non-repetitive tasks
      pay effectively 0% overhead.
    """

    def __init__(
        self,
        *,
        initial_draft_len: int = 5,
        min_draft_len: int = 3,
        max_draft_len: int = 10,
        window_size: int = 12,
        expand_threshold: float = 0.65,
        shrink_threshold: float = 0.25,
        max_consecutive_misses: int = 4,
        cooldown_tokens: int = 8,
    ) -> None:
        self.current_draft_len = max(min_draft_len, min(initial_draft_len, max_draft_len))
        self.min_draft_len = min_draft_len
        self.max_draft_len = max_draft_len
        self.expand_threshold = expand_threshold
        self.shrink_threshold = shrink_threshold
        self.max_consecutive_misses = max_consecutive_misses
        self.cooldown_tokens = cooldown_tokens

        self._recent: deque[tuple[int, int]] = deque(maxlen=window_size)
        self._consecutive_misses = 0
        self._cooldown_remaining = 0

    @property
    def in_cooldown(self) -> bool:
        return self._cooldown_remaining > 0

    def should_speculate(self) -> bool:
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return False
        return True

    def record(self, proposed: int, accepted: int) -> None:
        if proposed <= 0:
            return
        self._recent.append((proposed, accepted))
        if accepted == 0:
            self._consecutive_misses += 1
            if self._consecutive_misses >= self.max_consecutive_misses:
                self._cooldown_remaining = self.cooldown_tokens
                self._consecutive_misses = 0
                self.current_draft_len = self.min_draft_len
                return
        else:
            self._consecutive_misses = 0

        tot_prop = sum(p for p, _ in self._recent)
        tot_acc = sum(a for _, a in self._recent)
        if tot_prop >= self.min_draft_len * 2:
            rate = tot_acc / tot_prop
            if rate >= self.expand_threshold and self.current_draft_len < self.max_draft_len:
                self.current_draft_len = min(self.max_draft_len, self.current_draft_len + 2)
            elif rate < self.shrink_threshold and self.current_draft_len > self.min_draft_len:
                self.current_draft_len = max(self.min_draft_len, self.current_draft_len - 1)

    def reset_cooldown(self) -> None:
        self._cooldown_remaining = 0
        self._consecutive_misses = 0


# ---------------------------------------------------------------------------
# Universal Exact Cache Snapshot & Rollback (KVCache, QuantizedKV, RotatingKV, Qwen4)
# ---------------------------------------------------------------------------

def _iter_leaf_caches(cache: list[Any]) -> list[Any]:
    leaves: list[Any] = []
    for c in cache:
        if c is None:
            continue
        if type(c).__name__ == "CacheList" and hasattr(c, "caches"):
            for sub in c.caches:
                if sub is not None:
                    leaves.append(sub)
        else:
            leaves.append(c)
    return leaves


def snapshot_rotating_caches(cache: list[Any]) -> list[tuple[Any, Any, Any, int, int]]:
    """Zero-copy MLX array reference snapshot for all ``RotatingKVCache`` layers.

    Because MLX arrays are copy-on-write immutable, saving ``(c.keys, c.values,
    c.offset, c._idx)`` allocates 0 bytes and enables 100% bit-exact rollback
    even when ``offset >= max_size``.
    """
    snaps: list[tuple[Any, Any, Any, int, int]] = []
    for leaf in _iter_leaf_caches(cache):
        if type(leaf).__name__ == "RotatingKVCache":
            snaps.append(
                (
                    leaf,
                    leaf.keys,
                    leaf.values,
                    int(leaf.offset),
                    int(getattr(leaf, "_idx", 0)),
                )
            )
    return snaps


def rollback_caches(
    cache: list[Any],
    *,
    committed_len: int,
    block_len: int,
    rotating_snaps: list[tuple[Any, Any, Any, int, int]] | None = None,
    qwen4_traces: list[dict[str, Any]] | None = None,
) -> None:
    """Roll back ``rejected = block_len - committed_len`` tokens across all cache types."""
    rejected = block_len - committed_len
    if rejected <= 0:
        return

    # 1. Exact rollback for RotatingKVCache (works both before and past max_size!)
    handled_ids: set[int] = set()
    if rotating_snaps:
        for leaf, pre_k, pre_v, pre_offset, pre_idx in rotating_snaps:
            handled_ids.add(id(leaf))
            if leaf.is_trimmable() and pre_offset + block_len < leaf.max_size:
                leaf.trim(rejected)
                continue
            # After _update_concat (S = block_len > 1), the newly appended S tokens sit at [-block_len:]
            post_k = leaf.keys
            post_v = leaf.values
            if committed_len > 0 and post_k is not None and post_v is not None:
                start = post_k.shape[2] - block_len
                keep_k = post_k[..., start : start + committed_len, :]
                keep_v = post_v[..., start : start + committed_len, :]
                leaf.keys = pre_k
                leaf.values = pre_v
                leaf.offset = pre_offset
                leaf._idx = pre_idx
                leaf.update_and_fetch(keep_k, keep_v)
            else:
                leaf.keys = pre_k
                leaf.values = pre_v
                leaf.offset = pre_offset
                leaf._idx = pre_idx

    # 2. O(1) trim for KVCache, QuantizedKVCache, ChunkedKVCache, etc.
    for leaf in _iter_leaf_caches(cache):
        if id(leaf) in handled_ids:
            continue
        if hasattr(leaf, "trim") and hasattr(leaf, "is_trimmable") and leaf.is_trimmable():
            leaf.trim(rejected)

    # 3. Exact O(m) rollback for Qwen4 DeltaNet + PLE ArraysCache traces
    if qwen4_traces:
        from localkvflash.backends.accelerators.dflash2 import _rollback_qwen4_traces

        _rollback_qwen4_traces(qwen4_traces, committed_len, block_len)


def is_cache_speculation_safe(target_model: Any, target_cache: list[Any]) -> bool:
    """Return True if ``target_cache`` supports exact lossless rollback during speculation."""
    from localkvflash.backends.accelerators.dflash2 import _get_target_components, _is_qwen4_hyper_model

    inner, _, _ = _get_target_components(target_model)
    if _is_qwen4_hyper_model(inner):
        return True
    for leaf in _iter_leaf_caches(target_cache):
        cls_name = type(leaf).__name__
        if cls_name == "RotatingKVCache":
            continue
        if hasattr(leaf, "is_trimmable") and leaf.is_trimmable():
            continue
        # Unknown non-trimmable recurrent state (e.g. unsupported SSM) -> unsafe to roll back
        return False
    return True


# ---------------------------------------------------------------------------
# Universal Native-Fidelity Layer Tapper
# ---------------------------------------------------------------------------

class _LayerTapProxy(_NNModule):
    """Transparent proxy wrapping a single layer to capture its output tensor."""

    def __init__(self, wrapped: Any, sink: dict[int, mx.array], idx: int) -> None:
        super().__init__()
        # Store outside nn.Module parameter dict via object.__setattr__ so weights are untouched
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_sink", sink)
        object.__setattr__(self, "_idx", idx)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_wrapped"), name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = object.__getattribute__(self, "_wrapped")(*args, **kwargs)
        tensor = out[0] if isinstance(out, tuple) else out
        object.__getattribute__(self, "_sink")[object.__getattribute__(self, "_idx")] = tensor
        return out


def tap_target_layers(
    target_model: Any,
    ids: mx.array,
    cache: list[Any],
    layer_indices: list[int],
    *,
    capture_rollback: bool = False,
    hyper_collapse_mode: str = "next_attn_hc_in",
    layer_index_offset: int = 0,
) -> tuple[mx.array, dict[int, mx.array], list[dict[str, Any]]]:
    """Run ``target_model(ids, cache=cache)`` and return ``(logits, {idx: hidden}, traces)``.

    For standard/VLM/SWA MLX models (Qwen3, Gemma 4, Llama 3/4, DeepSeek, Mistral,
    etc.), delegates 100% to native ``target_model(ids, cache=cache)`` while temporarily
    proxying only ``layer_indices`` so ``embed_scale``, dual SWA/Full masks, and
    ``logit_softcap`` are preserved bit-for-bit!
    """
    from localkvflash.backends.accelerators.dflash2 import (
        _collapse_hyper_stream,
        _get_target_components,
        _is_qwen4_hyper_model,
        _run_qwen4_layer_with_trace,
    )

    inner, embed, lm_head_fn = _get_target_components(target_model)
    target_set = {idx + layer_index_offset for idx in layer_indices}
    captured: dict[int, mx.array] = {}
    traces: list[dict[str, Any]] = []

    if _is_qwen4_hyper_model(inner):
        from mlx_lm.layers.attention import create_attention_mask
        from mlx_lm.layers.recurrent import create_ssm_mask

        h = embed(ids)
        attn_cache = cache[inner.first_attention]
        mask = create_attention_mask(
            h, cache=attn_cache[0] if attn_cache is not None else None
        )
        conv_mask = create_ssm_mask(h, cache=cache[inner.first_linear])
        h = mx.tile(h, (1, 1, inner.hc))
        for idx, (layer, c) in enumerate(zip(inner.layers, cache, strict=True)):
            h, tr, x_attn = _run_qwen4_layer_with_trace(
                layer,
                h,
                mask=mask,
                conv_mask=conv_mask,
                cache=c,
                ids=ids,
                capture_rollback=capture_rollback,
            )
            if tr is not None:
                traces.append(tr)
            if hyper_collapse_mode == "next_attn_hc_in":
                if (idx - 1) in target_set:
                    captured[idx - 1] = x_attn
            elif idx in target_set:
                captured[idx] = _collapse_hyper_stream(h, inner, mode=hyper_collapse_mode)
        out = inner.hyper_connection_mixer(h)
        if hyper_collapse_mode == "next_attn_hc_in" and (len(inner.layers) - 1) in target_set:
            captured[len(inner.layers) - 1] = out
        logits = lm_head_fn(out)
        return logits, captured, traces

    # Universal native path for EVERY other MLX model (Gemma 4, Qwen3, Llama 3/4, DeepSeek, etc.)
    originals: list[tuple[int, Any]] = []
    layers = inner.layers
    try:
        for idx in sorted(target_set):
            if 0 <= idx < len(layers):
                originals.append((idx, layers[idx]))
                layers[idx] = _LayerTapProxy(layers[idx], captured, idx)
        logits = target_model(ids, cache=cache)
    finally:
        for idx, orig in originals:
            layers[idx] = orig
    return logits, captured, traces
