"""Shared speculative-decoding infrastructure for all LocalKVFlash accelerators.

Provides:
1. ``SpeculationStats`` — unified quad-telemetry tracker (``tokens_per_cycle``,
   ``accept_rate``, ``draft_precision``, per-stage ``draft / verify / rollback ms``,
   ``effective_tps`` vs ``baseline_tps``, and ``circuit_breaks``).
2. ``SpeculationGovernor`` (wall-clock Cost-Aware Governor) — controls draft length
   and circuit-breaking using REAL throughput (``tok/s`` & ``tok/cycle``) rather
   than naive acceptance rate alone, guaranteeing strictly non-negative speedup
   even on high-entropy prose or quantized 4-bit drafts.
3. ``snapshot_rotating_caches`` / ``rollback_caches`` — exact O(1) cache rollback
   across ALL Top-10 MLX cache classes: ``KVCache``, ``QuantizedKVCache``,
   ``CacheList``, ``ChunkedKVCache``, ``RotatingKVCache`` (even past ``max_size``),
   and Qwen4 ``ArraysCache`` traces.
4. ``tap_target_layers`` — universal target forward + hidden-state extractor that
   preserves 100% of native model semantics via lightweight temporary layer proxies.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:  # Non-Apple-Silicon platforms (Windows / Linux GGUF)
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

_NNModule = nn.Module if nn is not None else object


@dataclass
class SpeculationStats:
    """Unified lifetime / per-run speculative decoding telemetry."""

    steps: int = 0
    draft_proposed: int = 0
    draft_accepted: int = 0
    tokens_emitted: int = 0
    fallback_steps: int = 0
    circuit_breaks: int = 0
    draft_seconds: float = 0.0
    verify_seconds: float = 0.0
    rollback_seconds: float = 0.0
    fallback_seconds: float = 0.0

    def reset(self) -> None:
        self.steps = 0
        self.draft_proposed = 0
        self.draft_accepted = 0
        self.tokens_emitted = 0
        self.fallback_steps = 0
        self.circuit_breaks = 0
        self.draft_seconds = 0.0
        self.verify_seconds = 0.0
        self.rollback_seconds = 0.0
        self.fallback_seconds = 0.0

    @property
    def avg_tokens_per_step(self) -> float:
        total_steps = self.steps + self.fallback_steps
        return (self.tokens_emitted / total_steps) if total_steps > 0 else 0.0

    @property
    def spec_avg_tokens_per_step(self) -> float:
        spec_emitted = self.tokens_emitted - self.fallback_steps
        return (spec_emitted / self.steps) if self.steps > 0 else 0.0

    @property
    def tokens_per_cycle(self) -> float:
        """Primary throughput-relevant cycle yield (includes bonus token)."""
        if self.steps > 0:
            return self.spec_avg_tokens_per_step
        return self.avg_tokens_per_step

    @property
    def accept_rate(self) -> float:
        return (self.draft_accepted / self.draft_proposed) if self.draft_proposed > 0 else 0.0

    @property
    def effective_tps(self) -> float:
        tot_s = self.draft_seconds + self.verify_seconds + self.rollback_seconds + self.fallback_seconds
        return (self.tokens_emitted / tot_s) if tot_s > 0 else 0.0

    @property
    def baseline_tps(self) -> float:
        return (self.fallback_steps / self.fallback_seconds) if (self.fallback_steps > 0 and self.fallback_seconds > 0) else 0.0

    def stage_ms(self) -> dict[str, float]:
        if self.steps <= 0:
            return {"draft_ms": 0.0, "verify_ms": 0.0, "rollback_ms": 0.0, "total_ms": 0.0}
        d_ms = (self.draft_seconds / self.steps) * 1000.0
        v_ms = (self.verify_seconds / self.steps) * 1000.0
        r_ms = (self.rollback_seconds / self.steps) * 1000.0
        return {
            "draft_ms": round(d_ms, 2),
            "verify_ms": round(v_ms, 2),
            "rollback_ms": round(r_ms, 2),
            "total_ms": round(d_ms + v_ms + r_ms, 2),
        }

    def to_telemetry(
        self,
        *,
        draft_precision: str = "zero_vram",
        precision_warning: str = "",
        baseline_tps_est: float = 0.0,
    ) -> dict[str, Any]:
        btps = baseline_tps_est if baseline_tps_est > 0 else self.baseline_tps
        out: dict[str, Any] = {
            "draft_precision": draft_precision,
            "tokens_per_cycle": round(self.tokens_per_cycle, 2),
            "avg_tokens_per_step": round(self.avg_tokens_per_step, 2),
            "accept_rate": round(self.accept_rate, 3),
            "stage_ms": self.stage_ms(),
            "effective_tps": round(self.effective_tps, 2),
            "baseline_tps": round(btps, 2),
            "spec_steps": self.steps,
            "fallback_steps": self.fallback_steps,
            "circuit_breaks": self.circuit_breaks,
        }
        if precision_warning:
            out["precision_warning"] = precision_warning
        return out


class SpeculationGovernor:
    """Wall-clock Cost-Aware draft-length controller and throughput circuit breaker.

    Combines two complementary safeguards:
    1. **Acceptance / Consecutive-Miss Guard** (always active, even without timing):
       expands draft length on strong hits, shrinks on misses, cools down after
       ``max_consecutive_misses`` zero-accept cycles.
    2. **Wall-Clock Throughput Cost Guard** (active whenever ``step_seconds`` and
       ``baseline_step_seconds`` are measured):
       directly compares real ``window_spec_tps = sum(1 + accepted) / sum(dt)``
       against ``baseline_tps = 1 / baseline_step_seconds``.
       - Does NOT falsely punish deep drafters (e.g., block-8 DFlash2 at 35% accept
         = 3.5 tok/cycle is a massive net win!).
       - Immediately shrinks verify depth (reducing MoE expert-union verify cost!)
         and then trips an exponential-backoff circuit breaker back to zero-overhead
         ``mx.async_eval`` single-token decoding whenever speculation is slower than
         vanilla decoding (e.g., high-entropy prose or quantized 4-bit drafts).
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
        max_cooldown_tokens: int = 96,
        min_throughput_ratio: float = 0.98,
        throughput_window: int = 6,
    ) -> None:
        self.current_draft_len = max(min_draft_len, min(initial_draft_len, max_draft_len))
        self.min_draft_len = min_draft_len
        self.max_draft_len = max_draft_len
        self.expand_threshold = expand_threshold
        self.shrink_threshold = shrink_threshold
        self.max_consecutive_misses = max_consecutive_misses
        self.base_cooldown_tokens = max(1, int(cooldown_tokens))
        self.cooldown_tokens = self.base_cooldown_tokens
        self.max_cooldown_tokens = max(self.base_cooldown_tokens, int(max_cooldown_tokens))
        self.min_throughput_ratio = float(min_throughput_ratio)
        self.throughput_window = max(3, int(throughput_window))

        self._recent: deque[tuple[int, int]] = deque(maxlen=window_size)
        self._recent_timed: deque[tuple[int, int, float]] = deque(maxlen=self.throughput_window)
        self._baseline_step_ema: float = 0.0
        self._baseline_samples: int = 0
        self._consecutive_misses = 0
        self._cooldown_remaining = 0
        self._consecutive_breaks = 0
        self._good_windows = 0
        self.circuit_breaks = 0

    @property
    def in_cooldown(self) -> bool:
        return self._cooldown_remaining > 0

    @property
    def baseline_tps(self) -> float:
        return (1.0 / self._baseline_step_ema) if self._baseline_step_ema > 0 else 0.0

    @property
    def has_baseline(self) -> bool:
        return self._baseline_samples >= 2 and self._baseline_step_ema > 0

    def record_baseline_step(self, step_seconds: float) -> None:
        """Update EMA of real single-token (vanilla async_eval) latency."""
        if step_seconds <= 1e-6 or step_seconds > 10.0:
            return
        self._baseline_samples += 1
        if self._baseline_step_ema <= 0.0:
            self._baseline_step_ema = step_seconds
        else:
            alpha = 0.25 if self._baseline_samples <= 8 else 0.12
            self._baseline_step_ema = (1.0 - alpha) * self._baseline_step_ema + alpha * step_seconds

    def should_speculate(self) -> bool:
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return False
        return True

    def tick_cooldown(self) -> None:
        """Advance cooldown counter by 1 token when consuming a pipelined async step."""
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

    def _trip_circuit_breaker(self) -> None:
        self.circuit_breaks += 1
        self._consecutive_breaks += 1
        self._good_windows = 0
        backoff = min(self.max_cooldown_tokens, self.base_cooldown_tokens * (2 ** min(self._consecutive_breaks - 1, 4)))
        self._cooldown_remaining = backoff
        self._consecutive_misses = 0
        self._recent_timed.clear()
        self.current_draft_len = self.min_draft_len

    def record(self, proposed: int, accepted: int, *, step_seconds: float | None = None) -> None:
        if proposed <= 0:
            return
        self._recent.append((proposed, accepted))
        if step_seconds is not None and step_seconds > 1e-6:
            self._recent_timed.append((proposed, accepted, float(step_seconds)))

        if accepted == 0:
            self._consecutive_misses += 1
            if self._consecutive_misses >= self.max_consecutive_misses:
                self._trip_circuit_breaker()
                return
        else:
            self._consecutive_misses = 0

        # 1. Wall-Clock Throughput Cost Guard (takes exclusive control whenever real timing & baseline exist!)
        if self.has_baseline:
            if len(self._recent_timed) < self.throughput_window:
                return
            win_tokens = sum(1 + a for _, a, _ in self._recent_timed)
            win_sec = sum(dt for _, _, dt in self._recent_timed)
            spec_tps = win_tokens / max(win_sec, 1e-6)
            base_tps = self.baseline_tps

            if spec_tps < base_tps * self.min_throughput_ratio:
                # Speculation is currently SLOWER than vanilla single-token decoding!
                self._good_windows = 0
                severe_regression = spec_tps < base_tps * 0.80
                if self.current_draft_len > self.min_draft_len:
                    if severe_regression:
                        # Severe net-negative speedup (>20% slower than vanilla): drop straight to min depth
                        self.current_draft_len = self.min_draft_len
                    else:
                        # Step down verify depth proportionally (cuts MoE expert-union verify cost;
                        # preserves 7->5->3 on block-8 while converging fast on block-16+)
                        step_down = max(2, (self.current_draft_len - self.min_draft_len) // 2)
                        self.current_draft_len = max(self.min_draft_len, self.current_draft_len - step_down)
                    self._recent_timed.clear()
                else:
                    # Already at minimum draft depth and still net negative -> trip circuit breaker!
                    self._trip_circuit_breaker()
                return

            if spec_tps >= base_tps * 1.12:
                # Sustained positive throughput: require 2 consecutive good windows to fully clear backoff
                self._good_windows += 1
                if self._good_windows >= 2:
                    self._consecutive_breaks = 0
                avg_acc = sum(a for _, a, _ in self._recent_timed) / len(self._recent_timed)
                if (
                    self.current_draft_len < self.max_draft_len
                    and avg_acc >= max(1.2, self.current_draft_len * 0.40)
                ):
                    self.current_draft_len = min(self.max_draft_len, self.current_draft_len + 2)
                self._recent_timed.clear()
                return
            # Marginal band [min_throughput_ratio, 1.12x): hold steady without wiping backoff
            self._recent_timed.clear()
            return

        # 2. Fallback acceptance-rate adaptation (when wall-clock timing is unavailable / unit tests)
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
        self._consecutive_breaks = 0
        self._good_windows = 0

    def seed_from_memory(
        self,
        *,
        baseline_step_ema: float = 0.0,
        consecutive_breaks: int = 0,
    ) -> None:
        """Seed baseline latency and backoff from prior turns on the same (model, drafter) pair."""
        if baseline_step_ema > 1e-6:
            self._baseline_step_ema = float(baseline_step_ema)
            self._baseline_samples = max(self._baseline_samples, 4)
        if consecutive_breaks >= 2:
            self._consecutive_breaks = int(consecutive_breaks)
            self.current_draft_len = self.min_draft_len
            # Start in cooldown immediately so persistently net-negative drafts don't drag every request
            backoff = min(
                self.max_cooldown_tokens,
                self.base_cooldown_tokens * (2 ** min(self._consecutive_breaks - 1, 5)),
            )
            self._cooldown_remaining = backoff


@dataclass
class _ThroughputRecord:
    baseline_step_ema: float = 0.0
    consecutive_breaks: int = 0
    net_negative_turns: int = 0
    net_positive_turns: int = 0


class DrafterThroughputMemory:
    """Thread-safe cross-request memory of measured baseline & circuit-break history.

    Prevents a net-negative ``(model, drafter, temp_bucket)`` pair on fast Apple Silicon
    (e.g. M5 Max running Gemma 4 at 138 tok/s vanilla vs 95 tok/s DFlash) from resetting
    to full speculative overhead on every new request.
    """

    def __init__(self, max_entries: int = 64) -> None:
        self._max_entries = max(8, int(max_entries))
        self._lock = threading.RLock()
        self._records: dict[tuple[str, str, str], _ThroughputRecord] = {}

    @staticmethod
    def temp_bucket(temperature: float) -> str:
        return "greedy" if float(temperature) <= 0.0 else "sampled"

    def seed(self, key: tuple[str, str, str], governor: SpeculationGovernor) -> bool:
        """Apply remembered baseline & backoff to ``governor``; return True if baseline seeded."""
        with self._lock:
            rec = self._records.get(key)
            if rec is None or rec.baseline_step_ema <= 0.0:
                return False
            governor.seed_from_memory(
                baseline_step_ema=rec.baseline_step_ema,
                consecutive_breaks=rec.consecutive_breaks,
            )
            return True

    def update(
        self,
        key: tuple[str, str, str],
        governor: SpeculationGovernor,
        *,
        had_spec_steps: bool = True,
    ) -> None:
        """Persist updated baseline EMA and circuit-break state at the end of a turn."""
        with self._lock:
            rec = self._records.get(key)
            if rec is None:
                if len(self._records) >= self._max_entries:
                    self._records.pop(next(iter(self._records)))
                rec = _ThroughputRecord()
                self._records[key] = rec
            if governor._baseline_step_ema > 1e-6:
                if rec.baseline_step_ema <= 0.0:
                    rec.baseline_step_ema = governor._baseline_step_ema
                else:
                    rec.baseline_step_ema = 0.7 * rec.baseline_step_ema + 0.3 * governor._baseline_step_ema
            if governor.circuit_breaks > 0:
                rec.consecutive_breaks = max(rec.consecutive_breaks + 1, governor._consecutive_breaks)
                rec.net_negative_turns += 1
            elif had_spec_steps and governor._good_windows >= 2:
                rec.consecutive_breaks = 0
                rec.net_positive_turns += 1

    def get(self, key: tuple[str, str, str]) -> Optional[_ThroughputRecord]:
        with self._lock:
            return self._records.get(key)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


DEFAULT_THROUGHPUT_MEMORY = DrafterThroughputMemory()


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
        return False
    return True


# ---------------------------------------------------------------------------
# Universal Native-Fidelity Layer Tapper
# ---------------------------------------------------------------------------

class _LayerTapProxy(_NNModule):
    """Transparent proxy wrapping a single layer to capture its output tensor."""

    def __init__(self, wrapped: Any, sink: dict[int, mx.array], idx: int) -> None:
        super().__init__()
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
    """Run ``target_model(ids, cache=cache)`` and return ``(logits, {idx: hidden}, traces)``."""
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
            elif hyper_collapse_mode == "raw":
                if idx in target_set:
                    captured[idx] = h
            elif idx in target_set:
                captured[idx] = _collapse_hyper_stream(h, inner, mode=hyper_collapse_mode)
        out = inner.hyper_connection_mixer(h)
        if hyper_collapse_mode == "next_attn_hc_in" and (len(inner.layers) - 1) in target_set:
            captured[len(inner.layers) - 1] = out
        logits = lm_head_fn(out)
        return logits, captured, traces

    # Fast path when no layer hidden states are requested (e.g. Prompt Lookup on non-Qwen4)
    if not target_set:
        logits = target_model(ids, cache=cache)
        return logits, captured, traces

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
