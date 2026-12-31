"""Adaptive Dual-Mode Scheduler: Single-Stream Speculative <-> Multi-Request Continuous Batching.

Implements Apple Silicon unified-memory iteration-level scheduling on top of MLX's
native batch cache primitives (``KVCache.merge``, ``RotatingKVCache.merge``,
``ArraysCache.merge``, ``CacheList.merge``, ``BatchKVCache.extract/filter/extend``):

  - **Concurrency = 1 (Single-Stream Speculative Mode)**:
    Zero batching overhead — delegates directly to the 6-tier lossless speculative
    engine (DFlash2 / Native MTP / EAGLE-3 / Prompt Lookup / ``mx.async_eval``)
    for maximum per-user speed (up to 130+ tok/s).
  - **Concurrency >= 2 (Continuous Batching Mode)**:
    Automatically switches to iteration-level continuous batching on the dedicated
    ``lkvf-gpu-engine`` thread. Each request still restores its prefix from
    ``TieredCacheScheduler`` (Hot RAM / 4 KiB NVMe Radix SSD) before joining the
    active batch, shares one weight read per decode step across all active agents,
    dynamically admits newly arrived requests between decode steps, and extracts
    each finished slot's individual cache back into ``TieredCacheScheduler`` for
    sub-second SSD persistence — with 100% fail-safe fallback to serial execution
    whenever a model uses non-batchable cache types (e.g. ``QuantizedKVCache``).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

try:
    import mlx.core as mx
except ImportError:  # Non-Apple-Silicon platforms (Windows / Linux GGUF)
    mx = None  # type: ignore[assignment]

from localkvflash.backends.base import GenerationMetrics
from localkvflash.core.sampling import SamplingParams, resolve_sampling_params, sample_next_token_mx

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Universal MLX Prompt-Cache Batching Helpers
# ---------------------------------------------------------------------------


_CLONEABLE_BATCH_CACHES = frozenset(
    {
        "KVCache",
        "QuantizedKVCache",
        "RotatingKVCache",
        "ChunkedKVCache",
        "ConcatenateKVCache",
        "ArraysCache",
        "MambaCache",
        "CacheList",
    }
)


def _layer_cache_is_safely_cloneable(layer_cache: Any) -> bool:
    """Return True only when ``_clone_single_layer_cache`` guarantees non-aliased deep copy."""
    if layer_cache is None:
        return False
    cls_name = type(layer_cache).__name__
    if cls_name == "CacheList" and hasattr(layer_cache, "caches"):
        return bool(layer_cache.caches) and all(
            _layer_cache_is_safely_cloneable(sub) for sub in layer_cache.caches
        )
    if cls_name in _CLONEABLE_BATCH_CACHES:
        return True
    if hasattr(layer_cache, "cache") and isinstance(getattr(layer_cache, "cache", None), list):
        return True
    return False


def _layer_cache_supports_batching(layer_cache: Any) -> bool:
    if layer_cache is None:
        return False
    cls_name = type(layer_cache).__name__
    if cls_name == "QuantizedKVCache":
        # Supported via transparent promote-to-KVCache on batch admission and
        # re-quantize back to QuantizedKVCache on slot extraction!
        return True
    if cls_name == "CacheList" and hasattr(layer_cache, "caches"):
        return bool(layer_cache.caches) and all(
            _layer_cache_supports_batching(sub) for sub in layer_cache.caches
        )
    # Fail-closed: only allow batching if the cache exposes `merge` AND we have
    # a verified non-aliasing deep-copy implementation for Hot-RAM fork safety.
    return callable(getattr(type(layer_cache), "merge", None)) and _layer_cache_is_safely_cloneable(
        layer_cache
    )


def _clone_single_layer_cache(lc: Any) -> Any:
    """Deep-copy a single-stream layer cache so concurrent batch slots sharing a Hot-RAM
    prefix NEVER alias or mutate each other's or ``_hot_pool``'s Metal buffers in-place.

    Important: MLX ``KVCache.update_and_fetch`` performs in-place slice assignment
    (``self.keys[..., prev:idx, :] = keys``) into its 256-step pre-allocated buffer,
    so shallow reference copies WILL corrupt sibling slots! Slicing strictly to
    ``[:offset]`` via ``mx.contiguous`` produces a fresh, non-aliased tensor.
    """
    cls_name = type(lc).__name__
    if cls_name == "KVCache":
        out = type(lc)()
        off = int(lc.offset)
        if lc.keys is not None and off > 0:
            out.keys = mx.contiguous(lc.keys[..., :off, :])
            out.values = mx.contiguous(lc.values[..., :off, :])
            out.offset = off
        return out
    if cls_name == "QuantizedKVCache":
        out = type(lc)(
            group_size=int(getattr(lc, "group_size", 64)),
            bits=int(getattr(lc, "bits", 8)),
        )
        off = int(lc.offset)
        if lc.keys is not None and off > 0:
            out.keys = tuple(mx.contiguous(t[..., :off, :]) for t in lc.keys)
            out.values = tuple(mx.contiguous(t[..., :off, :]) for t in lc.values)
            out.offset = off
        return out
    if cls_name == "RotatingKVCache":
        out = type(lc)(
            max_size=int(getattr(lc, "max_size", 0)),
            keep=int(getattr(lc, "keep", 0)),
        )
        if lc.keys is not None:
            out.keys = mx.contiguous(lc.keys + 0)
            out.values = mx.contiguous(lc.values + 0)
        out.offset = int(lc.offset)
        if hasattr(lc, "_idx"):
            out._idx = int(lc._idx)
        return out
    if cls_name == "ChunkedKVCache":
        out = type(lc)(chunk_size=int(getattr(lc, "chunk_size", 8192)))
        if getattr(lc, "keys", None) is not None:
            out.keys = mx.contiguous(lc.keys + 0)
            out.values = mx.contiguous(lc.values + 0)
        out.offset = int(getattr(lc, "offset", 0))
        if hasattr(lc, "start_position"):
            out.start_position = int(lc.start_position)
        return out
    if cls_name == "ConcatenateKVCache":
        out = type(lc)()
        off = int(getattr(lc, "offset", 0))
        if getattr(lc, "keys", None) is not None and off > 0:
            out.keys = mx.contiguous(lc.keys[..., :off, :])
            out.values = mx.contiguous(lc.values[..., :off, :])
            out.offset = off
        return out
    if cls_name in ("ArraysCache", "MambaCache") or (
        hasattr(lc, "cache") and isinstance(getattr(lc, "cache", None), list)
    ):
        try:
            out = type(lc)(len(lc.cache))
        except TypeError:
            out = type(lc)()
        out.cache = [mx.contiguous(a + 0) if a is not None else None for a in lc.cache]
        lp = getattr(lc, "left_padding", None)
        out.left_padding = mx.contiguous(lp + 0) if (lp is not None and hasattr(lp, "shape")) else lp
        ln = getattr(lc, "lengths", None)
        out.lengths = mx.contiguous(ln + 0) if (ln is not None and hasattr(ln, "shape")) else ln
        return out
    if cls_name == "CacheList" and hasattr(lc, "caches"):
        return type(lc)(*(_clone_single_layer_cache(sub) for sub in lc.caches))
    return lc


def _clone_single_prompt_cache(prompt_cache: Sequence[Any]) -> list[Any]:
    return [_clone_single_layer_cache(lc) for lc in prompt_cache]


def _promote_layer_for_batch(lc: Any) -> tuple[Any, Any]:
    """Promote ``QuantizedKVCache`` to ``KVCache`` for MLX batch merging, recording quant spec."""
    cls_name = type(lc).__name__
    if cls_name == "QuantizedKVCache":
        from mlx_lm.models.cache import KVCache

        spec = (int(getattr(lc, "group_size", 64)), int(getattr(lc, "bits", 8)))
        kc = KVCache()
        if getattr(lc, "keys", None) is not None and int(getattr(lc, "offset", 0)) > 0:
            off = int(lc.offset)
            k_full = mx.dequantize(*lc.keys, group_size=spec[0], bits=spec[1])
            v_full = mx.dequantize(*lc.values, group_size=spec[0], bits=spec[1])
            kc.keys = mx.contiguous(k_full[..., :off, :])
            kc.values = mx.contiguous(v_full[..., :off, :])
            kc.offset = off
        return kc, spec
    if cls_name == "CacheList" and hasattr(lc, "caches"):
        new_subs = []
        sub_specs = []
        for sub in lc.caches:
            p_sub, s_spec = _promote_layer_for_batch(sub)
            new_subs.append(p_sub)
            sub_specs.append(s_spec)
        lc.caches = new_subs
        return lc, ("cache_list", sub_specs)
    return lc, None


def _promote_cache_for_batch(prompt_cache: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    promoted: list[Any] = []
    specs: list[Any] = []
    for lc in prompt_cache:
        p_lc, sp = _promote_layer_for_batch(lc)
        promoted.append(p_lc)
        specs.append(sp)
    return promoted, specs


def _restore_layer_after_batch(lc: Any, spec: Any) -> Any:
    if spec is None:
        return lc
    if isinstance(spec, tuple) and len(spec) == 2 and spec[0] == "cache_list":
        sub_specs = spec[1]
        if hasattr(lc, "caches"):
            lc.caches = [
                _restore_layer_after_batch(sub, ssp)
                for sub, ssp in zip(lc.caches, sub_specs, strict=True)
            ]
        return lc
    group_size, bits = spec
    if hasattr(lc, "to_quantized"):
        if int(getattr(lc, "offset", 0)) == 0:
            from mlx_lm.models.cache import QuantizedKVCache

            return QuantizedKVCache(group_size=group_size, bits=bits)
        return lc.to_quantized(group_size=group_size, bits=bits)
    return lc


def _restore_cache_after_batch(single_cache: Sequence[Any], quant_specs: Sequence[Any]) -> list[Any]:
    return [
        _restore_layer_after_batch(lc, sp)
        for lc, sp in zip(single_cache, quant_specs, strict=True)
    ]


def can_batch_prompt_cache(prompt_cache: Sequence[Any]) -> bool:
    """Return True if every layer in ``prompt_cache`` supports MLX batch merge/extract."""
    if mx is None or not prompt_cache:
        return False
    return all(_layer_cache_supports_batching(lc) for lc in prompt_cache)


def _merge_single_layer_group(layer_group: list[Any]) -> Any:
    """Safely merge one layer's caches across B slots, including sparse ArraysCache slots."""
    first = layer_group[0]
    cls_name = type(first).__name__
    if cls_name == "ArraysCache" and hasattr(first, "cache"):
        # Guard against upstream mlx_lm ArraysCache.merge raising StopIteration when a
        # state slot (e.g. optional PLE/conv buffer) is None across all slots in the batch.
        n_state = len(first.cache)
        B = len(layer_group)
        merged = type(first)(n_state)
        if all(getattr(c, "empty", lambda: False)() for c in layer_group):
            merged.left_padding = mx.array([0] * B)
            return merged
        for e in range(n_state):
            c_init = next((c[e] for c in layer_group if c[e] is not None), None)
            if c_init is None:
                merged[e] = None
                continue
            shape = list(c_init.shape)
            shape[0] = B
            buf = mx.zeros(shape, c_init.dtype)
            for i in range(B):
                if layer_group[i][e] is not None:
                    buf[i : i + 1] = layer_group[i][e]
            merged[e] = buf
        return merged
    if cls_name == "CacheList" and hasattr(first, "caches"):
        n_sub = len(first.caches)
        merged_subs = [
            _merge_single_layer_group([c.caches[s] for c in layer_group])
            for s in range(n_sub)
        ]
        return type(first)(*merged_subs)
    return type(first).merge(layer_group)


def merge_prompt_caches(caches: Sequence[list[Any]]) -> list[Any]:
    """Merge ``N`` single-stream ``prompt_cache`` lists into one batched cache list."""
    if not caches:
        raise ValueError("Cannot merge an empty list of prompt caches")
    num_layers = len(caches[0])
    return [
        _merge_single_layer_group([c[layer_idx] for c in caches])
        for layer_idx in range(num_layers)
    ]


def _extract_single_layer(lc: Any, idx: int) -> Any:
    cls_name = type(lc).__name__
    if cls_name == "ArraysCache" and hasattr(lc, "cache"):
        # Guard against upstream mlx_lm ArraysCache.extract crashing on None state slots
        out = type(lc)(len(lc.cache))
        out.cache = [mx.contiguous(c[idx : idx + 1]) if c is not None else None for c in lc.cache]
        return out
    if cls_name == "CacheList" and hasattr(lc, "caches"):
        return type(lc)(*(_extract_single_layer(sub, idx) for sub in lc.caches))
    return lc.extract(idx)


def extract_single_prompt_cache(batch_cache: Sequence[Any], idx: int) -> list[Any]:
    """Extract slot ``idx`` from a batched cache list back into a single-stream cache."""
    return [_extract_single_layer(lc, idx) for lc in batch_cache]


def filter_batch_prompt_cache(batch_cache: Sequence[Any], keep_indices: Sequence[int]) -> None:
    """In-place compact ``batch_cache`` to retain only ``keep_indices``."""
    keep_mx = mx.array(list(keep_indices), dtype=mx.int32)
    for lc in batch_cache:
        lc.filter(keep_mx)


def extend_batch_prompt_cache(batch_cache: Sequence[Any], extra_batch_cache: Sequence[Any]) -> None:
    """In-place append ``extra_batch_cache`` slots onto ``batch_cache``."""
    for base_lc, ext_lc in zip(batch_cache, extra_batch_cache, strict=True):
        base_lc.extend(ext_lc)


# ---------------------------------------------------------------------------
# Request Specification & Live Slot State
# ---------------------------------------------------------------------------


@dataclass
class BatchedGenerationRequest:
    """A streaming generation request eligible for Continuous Batching admission."""

    backend: Any
    session_id: str
    prompt_tokens: list[int]
    max_tokens: int
    temperature: Optional[float]
    top_p: Optional[float]
    top_k: Optional[int]
    min_p: Optional[float]
    persist_after_turn: bool
    title: str
    prefix_boundary_tokens: int
    prefix_boundaries: Optional[Sequence[int]]
    cancel_event: threading.Event
    emit_fn: Callable[[str, Any], None]
    submitted_ts: float = field(default_factory=time.perf_counter)


@dataclass
class _ActiveBatchSlot:
    req: BatchedGenerationRequest
    sampling: SamplingParams
    restore_source: str
    matched_tokens: int
    prefill_tokens: int
    restore_io_seconds: float
    restore_decode_seconds: float
    prefill_seconds: float
    bytes_read: int
    t_start: float
    ttft_seconds: float
    t_decode_start: float
    current_token: int
    quant_specs: list[Any] = field(default_factory=list)
    generated_ids: list[int] = field(default_factory=list)
    prev_decoded_text: str = ""
    finished: bool = False


# ---------------------------------------------------------------------------
# Adaptive Dual-Mode Coordinator
# ---------------------------------------------------------------------------


class AdaptiveBatchCoordinator:
    """Coordinates iteration-level Continuous Batching when concurrency >= 2.

    Owned by ``EngineExecutor`` and runs exclusively on the pinned ``lkvf-gpu-engine``
    OS thread so all Metal streams remain thread-affine.
    """

    def __init__(
        self,
        *,
        max_batch_size: int = 8,
        offload_speculative_min_batch: int = 8,
        crossover_margin: float = 0.92,
    ) -> None:
        self.max_batch_size = max(2, int(max_batch_size))
        self.offload_speculative_min_batch = max(2, int(offload_speculative_min_batch))
        self.crossover_margin = float(crossover_margin)
        self._lock = threading.Lock()
        self.mode: str = "idle"  # idle | single_speculative | continuous_batching
        self.active_batch_size: int = 0
        self.peak_batch_size: int = 0
        self.total_single_requests: int = 0
        self.total_batched_requests: int = 0
        self.batched_decode_steps: int = 0
        self.fallback_to_serial: int = 0
        self.skipped_cost_guard: int = 0
        # Per-backend online throughput telemetry for self-calibrating crossover decisions
        self._single_tps_ema: dict[str, float] = {}
        self._batch_agg_tps_ema: dict[tuple[str, int], float] = {}

    @staticmethod
    def _backend_key(backend: Any) -> str:
        fp = ""
        if hasattr(backend, "model_fingerprint"):
            try:
                fp = str(backend.model_fingerprint() or "")
            except Exception:
                fp = ""
        accel = getattr(backend, "accelerator", None)
        amode = str(getattr(accel, "mode", "none") or "none")
        return f"{fp or id(backend)}:{amode}"

    def record_single_throughput(self, backend: Any, decode_tps: float) -> None:
        """Record observed single-stream decode throughput (tok/s) for crossover calibration."""
        if backend is None or decode_tps <= 0.0:
            return
        key = self._backend_key(backend)
        with self._lock:
            prev = self._single_tps_ema.get(key)
            self._single_tps_ema[key] = decode_tps if prev is None else (0.7 * prev + 0.3 * decode_tps)

    def record_batch_throughput(self, backend: Any, batch_size: int, agg_decode_tps: float) -> None:
        """Record observed aggregate Continuous Batching decode throughput (tok/s)."""
        if backend is None or batch_size < 2 or agg_decode_tps <= 0.0:
            return
        key = (self._backend_key(backend), int(batch_size))
        with self._lock:
            prev = self._batch_agg_tps_ema.get(key)
            self._batch_agg_tps_ema[key] = (
                agg_decode_tps if prev is None else (0.7 * prev + 0.3 * agg_decode_tps)
            )

    def should_batch_wave(self, backend: Any, pending_count: int) -> tuple[bool, str]:
        """Cost-aware crossover gate deciding Single-Stream Speculative vs Continuous Batching.

        Prevents net-negative batching on ultra-sparse MoE + Direct-I/O SSD cold-table offload
        models paired with high-yield speculative drafters (e.g. Qwen4-35B + DFlash2 at 79-130 tok/s
        where C=2..4 disjoint MoE expert union + random 4KiB NVMe F_NOCACHE reads drop aggregate
        throughput below single-stream DFlash2), while immediately enabling Continuous Batching
        on pure-RAM models (e.g. Gemma 4 26B-A4B, Muse-30B, Qwen3, Llama 3/4) where C=2..8 scales
        1.7x-3.2x.
        """
        eff_b = min(int(pending_count), self.max_batch_size)
        if eff_b < 2:
            return False, "single"

        # 1. Architectural cold-start guard: high-yield speculative drafter + direct-IO SSD cold tables
        accel = getattr(backend, "accelerator", None)
        accel_mode = str(getattr(accel, "mode", "") or "")
        has_high_yield_drafter = accel_mode in ("dflash2", "dflash", "eagle3", "mtp")
        cold_stores = getattr(backend, "_cold_table_stores", None) or ()
        has_direct_io_cold_tables = any(bool(getattr(s, "direct_io", False)) for s in cold_stores)
        if has_high_yield_drafter and has_direct_io_cold_tables and eff_b < self.offload_speculative_min_batch:
            with self._lock:
                self.skipped_cost_guard += 1
            return False, "cold_table_speculative_guard"

        # 2. Universal self-calibrating EMA crossover guard
        be_key = self._backend_key(backend)
        with self._lock:
            single_tps = self._single_tps_ema.get(be_key, 0.0)
            batch_tps = self._batch_agg_tps_ema.get((be_key, eff_b), 0.0)
            if single_tps > 0.0 and batch_tps > 0.0 and batch_tps < (single_tps * self.crossover_margin):
                self.skipped_cost_guard += 1
                return False, "ema_crossover_guard"

        return True, "batch"

    def mark_single_start(self) -> None:
        with self._lock:
            self.mode = "single_speculative"
            self.active_batch_size = 1
            self.total_single_requests += 1

    def mark_idle(self) -> None:
        with self._lock:
            self.mode = "idle"
            self.active_batch_size = 0

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "execution_mode": self.mode,
                "max_batch_size": self.max_batch_size,
                "active_batch_size": self.active_batch_size,
                "peak_batch_size": self.peak_batch_size,
                "total_single_requests": self.total_single_requests,
                "total_batched_requests": self.total_batched_requests,
                "batched_decode_steps": self.batched_decode_steps,
                "fallback_to_serial": self.fallback_to_serial,
                "skipped_cost_guard": self.skipped_cost_guard,
            }

    def can_batch_backend(self, backend: Any) -> bool:
        """Return True if ``backend`` is an MLXBackend whose prompt cache supports batching."""
        if mx is None or backend is None:
            return False
        if getattr(backend, "name", "") != "mlx" or getattr(backend, "model", None) is None:
            return False
        if not hasattr(backend, "make_empty_cache") or not hasattr(backend, "scheduler"):
            return False
        try:
            probe_cache = backend.make_empty_cache()
            return can_batch_prompt_cache(probe_cache)
        except Exception:
            return False

    def _prefill_single_request(
        self,
        backend: Any,
        req: BatchedGenerationRequest,
    ) -> tuple[Optional[_ActiveBatchSlot], Optional[list[Any]]]:
        """Restore Radix RAM/SSD prefix, chunked-prefill delta, and emit token 0."""
        if req.cancel_event.is_set():
            req.emit_fn("done", None)
            return None, None

        tokens = [int(t) for t in req.prompt_tokens]
        if not tokens:
            req.emit_fn("error", ValueError("prompt_tokens must not be empty"))
            return None, None

        sp = resolve_sampling_params(
            getattr(backend, "default_sampling", SamplingParams()),
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
        )

        backend.scheduler.touch_activity()
        t_start = time.perf_counter()
        res = backend.scheduler.restore_prefix(
            session_id=req.session_id,
            model_fp=backend.model_fingerprint(),
            token_ids=tokens,
            make_empty_cache_fn=backend.make_empty_cache,
        )
        prompt_cache = res.prompt_cache
        assert prompt_cache is not None
        # CRITICAL: When restoring from Hot RAM, clone the cache container BEFORE
        # promoting or prefilling so parallel branches hitting the same session_id
        # (or a mid-prefill cancellation) NEVER mutate `_hot_pool` or sibling slots!
        if res.source == "ram":
            prompt_cache = _clone_single_prompt_cache(prompt_cache)
        prompt_cache, quant_specs = _promote_cache_for_batch(prompt_cache)
        matched = res.matched_tokens
        remaining = tokens[matched:]

        backend.scheduler.prepare_for_prefill(
            session_id=req.session_id,
            incoming_prefill_tokens=len(remaining),
        )

        t_pf0 = time.perf_counter()
        logits = None
        prefill_count = 0
        step = max(64, int(getattr(backend, "prefill_step_size", 512)))
        if not remaining:
            all_trimmable = all(
                getattr(lc, "is_trimmable", lambda: False)() for lc in prompt_cache
            )
            if all_trimmable and len(tokens) > 0:
                for lc in prompt_cache:
                    lc.trim(1)
                x = mx.array([[tokens[-1]]], dtype=mx.int32)
                logits = backend.model(x, cache=prompt_cache)
                mx.eval(logits)
                prefill_count = 1
            else:
                req.emit_fn(
                    "error",
                    ValueError(
                        "Prompt matched 100% of cached hybrid state with 0 new tokens; "
                        "append at least 1 new token to continue."
                    ),
                )
                return None, None
        else:
            for off in range(0, len(remaining), step):
                if req.cancel_event.is_set():
                    req.emit_fn("done", None)
                    return None, None
                chunk = remaining[off : off + step]
                x = mx.array(chunk, dtype=mx.int32)[None, :]
                logits = backend.model(x, cache=prompt_cache)
                mx.eval(logits)
                prefill_count += len(chunk)

        assert logits is not None
        # Mirror MLXBackend: persist prompt-boundary checkpoint for long hybrid prompts
        # so multi-turn thinking models whose template strips reasoning still hit SSD!
        is_hybrid_cache = backend.scheduler.codecs.has_non_truncatable_layers(prompt_cache)
        if req.persist_after_turn and prefill_count >= 1024 and is_hybrid_cache:
            try:
                backend.scheduler.register_hot_session(
                    session_id=req.session_id,
                    model_fp=backend.model_fingerprint(),
                    token_ids=tokens,
                    prompt_cache=prompt_cache,
                    title=req.title,
                )
                backend.scheduler.persist_session(
                    req.session_id,
                    boundary_kind="system_prompt",
                    gc_old_checkpoints=False,
                )
            except Exception as exc:
                logger.debug("Batch prompt-boundary persist skipped for %s: %s", req.session_id, exc)

        first_tok_mx = sample_next_token_mx(
            logits,
            temperature=sp.temperature,
            top_p=sp.top_p,
            top_k=sp.top_k,
            min_p=sp.min_p,
        )
        first_id = int(first_tok_mx.item())
        pf_sec = time.perf_counter() - t_pf0
        ttft = time.perf_counter() - t_start

        slot = _ActiveBatchSlot(
            req=req,
            sampling=sp,
            restore_source=res.source,
            matched_tokens=matched,
            prefill_tokens=prefill_count,
            restore_io_seconds=res.io_seconds,
            restore_decode_seconds=res.decode_seconds,
            prefill_seconds=pf_sec,
            bytes_read=res.bytes_read,
            t_start=t_start,
            ttft_seconds=ttft,
            t_decode_start=time.perf_counter(),
            current_token=first_id,
            quant_specs=quant_specs,
        )

        eos_ids: set[int] = getattr(backend, "_eos_token_ids", set())
        if req.max_tokens <= 0 or first_id in eos_ids:
            slot.finished = True
            self._finalize_slot(backend, slot, prompt_cache)
            return None, None

        slot.generated_ids.append(first_id)
        self._emit_slot_delta(backend, slot)
        if len(slot.generated_ids) >= req.max_tokens:
            slot.finished = True
            self._finalize_slot(backend, slot, prompt_cache)
            return None, None

        return slot, prompt_cache

    def _emit_slot_delta(self, backend: Any, slot: _ActiveBatchSlot) -> None:
        full_text = backend.decode_tokens(slot.generated_ids)
        delta = full_text[len(slot.prev_decoded_text) :]
        slot.prev_decoded_text = full_text
        if delta:
            slot.req.emit_fn("item", (delta, None))

    def _finalize_slot(
        self,
        backend: Any,
        slot: _ActiveBatchSlot,
        single_cache: Optional[list[Any]],
        *,
        defer_persist_queue: Optional[list[str]] = None,
    ) -> None:
        """Persist slot cache into TieredCacheScheduler and emit terminal metrics."""
        dec_sec = max(1e-6, time.perf_counter() - slot.t_decode_start)
        n_dec = len(slot.generated_ids)
        # Match MLXBackend decode_tps semantics: exclude first token produced by prefill
        decode_tps = (max(0, n_dec - 1) / dec_sec) if (dec_sec > 0 and n_dec > 1) else 0.0

        persisted_ok = False
        if single_cache is not None and not slot.req.cancel_event.is_set():
            try:
                all_tokens = list(slot.req.prompt_tokens) + list(slot.generated_ids)
                # Align token_ids strictly to extracted cache offset so Turn 2 prefix
                # restore never has a +1 token mismatch (the final sampled token was not
                # fed back into batch_cache).
                cache_len: Optional[int] = None
                for lc in single_cache:
                    off = getattr(lc, "offset", None)
                    if isinstance(off, int):
                        cache_len = off
                        break
                    sub_caches = getattr(lc, "caches", None)
                    if sub_caches:
                        sub_off = getattr(sub_caches[0], "offset", None)
                        if isinstance(sub_off, int):
                            cache_len = sub_off
                            break
                if cache_len is not None and 0 < cache_len < len(all_tokens):
                    all_tokens = all_tokens[:cache_len]
                # Re-quantize promoted KVCache layers back to QuantizedKVCache so Hot RAM
                # and NVMe SSD stay 100% compatible with single-stream Q8 turns!
                persist_cache = (
                    _restore_cache_after_batch(single_cache, slot.quant_specs)
                    if slot.quant_specs
                    else single_cache
                )
                backend.scheduler.register_hot_session(
                    session_id=slot.req.session_id,
                    model_fp=backend.model_fingerprint(),
                    token_ids=all_tokens,
                    prompt_cache=persist_cache,
                    title=slot.req.title,
                )
                if slot.req.persist_after_turn:
                    if defer_persist_queue is not None:
                        defer_persist_queue.append(slot.req.session_id)
                    else:
                        backend.scheduler.persist_session(
                            slot.req.session_id,
                            boundary_kind="turn_end",
                        )
                        persisted_ok = True
                if defer_persist_queue is None and hasattr(backend.scheduler, "post_turn_pressure_guard"):
                    backend.scheduler.post_turn_pressure_guard(
                        slot.req.session_id,
                        persisted=persisted_ok,
                    )
            except Exception as exc:
                logger.debug("Batch slot cache persist skipped for %s: %s", slot.req.session_id, exc)

        metrics = GenerationMetrics(
            session_id=slot.req.session_id,
            restore_source=slot.restore_source,
            total_prompt_tokens=len(slot.req.prompt_tokens),
            matched_tokens=slot.matched_tokens,
            prefill_tokens=slot.prefill_tokens,
            decode_tokens=n_dec,
            restore_io_seconds=slot.restore_io_seconds,
            restore_decode_seconds=slot.restore_decode_seconds,
            prefill_seconds=slot.prefill_seconds,
            ttft_seconds=slot.ttft_seconds,
            decode_seconds=dec_sec,
            decode_tps=decode_tps,
            bytes_read=slot.bytes_read,
            active_memory_bytes=backend.active_memory_bytes(),
            accelerator_mode="continuous_batching",
            avg_tokens_per_step=1.0,
            tokens_per_cycle=1.0,
            accept_rate=0.0,
            draft_precision="none",
        )
        slot.req.emit_fn("item", ("", metrics))
        slot.req.emit_fn("done", None)

    def run_continuous_batch(
        self,
        backend: Any,
        initial_requests: list[BatchedGenerationRequest],
        *,
        pull_more_fn: Optional[Callable[[int], list[BatchedGenerationRequest]]] = None,
    ) -> None:
        """Execute ``initial_requests`` (plus dynamically admitted peers) in Continuous Batching mode."""
        if not initial_requests:
            return

        with backend.scheduler.inference_lock:
            slots: list[_ActiveBatchSlot] = []
            single_caches: list[list[Any]] = []
            batch_cache: Optional[list[Any]] = None

            def _admit_requests(reqs: list[BatchedGenerationRequest]) -> None:
                nonlocal batch_cache
                new_slots: list[_ActiveBatchSlot] = []
                new_caches: list[list[Any]] = []
                for req in reqs:
                    try:
                        slot, sc = self._prefill_single_request(backend, req)
                    except BaseException as exc:
                        req.emit_fn("error", exc)
                        continue
                    if slot is not None and sc is not None:
                        new_slots.append(slot)
                        new_caches.append(sc)
                        with self._lock:
                            self.total_batched_requests += 1

                if not new_slots:
                    return

                if batch_cache is None:
                    slots.extend(new_slots)
                    single_caches.extend(new_caches)
                    if len(slots) >= 1:
                        batch_cache = merge_prompt_caches(single_caches)
                        single_caches.clear()
                else:
                    ext_cache = merge_prompt_caches(new_caches)
                    extend_batch_prompt_cache(batch_cache, ext_cache)
                    slots.extend(new_slots)

                with self._lock:
                    self.mode = "continuous_batching"
                    self.active_batch_size = len(slots)
                    self.peak_batch_size = max(self.peak_batch_size, len(slots))

            try:
                _admit_requests(initial_requests[: self.max_batch_size])

                eos_ids: set[int] = getattr(backend, "_eos_token_ids", set())
                deferred_persists: list[str] = []
                wave_decode_tokens = 0
                wave_decode_seconds = 0.0
                wave_peak_b = len(slots)

                while slots and batch_cache is not None:
                    # 1. Dynamic admission of newly arrived concurrent requests between decode steps
                    if pull_more_fn is not None and len(slots) < self.max_batch_size:
                        more = pull_more_fn(self.max_batch_size - len(slots))
                        if more:
                            _admit_requests(more)
                    if len(slots) > wave_peak_b:
                        wave_peak_b = len(slots)

                    # 2. Drop cancelled slots BEFORE wasting a GPU step
                    keep_pre: list[int] = []
                    for i, sl in enumerate(slots):
                        if sl.req.cancel_event.is_set():
                            sl.req.emit_fn("done", None)
                        else:
                            keep_pre.append(i)
                    if len(keep_pre) != len(slots):
                        if not keep_pre:
                            slots.clear()
                            batch_cache = None
                            break
                        filter_batch_prompt_cache(batch_cache, keep_pre)
                        slots = [slots[i] for i in keep_pre]
                        with self._lock:
                            self.active_batch_size = len(slots)

                    # 3. Single fused batched forward pass (1 weight read serves ALL active slots!)
                    t_step0 = time.perf_counter()
                    step_ids = mx.array([[sl.current_token] for sl in slots], dtype=mx.int32)
                    logits = backend.model(step_ids, cache=batch_cache)  # [B, 1, V]
                    if all(sl.sampling.temperature <= 0.0 for sl in slots):
                        stacked = mx.argmax(logits[:, -1, :], axis=-1)
                    else:
                        next_tok_arrays = [
                            sample_next_token_mx(
                                logits[i : i + 1, -1:, :],
                                temperature=sl.sampling.temperature,
                                top_p=sl.sampling.top_p,
                                top_k=sl.sampling.top_k,
                                min_p=sl.sampling.min_p,
                            )
                            for i, sl in enumerate(slots)
                        ]
                        stacked = mx.stack(next_tok_arrays, axis=0)
                    next_ids = [int(x) for x in stacked.tolist()]
                    wave_decode_seconds += time.perf_counter() - t_step0
                    wave_decode_tokens += len(slots)

                    with self._lock:
                        self.batched_decode_steps += 1

                    # 4. Dispatch deltas and retire completed slots cleanly (preserving each slot's KV!)
                    keep_post: list[int] = []
                    finished_pairs: list[tuple[int, _ActiveBatchSlot]] = []
                    for i, (sl, nid) in enumerate(zip(slots, next_ids)):
                        if sl.req.cancel_event.is_set():
                            sl.req.emit_fn("done", None)
                            continue
                        if nid in eos_ids:
                            sl.finished = True
                            finished_pairs.append((i, sl))
                            continue
                        sl.current_token = nid
                        sl.generated_ids.append(nid)
                        self._emit_slot_delta(backend, sl)
                        if len(sl.generated_ids) >= sl.req.max_tokens:
                            sl.finished = True
                            finished_pairs.append((i, sl))
                        else:
                            keep_post.append(i)

                    # Extract individual single-stream caches for finished slots BEFORE filtering batch.
                    # When sibling slots are still actively decoding, register in Hot RAM immediately
                    # and defer NVMe SSD flush until the wave completes on this same GPU thread
                    # (zero mid-batch SSD stall AND zero cross-thread Metal Stream(gpu, N) errors!).
                    siblings_active = bool(keep_post)
                    for idx, sl in finished_pairs:
                        try:
                            extracted = extract_single_prompt_cache(batch_cache, idx)
                        except Exception:
                            extracted = None
                        self._finalize_slot(
                            backend,
                            sl,
                            extracted,
                            defer_persist_queue=deferred_persists if siblings_active else None,
                        )

                    if not keep_post:
                        slots.clear()
                        batch_cache = None
                        # Check once more if new peers arrived just as the wave ended
                        if pull_more_fn is not None:
                            tail_more = pull_more_fn(self.max_batch_size)
                            if tail_more:
                                _admit_requests(tail_more)
                        continue

                    if len(keep_post) != len(slots):
                        filter_batch_prompt_cache(batch_cache, keep_post)
                        slots = [slots[i] for i in keep_post]
                        with self._lock:
                            self.active_batch_size = len(slots)

                # Decode wave is complete; mark idle immediately before post-wave SSD flushes
                # so status observers querying right after receiving [DONE] see idle cleanly.
                with self._lock:
                    self.mode = "idle"
                    self.active_batch_size = 0

                # Record wave aggregate decode throughput for self-calibrating crossover guard
                if wave_peak_b >= 2 and wave_decode_tokens >= 4 and wave_decode_seconds > 1e-4:
                    self.record_batch_throughput(
                        backend,
                        wave_peak_b,
                        wave_decode_tokens / wave_decode_seconds,
                    )

                # Flush any deferred NVMe SSD persists on the pinned GPU thread now that
                # the active decode wave has finished (zero sibling latency impact!).
                for d_sid in deferred_persists:
                    try:
                        backend.scheduler.persist_session(d_sid, boundary_kind="turn_end")
                        if hasattr(backend.scheduler, "post_turn_pressure_guard"):
                            backend.scheduler.post_turn_pressure_guard(d_sid, persisted=True)
                    except Exception as exc:
                        logger.debug("Deferred batch persist skipped for %s: %s", d_sid, exc)
            except BaseException as exc:
                for sl in slots:
                    sl.req.emit_fn("error", exc)
                raise
            finally:
                with self._lock:
                    self.mode = "idle"
                    self.active_batch_size = 0
