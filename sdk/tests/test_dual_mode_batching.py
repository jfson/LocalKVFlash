"""Regression & simulation tests for Adaptive Dual-Mode Scheduling & Fast GPU Sampling.

Validates:
1. Universal MLX batch cache capability detection (KVCache, RotatingKVCache, ArraysCache,
   CacheList -> batchable; QuantizedKVCache -> safe serial fallback).
2. Heterogeneous-length merge / extract / filter / extend on real MLX BatchKVCache.
3. End-to-end Adaptive Dual-Mode Scheduling through EngineExecutor + RuntimeController
   on a real 2-layer MLX Transformer:
   - Concurrency = 1 -> zero-overhead single_speculative mode.
   - Concurrency >= 2 -> iteration-level Continuous Batching with 100% bit-exact greedy
     equivalence vs single-stream outputs, early-finish compaction, per-slot Radix KV
     extraction/persistence into TieredCacheScheduler, and Turn-2 prefix cache hit.
   - Per-slot cancellation isolation mid-batch.
   - Automatic fail-safe serial fallback when model uses non-batchable QuantizedKVCache.
4. Fast O(V) argpartition sampling (`logits_to_probs_mx` & `sample_next_token_mx`)
   exactness vs reference full-sort probability distributions.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
)

from localkvflash.backends.mlx_backend import MLXBackend
from localkvflash.config import LFConfig
from localkvflash.core.batch_scheduler import (
    can_batch_prompt_cache,
    extend_batch_prompt_cache,
    extract_single_prompt_cache,
    filter_batch_prompt_cache,
    merge_prompt_caches,
)
from localkvflash.core.sampling import logits_to_probs_mx, sample_next_token_mx
from localkvflash.core.scheduler import TieredCacheScheduler
from localkvflash.runtime import RuntimeController


# ---------------------------------------------------------------------------
# Minimal Real MLX Transformer (supports both KVCache and BatchKVCache!)
# ---------------------------------------------------------------------------


class _TinyAttn(nn.Module):
    def __init__(self, dim: int = 32, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.rope = nn.RoPE(self.head_dim)

    def __call__(self, x: mx.array, mask: Any, cache: Any) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=cache.offset)
        k = self.rope(k, offset=cache.offset)
        k, v = cache.update_and_fetch(k, v)
        if isinstance(k, (tuple, list)):
            k = mx.dequantize(*k, group_size=cache.group_size, bits=cache.bits)
            v = mx.dequantize(*v, group_size=cache.group_size, bits=cache.bits)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class _TinyBlock(nn.Module):
    def __init__(self, dim: int = 32, n_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.attn = _TinyAttn(dim, n_heads)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp_up = nn.Linear(dim, dim * 2, bias=False)
        self.mlp_down = nn.Linear(dim * 2, dim, bias=False)

    def __call__(self, x: mx.array, mask: Any, cache: Any) -> mx.array:
        x = x + self.attn(self.norm1(x), mask, cache)
        x = x + self.mlp_down(nn.silu(self.mlp_up(self.norm2(x))))
        return x


class _TinyMLXModel(nn.Module):
    def __init__(self, vocab_size: int = 64, dim: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, dim)
        self.layers = [_TinyBlock(dim, n_heads=2) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def make_cache(self) -> list[KVCache]:
        return [KVCache() for _ in self.layers]

    def __call__(self, ids: mx.array, cache: list[Any] | None = None) -> mx.array:
        h = self.embed(ids)
        if cache is None:
            cache = self.make_cache()
        mask = cache[0].make_mask(h.shape[1], return_array=False, window_size=None)
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(h, mask, c)
        return self.lm_head(self.norm(h))


class _TinyTokenizer:
    eos_token_id = 0
    eos_token_ids = {0}

    def encode(self, text: str) -> list[int]:
        return [1 + (ord(ch) % 60) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return " ".join(f"t{int(i)}" for i in ids)


def _make_tiny_mlx_backend(tmp_path: Path, *, use_quantized_cache: bool = False) -> MLXBackend:
    mx.random.seed(42)
    cfg = LFConfig()
    cfg.ssd.cache_dir = tmp_path / "ssd_cache"
    cfg.ssd.block_tokens = 4
    cfg.ssd.cache_dir.mkdir(parents=True, exist_ok=True)
    sched = TieredCacheScheduler(cfg, as_mlx=True)
    be = MLXBackend(config=cfg, scheduler=sched)
    model = _TinyMLXModel(vocab_size=64, dim=64, n_layers=2)
    mx.eval(model.parameters())
    be.model = model
    be.tokenizer = _TinyTokenizer()
    be._eos_token_ids = {0}
    be._fingerprint = "tiny-mlx-test-fp"
    be.model_name = "tiny-mlx-test"
    if use_quantized_cache:
        be.make_empty_cache = lambda: [QuantizedKVCache(group_size=32, bits=4) for _ in model.layers]  # type: ignore[method-assign]
    return be


# ---------------------------------------------------------------------------
# 1. Cache Capability Detection & Primitive Ops
# ---------------------------------------------------------------------------


def test_can_batch_prompt_cache_matrix():
    class _UnbatchableCache:
        offset = 0

    assert can_batch_prompt_cache([KVCache(), KVCache()]) is True
    assert can_batch_prompt_cache([RotatingKVCache(max_size=64), KVCache()]) is True
    assert can_batch_prompt_cache([ArraysCache(size=2), KVCache()]) is True
    assert can_batch_prompt_cache([CacheList(KVCache(), RotatingKVCache(max_size=32))]) is True
    # QuantizedKVCache is supported via transparent promote -> batch -> re-quantize
    assert can_batch_prompt_cache([QuantizedKVCache(), KVCache()]) is True
    assert can_batch_prompt_cache([_UnbatchableCache(), KVCache()]) is False
    assert can_batch_prompt_cache([]) is False


def test_merge_extract_filter_extend_heterogeneous_lengths():
    c0, c1, c2 = KVCache(), KVCache(), KVCache()
    c0.update_and_fetch(mx.ones((1, 2, 5, 8)), mx.ones((1, 2, 5, 8)) * 1.0)
    c1.update_and_fetch(mx.ones((1, 2, 11, 8)) * 2.0, mx.ones((1, 2, 11, 8)) * 2.0)
    c2.update_and_fetch(mx.ones((1, 2, 8, 8)) * 3.0, mx.ones((1, 2, 8, 8)) * 3.0)

    merged = merge_prompt_caches([[c0], [c1]])
    assert merged[0].size() == 11

    ext = merge_prompt_caches([[c2]])
    extend_batch_prompt_cache(merged, ext)
    assert merged[0].keys.shape[0] == 3

    ex1 = extract_single_prompt_cache(merged, 1)
    assert ex1[0].offset == 11
    assert float(mx.mean(ex1[0].keys).item()) == pytest.approx(2.0)

    filter_batch_prompt_cache(merged, [0, 2])
    assert merged[0].keys.shape[0] == 2
    ex_last = extract_single_prompt_cache(merged, 1)
    assert ex_last[0].offset == 8
    assert float(mx.mean(ex_last[0].keys).item()) == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# 2. End-to-End Adaptive Dual-Mode Scheduling (Single <-> Continuous Batching)
# ---------------------------------------------------------------------------


def test_adaptive_dual_mode_bit_exact_and_radix_kv_persistence(tmp_path: Path):
    """Verify:
    - Concurrency=1 runs in single_speculative mode.
    - Concurrency=3 automatically engages Continuous Batching with 100% bit-exact
      greedy output vs single-stream baseline (across heterogeneous lengths!).
    - Finished slots extract & persist individual KV caches to TieredCacheScheduler so
      a Turn-2 follow-up gets a warm prefix cache hit.
    """
    be = _make_tiny_mlx_backend(tmp_path)
    rt = RuntimeController(
        config=be.config,
        backend=be,
        model_name="tiny-mlx-test",
    )

    prompts = [
        ("sess-a", [3, 7, 11, 15, 19, 23], 6),
        ("sess-b", [4, 8, 12, 16, 20, 24, 28, 32, 36, 40], 10),
        ("sess-c", [5, 9, 13, 17, 21, 25, 29, 33], 8),
    ]

    async def _collect_stream(session_id: str, toks: list[int], max_toks: int) -> tuple[str, Any]:
        chunks: list[str] = []
        last_metrics = None
        async for delta, metrics in rt.stream_generation_async(
            be,
            session_id=session_id,
            prompt_tokens=toks,
            max_tokens=max_toks,
            temperature=0.0,
            persist_after_turn=True,
        ):
            if delta:
                chunks.append(delta)
            if metrics is not None:
                last_metrics = metrics
        return "".join(chunks), last_metrics

    async def _run() -> None:
        # Phase 1: Single-stream baselines (concurrency=1 -> single_speculative mode)
        expected: dict[str, str] = {}
        for sid, toks, mt in prompts:
            text, met = await _collect_stream(f"ref-{sid}", toks, mt)
            assert met is not None
            assert met.accelerator_mode != "continuous_batching"
            expected[sid] = text

        st_single = rt.executor.status()["batching"]
        assert st_single["total_single_requests"] == 3
        assert st_single["total_batched_requests"] == 0

        # Phase 2: Hold the GPU worker briefly with a barrier _CallJob so all 3 streaming
        # requests enqueue together (simulating simultaneous multi-agent concurrency >= 2),
        # then release the barrier and verify Continuous Batching engages automatically.
        gate = threading.Event()
        barrier_task = asyncio.create_task(rt.executor.run_call_async(lambda: gate.wait(timeout=5.0)))
        await asyncio.sleep(0.02)

        tasks = [
            asyncio.create_task(_collect_stream(sid, toks, mt))
            for sid, toks, mt in prompts
        ]
        # Give event loop a tick so all 3 _StreamJobs enter executor._jobs behind the barrier
        await asyncio.sleep(0.05)
        gate.set()
        await barrier_task
        results = await asyncio.gather(*tasks)

        for (sid, _, _), (text, met) in zip(prompts, results, strict=True):
            assert met is not None
            assert met.accelerator_mode == "continuous_batching"
            assert text == expected[sid], f"Slot {sid} diverged from single-stream greedy output!"

        st_batch = rt.executor.status()["batching"]
        assert st_batch["peak_batch_size"] == 3
        assert st_batch["total_batched_requests"] == 3
        assert st_batch["batched_decode_steps"] >= 5

        # Phase 3: Turn 2 follow-up on sess-a must hit the KV cache extracted from the batch!
        # (a) Exact multi-turn continuation hits Hot RAM directly
        hot_entry = be.scheduler.get_hot_session("sess-a")
        assert hot_entry is not None
        assert len(hot_entry.token_ids) >= len(prompts[0][1])
        follow_tokens = list(hot_entry.token_ids) + [41, 42]
        _, met_t2 = await _collect_stream("sess-a", follow_tokens, 4)
        assert met_t2 is not None
        assert met_t2.restore_source == "ram"
        assert met_t2.matched_tokens == len(hot_entry.token_ids)

        # (b) After evicting Hot RAM, a peer sharing sess-b's prefix hits the SSD Radix slab!
        be.scheduler.evict_all_hot(persist=True)
        _, met_ssd = await _collect_stream("sess-b-fork", prompts[1][1] + [43, 44], 4)
        assert met_ssd is not None
        assert met_ssd.restore_source == "ssd"
        assert met_ssd.matched_tokens >= 8

        # And single-stream mode automatically resumed for Turn 2 & SSD fork!
        st_after = rt.executor.status()["batching"]
        assert st_after["total_single_requests"] == 5

    try:
        asyncio.run(_run())
    finally:
        rt.close(run_lifecycle_cleanup=False)


def test_continuous_batch_cancellation_isolation(tmp_path: Path):
    """Cancelling one slot mid-batch must NOT corrupt or abort sibling slots."""
    be = _make_tiny_mlx_backend(tmp_path)
    rt = RuntimeController(
        config=be.config,
        backend=be,
        model_name="tiny-mlx-test",
    )

    async def _run() -> None:
        # Reference single-stream for slot 0 and slot 2
        async def _collect(sid: str, toks: list[int], mt: int, stop_after: int | None = None) -> str:
            out: list[str] = []
            async for delta, _ in rt.stream_generation_async(
                be,
                session_id=sid,
                prompt_tokens=toks,
                max_tokens=mt,
                temperature=0.0,
                persist_after_turn=False,
            ):
                if delta:
                    out.append(delta)
                    if stop_after is not None and len(out) >= stop_after:
                        break
            return "".join(out)

        ref0 = await _collect("ref0", [3, 5, 7, 9], 8)
        ref2 = await _collect("ref2", [11, 13, 15, 17, 19], 8)

        gate = threading.Event()
        barrier_task = asyncio.create_task(rt.executor.run_call_async(lambda: gate.wait(timeout=5.0)))
        await asyncio.sleep(0.02)

        t0 = asyncio.create_task(_collect("slot0", [3, 5, 7, 9], 8))
        t1 = asyncio.create_task(_collect("slot1-cancel", [21, 23, 25], 20, stop_after=2))
        t2 = asyncio.create_task(_collect("slot2", [11, 13, 15, 17, 19], 8))
        await asyncio.sleep(0.05)
        gate.set()
        await barrier_task

        r0, r1, r2 = await asyncio.gather(t0, t1, t2)
        assert r0 == ref0
        assert r2 == ref2
        assert len(r1) > 0
        assert rt.executor.status()["batching"]["peak_batch_size"] >= 2

    try:
        asyncio.run(_run())
    finally:
        rt.close(run_lifecycle_cleanup=False)


def test_quantized_kv_cache_promotes_batches_and_requantizes(tmp_path: Path):
    """Models with default QuantizedKVCache transparently promote -> batch -> re-quantize to Q8."""
    be = _make_tiny_mlx_backend(tmp_path, use_quantized_cache=True)
    rt = RuntimeController(
        config=be.config,
        backend=be,
        model_name="tiny-mlx-quant",
    )

    async def _collect(sid: str, toks: list[int], persist: bool = True) -> tuple[str, Any]:
        out: list[str] = []
        met = None
        async for delta, m in rt.stream_generation_async(
            be,
            session_id=sid,
            prompt_tokens=toks,
            max_tokens=5,
            temperature=0.0,
            persist_after_turn=persist,
        ):
            if delta:
                out.append(delta)
            if m is not None:
                met = m
        return "".join(out), met

    async def _run() -> None:
        gate = threading.Event()
        barrier_task = asyncio.create_task(rt.executor.run_call_async(lambda: gate.wait(timeout=5.0)))
        await asyncio.sleep(0.02)
        t0 = asyncio.create_task(_collect("q0", [2, 4, 6, 8]))
        t1 = asyncio.create_task(_collect("q1", [3, 5, 7, 9, 11]))
        await asyncio.sleep(0.05)
        gate.set()
        await barrier_task
        (r0, m0), (r1, m1) = await asyncio.gather(t0, t1)
        assert r0 and r1
        assert m0.accelerator_mode == "continuous_batching"
        assert m1.accelerator_mode == "continuous_batching"
        st = rt.executor.status()["batching"]
        assert st["peak_batch_size"] == 2
        assert st["total_batched_requests"] == 2

        # Hot cache persisted from batch must be re-quantized back to QuantizedKVCache!
        hot0 = be.scheduler.get_hot_session("q0")
        assert hot0 is not None
        assert all(isinstance(lc, QuantizedKVCache) for lc in hot0.prompt_cache)

        # Turn 2 single-stream continues seamlessly on the re-quantized Q8 cache!
        _, m_t2 = await _collect("q0", list(hot0.token_ids) + [20, 21], persist=False)
        assert m_t2.restore_source == "ram"
        assert m_t2.matched_tokens == len(hot0.token_ids)

    try:
        asyncio.run(_run())
    finally:
        rt.close(run_lifecycle_cleanup=False)


def test_unbatchable_custom_cache_falls_back_safely_to_serial(tmp_path: Path):
    """Any custom cache without merge support must fall back safely to serial without errors."""

    class _NoMergeKVCache(KVCache):
        merge = None  # type: ignore[assignment]

    be = _make_tiny_mlx_backend(tmp_path)
    be.make_empty_cache = lambda: [_NoMergeKVCache() for _ in be.model.layers]  # type: ignore[method-assign]
    rt = RuntimeController(config=be.config, backend=be, model_name="tiny-mlx-nomerge")

    async def _collect(sid: str, toks: list[int]) -> str:
        out: list[str] = []
        async for delta, _ in rt.stream_generation_async(
            be,
            session_id=sid,
            prompt_tokens=toks,
            max_tokens=4,
            temperature=0.0,
            persist_after_turn=False,
        ):
            if delta:
                out.append(delta)
        return "".join(out)

    async def _run() -> None:
        gate = threading.Event()
        barrier_task = asyncio.create_task(rt.executor.run_call_async(lambda: gate.wait(timeout=5.0)))
        await asyncio.sleep(0.02)
        t0 = asyncio.create_task(_collect("nm0", [2, 4, 6, 8]))
        t1 = asyncio.create_task(_collect("nm1", [3, 5, 7, 9]))
        await asyncio.sleep(0.05)
        gate.set()
        await barrier_task
        r0, r1 = await asyncio.gather(t0, t1)
        assert r0 and r1
        st = rt.executor.status()["batching"]
        assert st["fallback_to_serial"] >= 1
        assert st["total_batched_requests"] == 0

    try:
        asyncio.run(_run())
    finally:
        rt.close(run_lifecycle_cleanup=False)


def test_non_streaming_concurrent_requests_auto_batch(tmp_path: Path):
    """Concurrent stream=False requests via run_generation_async must also Continuous-Batch."""
    be = _make_tiny_mlx_backend(tmp_path)
    rt = RuntimeController(config=be.config, backend=be, model_name="tiny-mlx-nonstream")

    async def _run() -> None:
        r0_ref = await rt.run_generation_async(
            be, session_id="ns-ref0", prompt_tokens=[3, 7, 11, 15, 19], max_tokens=6, temperature=0.0, persist_after_turn=False
        )
        r1_ref = await rt.run_generation_async(
            be, session_id="ns-ref1", prompt_tokens=[4, 8, 12, 16, 20, 24, 28], max_tokens=8, temperature=0.0, persist_after_turn=False
        )

        gate = threading.Event()
        barrier = asyncio.create_task(rt.executor.run_call_async(lambda: gate.wait(timeout=5.0)))
        await asyncio.sleep(0.02)

        t0 = asyncio.create_task(
            rt.run_generation_async(
                be, session_id="ns-b0", prompt_tokens=[3, 7, 11, 15, 19], max_tokens=6, temperature=0.0, persist_after_turn=False
            )
        )
        t1 = asyncio.create_task(
            rt.run_generation_async(
                be, session_id="ns-b1", prompt_tokens=[4, 8, 12, 16, 20, 24, 28], max_tokens=8, temperature=0.0, persist_after_turn=False
            )
        )
        await asyncio.sleep(0.05)
        gate.set()
        await barrier
        res0, res1 = await asyncio.gather(t0, t1)

        assert res0.text == r0_ref.text
        assert res1.text == r1_ref.text
        assert res0.metrics.accelerator_mode == "continuous_batching"
        assert res1.metrics.accelerator_mode == "continuous_batching"
        assert rt.executor.status()["batching"]["peak_batch_size"] >= 2

    try:
        asyncio.run(_run())
    finally:
        rt.close(run_lifecycle_cleanup=False)


def test_hybrid_arrays_cache_with_none_slot_and_rotating_kv_merge():
    """Verify Qwen4/Gemma4 hybrid caches (ArraysCache with None slots + RotatingKVCache + KVCache)."""
    # ArraysCache with 4 slots where slot 2 is None (common in hybrid DeltaNet/PLE models)
    a0, a1 = ArraysCache(size=4), ArraysCache(size=4)
    a0[0] = mx.ones((1, 3, 8)) * 1.0
    a0[1] = mx.ones((1, 2, 4, 4)) * 2.0
    a0[3] = mx.array([[5, 6]], dtype=mx.int32)
    a1[0] = mx.ones((1, 3, 8)) * 3.0
    a1[1] = mx.ones((1, 2, 4, 4)) * 4.0
    a1[3] = mx.array([[7, 8]], dtype=mx.int32)

    r0, r1 = RotatingKVCache(max_size=16), RotatingKVCache(max_size=16)
    r0.update_and_fetch(mx.ones((1, 2, 5, 8)) * 1.0, mx.ones((1, 2, 5, 8)) * 1.0)
    r1.update_and_fetch(mx.ones((1, 2, 9, 8)) * 2.0, mx.ones((1, 2, 9, 8)) * 2.0)

    k0, k1 = KVCache(), KVCache()
    k0.update_and_fetch(mx.ones((1, 2, 5, 8)) * 5.0, mx.ones((1, 2, 5, 8)) * 5.0)
    k1.update_and_fetch(mx.ones((1, 2, 9, 8)) * 6.0, mx.ones((1, 2, 9, 8)) * 6.0)

    assert can_batch_prompt_cache([a0, r0, k0]) is True
    merged = merge_prompt_caches([[a0, r0, k0], [a1, r1, k1]])
    assert merged[0][2] is None  # Sparse None slot preserved cleanly (no StopIteration!)
    assert merged[0][0].shape[0] == 2
    assert merged[1].size() == 9
    assert merged[2].size() == 9

    ex1 = extract_single_prompt_cache(merged, 1)
    assert ex1[0][2] is None
    assert float(mx.mean(ex1[0][0]).item()) == pytest.approx(3.0)
    assert ex1[1].offset == 9
    assert float(mx.mean(ex1[1].keys).item()) == pytest.approx(2.0)
    assert ex1[2].offset == 9
    assert float(mx.mean(ex1[2].keys).item()) == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# 3. Fast O(V) Argpartition Sampling Exactness
# ---------------------------------------------------------------------------


def test_fast_argpartition_sampling_exactness():
    """Verify fast argpartition/put_along_axis paths match exact sorted reference."""
    mx.random.seed(123)
    logits = mx.random.normal((4, 2048))
    mx.eval(logits)

    def _ref_probs(lg: mx.array, temp: float, top_k: int, top_p: float, min_p: float) -> mx.array:
        scaled = lg.astype(mx.float32) / temp
        p = mx.softmax(scaled, axis=-1)
        s_idx = mx.argsort(-p, axis=-1)
        s_p = mx.take_along_axis(p, s_idx, axis=-1)
        ranks = mx.arange(p.shape[-1], dtype=mx.int32)
        keep = mx.ones(s_p.shape, dtype=mx.bool_)
        if 0 < top_k < p.shape[-1]:
            keep = keep & (ranks < top_k)
        if 0.0 < top_p < 1.0:
            cum = mx.cumsum(s_p, axis=-1)
            keep = keep & (((cum - s_p) < top_p) | (ranks == 0))
        if 0.0 < min_p < 1.0:
            keep = keep & ((s_p >= s_p[..., :1] * min_p) | (ranks == 0))
        fs = mx.where(keep, s_p, 0.0)
        inv = mx.argsort(s_idx, axis=-1)
        filt = mx.take_along_axis(fs, inv, axis=-1)
        return filt / mx.sum(filt, axis=-1, keepdims=True)

    for top_k, top_p, min_p in (
        (20, 1.0, 0.0),
        (20, 0.95, 0.0),
        (64, 0.95, 0.05),
        (0, 0.9, 0.0),
        (0, 0.9, 0.05),
        (0, 1.0, 0.1),
    ):
        ref = _ref_probs(logits, 0.8, top_k, top_p, min_p)
        got = logits_to_probs_mx(logits, temperature=0.8, top_k=top_k, top_p=top_p, min_p=min_p)
        mx.eval(ref, got)
        max_err = float(mx.max(mx.abs(ref - got)).item())
        assert max_err < 1e-6, f"Mismatch for ({top_k}, {top_p}, {min_p}): {max_err}"

        # Also verify sample_next_token_mx ONLY draws from non-zero support!
        row_ref = ref[0].tolist()
        for _ in range(15):
            tok = int(
                sample_next_token_mx(
                    logits[0:1],
                    temperature=0.8,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                ).item()
            )
            assert row_ref[tok] > 0.0, f"Sampled zero-prob token {tok} for ({top_k}, {top_p}, {min_p})"
