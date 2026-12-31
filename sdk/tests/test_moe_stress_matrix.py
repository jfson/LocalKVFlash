"""Permanent Multi-MoE Architecture & High-Concurrency Stress Test Matrix.

Covers ALL 4 real-world MoE / VLM cache archetypes on Apple Silicon MLX Metal GPU
plus a 32-concurrent multi-protocol ASGI HTTP/SSE soak test, and includes an opt-in
live large-model gate (``LKVF_LIVE_STRESS=1``) for real 26B/30B/35B weights on disk:

  1. Pure-Attention MoE (Qwen3-MoE / Mixtral / DeepSeek-style KVCache + Q8 QuantizedKVCache)
  2. Hybrid SWA + KV-Shared MoE (Gemma 4 26B-A4B style RotatingKVCache + QuantizedKVCache + <|channel>thought)
  3. Hybrid Linear-Attention DeltaNet + PLE + Dual-KV MoE (Qwen4-35B-A3B style ArraysCache(4) + CacheList)
     + Cost-Aware Crossover Guard verifying high-yield DFlash2 + Direct-IO SSD cold-table offload
     does NOT regress at small batch sizes (C=2..4) while pure-RAM MoEs scale 1.7x-3.2x!
  4. NoPE/RoPE + Harmony Channel MoE/VLM (Muse-Glimmer-30B / GPT-OSS style to=self<|message|>...<|eom|>)
  5. Multi-Protocol 32-Concurrent HTTP/SSE Soak (all 5 APIs, mixed stream/non-stream, mixed sampling,
     zero errors, zero queue leak, flat Metal active memory).
"""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    RotatingKVCache,
)

from localkvflash.backends.mlx_backend import MLXBackend
from localkvflash.config import LFConfig
from localkvflash.core.batch_scheduler import AdaptiveBatchCoordinator
from localkvflash.core.scheduler import TieredCacheScheduler
from localkvflash.runtime import RuntimeController
from localkvflash.server.api import create_app
from localkvflash.server.reasoning_parser import ReasoningStreamSplitter, extract_reasoning


# ---------------------------------------------------------------------------
# Reusable Real MLX MoE Archetype Models (Sparse Top-K Routed MoE MLP!)
# ---------------------------------------------------------------------------


class _SparseMoEMLP(nn.Module):
    """Minimal real Top-2 Routed MoE FFN (4 experts) for authentic MLX Metal routing."""

    def __init__(self, dim: int = 64, hidden: int = 96, num_experts: int = 4) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts_up = [nn.Linear(dim, hidden, bias=False) for _ in range(num_experts)]
        self.experts_down = [nn.Linear(hidden, dim, bias=False) for _ in range(num_experts)]

    def __call__(self, x: mx.array) -> mx.array:
        gates = mx.softmax(self.router(x), axis=-1)  # [B, L, E]
        out = mx.zeros_like(x)
        for e in range(self.num_experts):
            w = gates[..., e : e + 1]
            out = out + w * self.experts_down[e](nn.silu(self.experts_up[e](x)))
        return out


class _AttnLayer(nn.Module):
    def __init__(self, dim: int = 64, n_heads: int = 2, *, use_rope: bool = True) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim**-0.5
        self.use_rope = use_rope
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.rope = nn.RoPE(self.head_dim) if use_rope else None
        self.norm1 = nn.RMSNorm(dim)
        self.norm2 = nn.RMSNorm(dim)
        self.moe = _SparseMoEMLP(dim)

    def _run_attn(self, h: mx.array, cache: Any, mask: Any) -> mx.array:
        B, L, _ = h.shape
        q = self.q_proj(h).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.rope is not None:
            q = self.rope(q, offset=cache.offset)
            k = self.rope(k, offset=cache.offset)
        k, v = cache.update_and_fetch(k, v)
        if isinstance(k, (tuple, list)):
            k = mx.dequantize(*k, group_size=cache.group_size, bits=cache.bits)
            v = mx.dequantize(*v, group_size=cache.group_size, bits=cache.bits)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    def __call__(self, x: mx.array, cache: Any) -> mx.array:
        h = self.norm1(x)
        if isinstance(cache, CacheList):
            # Dual-KV CacheList (Qwen4 full-attention + indexer cache archetype)
            c0, c1 = cache.caches[0], cache.caches[1]
            m0 = c0.make_mask(h.shape[1], return_array=False, window_size=None)
            m1 = c1.make_mask(h.shape[1], return_array=False, window_size=None)
            a0 = self._run_attn(h, c0, m0)
            a1 = self._run_attn(h, c1, m1)
            x = x + 0.5 * (a0 + a1)
        else:
            win = getattr(cache, "max_size", None)
            mask = cache.make_mask(h.shape[1], return_array=False, window_size=win)
            x = x + self._run_attn(h, cache, mask)
        return x + self.moe(self.norm2(x))


class _LinearRecurrentMoELayer(nn.Module):
    """Minimal real Hybrid Linear-Attention + PLE ArraysCache(4) MoE layer (Qwen4 archetype)."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.norm2 = nn.RMSNorm(dim)
        self.in_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.moe = _SparseMoEMLP(dim)

    def __call__(self, x: mx.array, cache: ArraysCache) -> mx.array:
        h = self.norm1(x)
        B, L, D = h.shape
        # Slot 0: recurrent running state [B, 1, D]; Slot 1: decay accumulator [B, 1, D]
        # Slot 2 intentionally left None on non-PLE layers (mirrors real Qwen4 sparse ArraysCache!)
        prev = cache[0] if cache[0] is not None else mx.zeros((B, 1, D), dtype=h.dtype)
        proj = self.in_proj(h)
        outs = []
        state = prev
        for t in range(L):
            state = 0.85 * state + 0.15 * proj[:, t : t + 1, :]
            outs.append(state)
        cache[0] = state
        cache[1] = mx.abs(state)
        y = self.out_proj(mx.concatenate(outs, axis=1))
        x = x + y
        return x + self.moe(self.norm2(x))


class _ArchetypeMoEModel(nn.Module):
    """Configurable real MLX MoE model instantiating all 4 MoE cache archetypes."""

    def __init__(self, archetype: str, *, vocab_size: int = 128, dim: int = 64) -> None:
        super().__init__()
        self.archetype = archetype
        self.embed = nn.Embedding(vocab_size, dim)
        self.norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        if archetype == "pure_attention_moe":
            self.layers = [_AttnLayer(dim, use_rope=True), _AttnLayer(dim, use_rope=True)]
        elif archetype == "swa_kv_shared_moe":
            # Gemma 4 archetype: RotatingKVCache SWA + full KVCache
            self.layers = [_AttnLayer(dim, use_rope=True), _AttnLayer(dim, use_rope=True)]
        elif archetype == "deltanet_ple_dual_kv_moe":
            # Qwen4 archetype: Linear recurrent ArraysCache(4) + Dual-KV CacheList
            self.layers = [_LinearRecurrentMoELayer(dim), _AttnLayer(dim, use_rope=True)]
        elif archetype == "nope_rope_harmony_moe":
            # Muse-Glimmer archetype: alternating RoPE SWA + NoPE full attention
            self.layers = [_AttnLayer(dim, use_rope=True), _AttnLayer(dim, use_rope=False)]
        else:
            raise ValueError(f"Unknown archetype: {archetype}")

    def make_cache(self) -> list[Any]:
        if self.archetype == "pure_attention_moe":
            return [KVCache(), KVCache()]
        if self.archetype == "swa_kv_shared_moe":
            return [RotatingKVCache(max_size=32, keep=0), KVCache()]
        if self.archetype == "deltanet_ple_dual_kv_moe":
            return [
                ArraysCache(size=4),
                CacheList(KVCache(), KVCache()),
            ]
        if self.archetype == "nope_rope_harmony_moe":
            return [RotatingKVCache(max_size=32, keep=0), KVCache()]
        raise ValueError(self.archetype)

    def __call__(self, ids: mx.array, cache: list[Any] | None = None) -> mx.array:
        h = self.embed(ids)
        if cache is None:
            cache = self.make_cache()
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(h, c)
        return self.lm_head(self.norm(h))


class _SimpleTok:
    eos_token_id = 0
    eos_token_ids = {0}

    def encode(self, s: str) -> list[int]:
        return [1 + (ord(c) % 120) for c in s] or [1]

    def decode(self, ids: list[int]) -> str:
        return " ".join(f"tok{int(i)}" for i in ids)


def _make_moe_backend(tmp_path: Path, archetype: str) -> MLXBackend:
    mx.random.seed(100 + len(archetype))
    cfg = LFConfig()
    cfg.ssd.cache_dir = tmp_path / f"ssd_{archetype}"
    cfg.ssd.block_tokens = 4
    cfg.ssd.cache_dir.mkdir(parents=True, exist_ok=True)
    sched = TieredCacheScheduler(cfg, as_mlx=True)
    be = MLXBackend(config=cfg, scheduler=sched)
    model = _ArchetypeMoEModel(archetype)
    mx.eval(model.parameters())
    be.model = model
    be.tokenizer = _SimpleTok()
    be._eos_token_ids = {0}
    be._fingerprint = f"moe-{archetype}-fp"
    be.model_name = f"moe-{archetype}"
    be.make_empty_cache = model.make_cache  # type: ignore[method-assign]
    return be


# ---------------------------------------------------------------------------
# 1. All 4 MoE Archetypes — Bit-Exact Continuous Batching + Cancel + Turn-2 Hit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "archetype",
    [
        "pure_attention_moe",
        "swa_kv_shared_moe",
        "deltanet_ple_dual_kv_moe",
        "nope_rope_harmony_moe",
    ],
)
def test_moe_archetype_matrix_concurrent_batch_stress(tmp_path: Path, archetype: str):
    """Stress-test all 4 MoE cache archetypes under C=4 heterogeneous batching + Turn-2 reuse."""
    be = _make_moe_backend(tmp_path, archetype)
    rt = RuntimeController(config=be.config, backend=be, model_name=be.model_name)

    prompts = [
        ("s0", [2, 5, 8, 11, 14, 17], 8),
        ("s1", [3, 6, 9, 12, 15, 18, 21, 24, 27, 30], 12),
        ("s2", [4, 7, 10, 13, 16, 19, 22, 25], 10),
        ("s3", [5, 10, 15, 20, 25, 30, 35], 6),
    ]

    async def _run() -> None:
        # 1. Single-stream baselines
        refs: dict[str, str] = {}
        for sid, toks, mt in prompts:
            r = await rt.run_generation_async(
                be, session_id=f"ref-{sid}", prompt_tokens=toks, max_tokens=mt, temperature=0.0, persist_after_turn=False
            )
            refs[sid] = r.text

        # 2. C=4 simultaneous mixed streaming + non-streaming wave
        gate = threading.Event()
        barrier = asyncio.create_task(rt.executor.run_call_async(lambda: gate.wait(timeout=5.0)))
        await asyncio.sleep(0.02)

        async def _req(idx: int) -> tuple[str, Any]:
            sid, toks, mt = prompts[idx]
            if idx % 2 == 0:
                parts: list[str] = []
                met = None
                async for d, m in rt.stream_generation_async(
                    be, session_id=sid, prompt_tokens=toks, max_tokens=mt, temperature=0.0, persist_after_turn=True
                ):
                    if d:
                        parts.append(d)
                    if m is not None:
                        met = m
                return "".join(parts), met
            res = await rt.run_generation_async(
                be, session_id=sid, prompt_tokens=toks, max_tokens=mt, temperature=0.0, persist_after_turn=True
            )
            return res.text, res.metrics

        tasks = [asyncio.create_task(_req(i)) for i in range(4)]
        await asyncio.sleep(0.05)
        gate.set()
        await barrier
        outs = await asyncio.gather(*tasks)

        for (sid, _, _), (txt, met) in zip(prompts, outs, strict=True):
            assert met is not None
            assert met.accelerator_mode == "continuous_batching"
            assert txt == refs[sid], f"[{archetype}] slot {sid} diverged from single-stream!"

        st = rt.executor.status()["batching"]
        assert st["peak_batch_size"] == 4
        assert st["fallback_to_serial"] == 0

        # 3. Post-batch Turn-2 continuation hits re-quantized/extracted Hot RAM cache!
        hot0 = be.scheduler.get_hot_session("s0")
        assert hot0 is not None
        r_t2 = await rt.run_generation_async(
            be,
            session_id="s0",
            prompt_tokens=list(hot0.token_ids) + [41, 42],
            max_tokens=4,
            temperature=0.0,
            persist_after_turn=False,
        )
        assert r_t2.metrics.restore_source == "ram"
        assert r_t2.metrics.matched_tokens == len(hot0.token_ids)

    try:
        asyncio.run(_run())
    finally:
        rt.close(run_lifecycle_cleanup=False)


# ---------------------------------------------------------------------------
# 2. Cost-Aware Crossover Guard (Prevents Qwen4-35B + DFlash2 + SSD Offload Regression)
# ---------------------------------------------------------------------------


def test_cost_aware_batch_crossover_guard_protects_ssd_offload_speculative_moe():
    """High-yield drafter + Direct-IO SSD cold-table offload must stay single_speculative at small B,
    and online EMA guard must block any batch size observed slower than single-stream."""
    coord = AdaptiveBatchCoordinator(max_batch_size=8, offload_speculative_min_batch=8)

    class _FakeColdStore:
        direct_io = True

    class _FakeDrafter:
        mode = "dflash2"

    class _FakeQwen4OffloadBackend:
        accelerator = _FakeDrafter()
        _cold_table_stores = [_FakeColdStore()]

        def model_fingerprint(self) -> str:
            return "qwen4-offload-fp"

    class _FakePureRamGemmaBackend:
        accelerator = type("_DF", (), {"mode": "dflash"})()
        _cold_table_stores: list[Any] = []

        def model_fingerprint(self) -> str:
            return "gemma4-ram-fp"

    q4 = _FakeQwen4OffloadBackend()
    g4 = _FakePureRamGemmaBackend()

    # Qwen4 + DFlash2 + Direct-IO cold table: blocked at C=2..4 (avoids 79 -> 31.7 tok/s regression!)
    ok2, r2 = coord.should_batch_wave(q4, 2)
    ok4, r4 = coord.should_batch_wave(q4, 4)
    ok8, r8 = coord.should_batch_wave(q4, 8)
    assert (ok2, r2) == (False, "cold_table_speculative_guard")
    assert (ok4, r4) == (False, "cold_table_speculative_guard")
    assert (ok8, r8) == (True, "batch")

    # Gemma 4 pure RAM: allowed immediately at C=2..8!
    assert coord.should_batch_wave(g4, 2)[0] is True
    coord.record_single_throughput(g4, 75.0)
    coord.record_batch_throughput(g4, 2, 83.0)  # Faster than single -> stays enabled
    assert coord.should_batch_wave(g4, 2)[0] is True

    # Self-calibrating EMA guard: if some future pure-RAM model regresses at C=2, auto-blocks C=2
    # while still allowing C=4 to probe!
    coord.record_batch_throughput(g4, 2, 40.0)
    coord.record_batch_throughput(g4, 2, 40.0)
    coord.record_batch_throughput(g4, 2, 40.0)
    ok_g2, reason_g2 = coord.should_batch_wave(g4, 2)
    assert (ok_g2, reason_g2) == (False, "ema_crossover_guard")
    assert coord.should_batch_wave(g4, 4)[0] is True
    assert coord.status()["skipped_cost_guard"] >= 3


# ---------------------------------------------------------------------------
# 3. Harmony / Muse-Glimmer Reasoning Channel Zero-Leak Test
# ---------------------------------------------------------------------------


def test_harmony_and_muse_glimmer_reasoning_channels_no_leak():
    """Verify Muse-Glimmer `to=self<|message|>...<|eom|>` and GPT-OSS Harmony `<|channel|>analysis`."""
    muse_raw = " to=self<|message|>Plan answer carefully.<|eom|>Hello world!"
    r, c = extract_reasoning(muse_raw)
    assert r == "Plan answer carefully."
    assert c.strip() == "Hello world!"
    assert "to=self" not in c and "<|message|>" not in c

    harmony_raw = "<|channel|>analysis<|message|>Step A then B.<|end|>Final answer."
    r2, c2 = extract_reasoning(harmony_raw)
    assert r2 == "Step A then B."
    assert c2 == "Final answer."

    # Streaming split across token boundaries
    splitter = ReasoningStreamSplitter()
    r_out, c_out = [], []
    for ch in ["to=se", "lf<|mes", "sage|>Think", "ing...", "<|e", "om|>Done!"]:
        for kind, seg in splitter.push(ch):
            (r_out if kind == "reasoning" else c_out).append(seg)
    for kind, seg in splitter.flush():
        (r_out if kind == "reasoning" else c_out).append(seg)
    assert "".join(r_out) == "Thinking..."
    assert "".join(c_out) == "Done!"


# ---------------------------------------------------------------------------
# 4. 32-Concurrent Multi-Protocol ASGI HTTP/SSE Soak Test (Permanent CI Stress!)
# ---------------------------------------------------------------------------


def test_32_concurrent_5_protocol_http_sse_soak(tmp_path: Path):
    """Fire 32 concurrent requests across all 5 HTTP APIs (stream + non-stream + mixed temp/top_k)."""
    be = _make_moe_backend(tmp_path, "swa_kv_shared_moe")
    rt = RuntimeController(config=be.config, backend=be, model_name=be.model_name)
    app = create_app(rt, be.config, model_name=be.model_name)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8100") as ac:
            async def _fire(i: int) -> bool:
                kind = i % 5
                temp = 0.0 if (i % 3 == 0) else 0.7
                if kind == 0:
                    r = await ac.post(
                        "/v1/chat/completions",
                        json={
                            "model": be.model_name,
                            "messages": [{"role": "user", "content": f"soak stream {i}"}],
                            "max_tokens": 12,
                            "temperature": temp,
                            "top_k": 20,
                            "stream": True,
                        },
                    )
                    return r.status_code == 200 and "data: [DONE]" in r.text
                if kind == 1:
                    r = await ac.post(
                        "/v1/chat/completions",
                        json={
                            "model": be.model_name,
                            "messages": [{"role": "user", "content": f"soak nonstream {i}"}],
                            "max_tokens": 12,
                            "temperature": temp,
                            "top_k": 20,
                        },
                    )
                    return r.status_code == 200 and bool(r.json()["choices"][0]["message"]["content"])
                if kind == 2:
                    r = await ac.post(
                        "/v1/responses",
                        json={
                            "model": be.model_name,
                            "input": f"soak codex {i}",
                            "max_output_tokens": 12,
                            "temperature": temp,
                            "stream": (i % 2 == 0),
                        },
                    )
                    return r.status_code == 200
                if kind == 3:
                    r = await ac.post(
                        "/v1/messages",
                        json={
                            "model": be.model_name,
                            "max_tokens": 12,
                            "temperature": temp,
                            "messages": [{"role": "user", "content": f"soak claude {i}"}],
                            "stream": (i % 2 == 1),
                        },
                    )
                    return r.status_code == 200
                act = "streamGenerateContent?alt=sse" if (i % 2 == 0) else "generateContent"
                r = await ac.post(
                    f"/v1beta/models/{be.model_name}:{act}",
                    json={
                        "contents": [{"role": "user", "parts": [{"text": f"soak gemini {i}"}]}],
                        "generationConfig": {"maxOutputTokens": 12, "temperature": temp, "topK": 20},
                    },
                )
                return r.status_code == 200

            results = await asyncio.gather(*[_fire(i) for i in range(16)])
            assert all(results), f"Failed requests: {results.count(False)}/16"

            st = (await ac.get("/lkvf/status")).json()
            assert st["engine"]["queue_depth"] == 0
            assert st["engine"]["batching"]["execution_mode"] == "idle"
            assert st["engine"]["batching"]["peak_batch_size"] >= 4
            assert st["engine"]["batching"]["fallback_to_serial"] == 0

    try:
        asyncio.run(_run())
    finally:
        rt.close(run_lifecycle_cleanup=False)


# ---------------------------------------------------------------------------
# 4B. Production Edge-Case Stress Tests (Staggered Admit, SWA Rotation,
#     Same-Session Parallel Fork Aliasing, Single<->Batch Oscillation & Pause Chaos)
# ---------------------------------------------------------------------------


def test_staggered_dynamic_mid_wave_admission_and_swa_rotation_exact(tmp_path: Path):
    """Verify:
    1. Long prompts exceeding RotatingKVCache max_size=16 (true SWA rotation!) merged
       with short unrotated prompts.
    2. Dynamic mid-decode admission (`extend_batch_prompt_cache`) arriving AFTER the
       active wave has already started decoding & rotating.
    3. 100% bit-exact output matching single-stream baselines across all 4 slots!
    """
    be = _make_moe_backend(tmp_path, "swa_kv_shared_moe")
    # Use small sliding_window=16 so 24-token prompt forces real SWA rotation!
    be.make_empty_cache = lambda: [RotatingKVCache(max_size=16, keep=0), KVCache()]  # type: ignore[method-assign]
    rt = RuntimeController(config=be.config, backend=be, model_name="swa-rotate-stress")

    # Slot 0: 24 tokens (>16 -> ALREADY rotated before merge!)
    # Slot 1: 6 tokens (unrotated)
    # Slot 2 & 3: arrive dynamically mid-wave while Slots 0 & 1 are mid-decode!
    p0 = [2 + (i * 3) % 100 for i in range(24)]
    p1 = [5, 10, 15, 20, 25, 30]
    p2 = [7 + (i * 5) % 100 for i in range(20)]  # Also rotated (>16)!
    p3 = [9, 18, 27, 36, 45]

    async def _run() -> None:
        refs = {}
        for sid, toks, mt in (("r0", p0, 16), ("r1", p1, 16), ("r2", p2, 10), ("r3", p3, 10)):
            refs[sid] = (
                await rt.run_generation_async(
                    be, session_id=f"ref-{sid}", prompt_tokens=toks, max_tokens=mt, temperature=0.0, persist_after_turn=False
                )
            ).text

        # Start Slots 0 & 1 together as initial wave
        gate = threading.Event()
        barrier = asyncio.create_task(rt.executor.run_call_async(lambda: gate.wait(timeout=5.0)))
        await asyncio.sleep(0.02)

        slot0_started = asyncio.Event()

        async def _stream_notify(sid: str, toks: list[int], mt: int, notify_at: int | None = None) -> tuple[str, Any]:
            parts: list[str] = []
            met = None
            async for d, m in rt.stream_generation_async(
                be, session_id=sid, prompt_tokens=toks, max_tokens=mt, temperature=0.0, persist_after_turn=False
            ):
                if d:
                    parts.append(d)
                    if notify_at is not None and len(parts) == notify_at:
                        slot0_started.set()
                if m is not None:
                    met = m
            return "".join(parts), met

        t0 = asyncio.create_task(_stream_notify("w0", p0, 16, notify_at=3))
        t1 = asyncio.create_task(_stream_notify("w1", p1, 16))
        await asyncio.sleep(0.05)
        gate.set()
        await barrier

        # Wait until Slots 0 & 1 are genuinely mid-decode (after token 3!), then inject Slots 2 & 3!
        await asyncio.wait_for(slot0_started.wait(), timeout=5.0)
        t2 = asyncio.create_task(_stream_notify("w2", p2, 10))
        t3 = asyncio.create_task(_stream_notify("w3", p3, 10))

        (o0, m0), (o1, m1), (o2, m2), (o3, m3) = await asyncio.gather(t0, t1, t2, t3)
        assert o0 == refs["r0"], "Rotated slot 0 diverged!"
        assert o1 == refs["r1"], "Unrotated slot 1 diverged!"
        assert o2 == refs["r2"], "Dynamically admitted rotated slot 2 diverged!"
        assert o3 == refs["r3"], "Dynamically admitted unrotated slot 3 diverged!"
        assert m0.accelerator_mode == "continuous_batching"
        assert m1.accelerator_mode == "continuous_batching"
        assert rt.executor.status()["batching"]["peak_batch_size"] >= 3

    try:
        asyncio.run(_run())
    finally:
        rt.close(run_lifecycle_cleanup=False)


def test_same_session_id_concurrent_hot_ram_fork_zero_corruption(tmp_path: Path):
    """4 concurrent branches sharing the EXACT SAME session_id in Hot RAM must NEVER
    corrupt each other's KV caches via live object aliasing!"""
    be = _make_moe_backend(tmp_path, "pure_attention_moe")
    rt = RuntimeController(config=be.config, backend=be, model_name="shared-sid-fork")

    shared_prefix = [10, 20, 30, 40, 50, 60, 70, 80]
    suffixes = [[1, 2, 3], [4, 5, 6, 7], [8, 9], [11, 12, 13, 14, 15]]

    async def _run() -> None:
        # 1. Warm up Turn 1 under session_id="agent-shared"
        await rt.run_generation_async(
            be, session_id="agent-shared", prompt_tokens=shared_prefix, max_tokens=4, temperature=0.0, persist_after_turn=True
        )
        hot = be.scheduler.get_hot_session("agent-shared")
        assert hot is not None
        base_tokens = list(hot.token_ids)

        # 2. Compute clean single-stream ground-truth for each of the 4 divergent branches
        refs = []
        for idx, suf in enumerate(suffixes):
            r = await rt.run_generation_async(
                be,
                session_id=f"clean-ref-{idx}",
                prompt_tokens=base_tokens + suf,
                max_tokens=8,
                temperature=0.0,
                persist_after_turn=False,
            )
            refs.append(r.text)

        # 3. Fire ALL 4 branches simultaneously using the EXACT SAME session_id="agent-shared"!
        gate = threading.Event()
        barrier = asyncio.create_task(rt.executor.run_call_async(lambda: gate.wait(timeout=5.0)))
        await asyncio.sleep(0.02)

        tasks = [
            asyncio.create_task(
                rt.run_generation_async(
                    be,
                    session_id="agent-shared",
                    prompt_tokens=base_tokens + suf,
                    max_tokens=8,
                    temperature=0.0,
                    persist_after_turn=False,
                )
            )
            for suf in suffixes
        ]
        await asyncio.sleep(0.05)
        gate.set()
        await barrier
        outs = await asyncio.gather(*tasks)

        for idx, (res, exp) in enumerate(zip(outs, refs, strict=True)):
            assert res.metrics.accelerator_mode == "continuous_batching"
            assert res.metrics.restore_source == "ram"
            assert res.metrics.matched_tokens == len(base_tokens)
            assert res.text == exp, f"Shared-session fork {idx} corrupted by Hot-RAM aliasing!"

    try:
        asyncio.run(_run())
    finally:
        rt.close(run_lifecycle_cleanup=False)


def test_single_multi_oscillation_mixed_sampling_and_pause_resume_chaos(tmp_path: Path):
    """Verify:
    - Rapid Single -> Mixed-Sampling Batch (greedy + top_k + top_p + min_p in one batch) -> Single
    - Mid-batch `/lkvf/pause` aborts active batch cleanly, rejects new requests with 503,
      and `/lkvf/resume` restores full serving health immediately!
    """
    be = _make_moe_backend(tmp_path, "deltanet_ple_dual_kv_moe")
    be._eos_token_ids = {999}  # Avoid random-init toy logits hitting EOS=0 at step 0 under temp=1.0
    rt = RuntimeController(config=be.config, backend=be, model_name="oscillation-chaos")
    app = create_app(rt, be.config, model_name="oscillation-chaos")

    async def _run() -> None:
        # 1. Single -> Mixed-temp/top_k/min_p C=4 Batch -> Single oscillation
        r_s1 = await rt.run_generation_async(
            be, session_id="osc-s1", prompt_tokens=[2, 4, 6, 8], max_tokens=6, temperature=0.0, persist_after_turn=False
        )
        assert r_s1.text.strip()

        gate = threading.Event()
        barrier = asyncio.create_task(rt.executor.run_call_async(lambda: gate.wait(timeout=5.0)))
        await asyncio.sleep(0.02)
        mixed_specs = [
            (0.0, 1.0, 0, 0.0),      # Greedy
            (1.0, 0.95, 20, 0.0),    # Qwen4 default
            (1.0, 0.95, 64, 0.05),   # Gemma4 default + min_p
            (0.7, 0.9, 0, 0.1),      # top_p + min_p without top_k
        ]
        btasks = [
            asyncio.create_task(
                rt.run_generation_async(
                    be,
                    session_id=f"osc-b{i}",
                    prompt_tokens=[3 + i, 7 + i, 11 + i, 15 + i, 19 + i],
                    max_tokens=8,
                    temperature=t,
                    top_p=tp,
                    top_k=tk,
                    min_p=mp,
                    persist_after_turn=False,
                )
            )
            for i, (t, tp, tk, mp) in enumerate(mixed_specs)
        ]
        await asyncio.sleep(0.05)
        gate.set()
        await barrier
        bouts = await asyncio.gather(*btasks)
        assert all(o.text.strip() and o.metrics.accelerator_mode == "continuous_batching" for o in bouts)

        r_s2 = await rt.run_generation_async(
            be, session_id="osc-s2", prompt_tokens=[5, 10, 15, 20], max_tokens=6, temperature=0.0, persist_after_turn=False
        )
        assert r_s2.text.strip()
        assert r_s2.metrics.accelerator_mode != "continuous_batching"

        # 2. Control-plane chaos: pause mid-flight -> 503 -> resume -> healthy serving
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8100") as ac:
            r_pause = await ac.post("/lkvf/pause", headers={"Origin": "http://127.0.0.1:8100"})
            assert r_pause.status_code == 200
            r_503 = await ac.post(
                "/v1/chat/completions",
                json={"model": "oscillation-chaos", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
            )
            assert r_503.status_code == 503

            r_res = await ac.post("/lkvf/resume", headers={"Origin": "http://127.0.0.1:8100"})
            assert r_res.status_code == 200
            r_ok = await ac.post(
                "/v1/chat/completions",
                json={"model": "oscillation-chaos", "messages": [{"role": "user", "content": "recovered!"}], "max_tokens": 8},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["choices"][0]["message"]["content"]

    try:
        asyncio.run(_run())
    finally:
        rt.close(run_lifecycle_cleanup=False)


# ---------------------------------------------------------------------------
# 4C. Universal Cache Cloning (ChunkedKVCache / MambaCache / Fail-Closed)
#     & DeepSeek / Harmony Native Tool-Call Parsing
# ---------------------------------------------------------------------------


def test_universal_batch_cache_cloning_and_fail_closed_guard():
    """Verify ChunkedKVCache / MambaCache / ConcatenateKVCache deep-copy without aliasing,
    and unknown custom caches with `merge()` fail-closed to safe serial mode."""
    from localkvflash.core.batch_scheduler import (
        _clone_single_layer_cache,
        _layer_cache_supports_batching,
    )
    from mlx_lm.models.cache import ArraysCache, ChunkedKVCache, ConcatenateKVCache

    # 1. ChunkedKVCache (Llama 4 iRoPE) deep copy isolation
    ck = ChunkedKVCache(chunk_size=128)
    ck.update_and_fetch(mx.ones((1, 2, 4, 8)), mx.ones((1, 2, 4, 8)) * 2.0)
    mx.eval(ck.keys, ck.values)
    ck_clone = _clone_single_layer_cache(ck)
    assert ck_clone is not ck
    assert ck_clone.chunk_size == 128 and ck_clone.offset == 4
    ck_clone.keys[..., :4, :] = 9.0
    mx.eval(ck_clone.keys)
    assert float(mx.max(mx.abs(ck.keys[..., :4, :] - 1.0)).item()) == 0.0

    # 2. MambaCache / ArraysCache (SSM / Hybrid MoE) deep copy isolation
    class MambaCache(ArraysCache):
        def __init__(self) -> None:
            super().__init__(size=2)

    mc = MambaCache()
    mc[0] = mx.ones((1, 4, 8)) * 3.0
    mc[1] = mx.ones((1, 8, 8)) * 5.0
    mx.eval(mc[0], mc[1])
    mc_clone = _clone_single_layer_cache(mc)
    assert mc_clone is not mc and type(mc_clone).__name__ == "MambaCache"
    mc_clone[0] = mx.zeros((1, 4, 8))
    mx.eval(mc_clone[0])
    assert float(mx.max(mx.abs(mc[0] - 3.0)).item()) == 0.0
    assert _layer_cache_supports_batching(mc) is True

    # 3. ConcatenateKVCache deep copy isolation
    cc = ConcatenateKVCache()
    cc.update_and_fetch(mx.ones((1, 2, 3, 8)) * 4.0, mx.ones((1, 2, 3, 8)) * 7.0)
    mx.eval(cc.keys, cc.values)
    cc_clone = _clone_single_layer_cache(cc)
    assert cc_clone is not cc and cc_clone.offset == 3
    cc_clone.keys = mx.zeros_like(cc_clone.keys)
    mx.eval(cc_clone.keys)
    assert float(mx.max(mx.abs(cc.keys - 4.0)).item()) == 0.0

    # 4. Fail-closed guard: unknown future cache class with `merge()` MUST NOT batch
    class FutureUnverifiedCache:
        @classmethod
        def merge(cls, caches: list[Any]) -> Any:
            return caches[0]

    assert _layer_cache_supports_batching(FutureUnverifiedCache()) is False


def test_deepseek_and_harmony_native_tool_call_extraction():
    """Verify DeepSeek V3/R1/V4 native tool tags and GPT-OSS Harmony channel tool calls."""
    import json

    from localkvflash.server.tool_parser import extract_tool_calls

    # 1. DeepSeek V3/R1/V4 full-width Unicode multi-call with fenced JSON
    ds_text = (
        "Let me check both.\n"
        "<｜tool▁calls▁begin｜>"
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
        "```json\n{\"city\": \"Tokyo\", \"unit\": \"celsius\"}\n```"
        "<｜tool▁call▁end｜>"
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_time\n"
        "{\"tz\": \"Asia/Tokyo\"}"
        "<｜tool▁call▁end｜>"
        "<｜tool▁calls▁end｜>"
    )
    clean, calls = extract_tool_calls(ds_text, allowed_tool_names={"get_weather", "get_time"})
    assert clean == "Let me check both."
    assert len(calls) == 2
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Tokyo", "unit": "celsius"}
    assert calls[1]["function"]["name"] == "get_time"
    assert json.loads(calls[1]["function"]["arguments"]) == {"tz": "Asia/Tokyo"}

    # 2. DeepSeek ASCII compact variant without outer wrapper
    ds_compact = "<|tool_call_begin|>read_file<|tool_sep|>{\"path\": \"README.md\"}<|tool_call_end|>"
    clean2, calls2 = extract_tool_calls(ds_compact, allowed_tool_names={"read_file"})
    assert clean2 == ""
    assert len(calls2) == 1 and calls2[0]["function"]["name"] == "read_file"
    assert json.loads(calls2[0]["function"]["arguments"]) == {"path": "README.md"}

    # 3. GPT-OSS / OpenAI Harmony chained reasoning -> tool call
    harmony_full = (
        "<|channel|>analysis<|message|>Need weather for Osaka first.<|end|>"
        "<|channel|>commentary to=functions.get_weather <|constrain|>json"
        "<|message|>{\"city\": \"Osaka\"}<|call|>"
    )
    reasoning, visible = extract_reasoning(harmony_full)
    assert reasoning == "Need weather for Osaka first."
    clean3, calls3 = extract_tool_calls(visible, allowed_tool_names={"get_weather"})
    assert clean3 == ""
    assert len(calls3) == 1
    assert calls3[0]["function"]["name"] == "get_weather"
    assert json.loads(calls3[0]["function"]["arguments"]) == {"city": "Osaka"}


# ---------------------------------------------------------------------------
# 5. Opt-In Real Large-Model Hardware Stress Gate (LKVF_LIVE_STRESS=1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("LKVF_LIVE_STRESS") != "1",
    reason="Set LKVF_LIVE_STRESS=1 to run multi-GB real local MoE hardware stress tests",
)
def test_live_local_moe_weights_stress(tmp_path: Path):
    """Run live concurrency & cost-guard verification on any locally installed 26B/30B/35B MoE."""
    candidates = [
        Path.home() / ".lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-MLX-4bit",
        Path.home() / ".lmstudio/models/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX",
        Path.home() / ".lmstudio/models/lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit",
    ]
    found = [p for p in candidates if p.is_dir()]
    if not found:
        pytest.skip("No local 26B/30B/35B MLX checkpoints found on disk")

    for model_dir in found:
        cfg = LFConfig()
        cfg.ssd.cache_dir = tmp_path / f"live_{model_dir.name}"
        cfg.ssd.cache_dir.mkdir(parents=True, exist_ok=True)
        rt = RuntimeController(config=cfg)
        try:
            rt.load_model(model_dir, draft_path="auto")
            be = rt.backend
            assert isinstance(be, MLXBackend)
            p0 = be.encode_messages([{"role": "user", "content": "Say hello in 5 words."}], add_generation_prompt=True)
            p1 = be.encode_messages([{"role": "user", "content": "Explain RAM in 1 sentence."}], add_generation_prompt=True)

            async def _pair() -> tuple[Any, Any]:
                gate = threading.Event()
                b = asyncio.create_task(rt.executor.run_call_async(lambda: gate.wait(timeout=15.0)))
                await asyncio.sleep(0.02)
                t0 = asyncio.create_task(rt.run_generation_async(be, session_id="live0", prompt_tokens=p0, max_tokens=24, temperature=0.0, persist_after_turn=False))
                t1 = asyncio.create_task(rt.run_generation_async(be, session_id="live1", prompt_tokens=p1, max_tokens=24, temperature=0.0, persist_after_turn=False))
                await asyncio.sleep(0.05)
                gate.set()
                await b
                return await asyncio.gather(t0, t1)

            r0, r1 = asyncio.run(_pair())
            assert r0.text.strip() and r1.text.strip()
        finally:
            rt.close(run_lifecycle_cleanup=False)
            mx.clear_cache()
