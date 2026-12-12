"""End-to-end tests for RadixIndex, MLX hybrid codecs, and TieredCacheScheduler."""

from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, QuantizedKVCache  # noqa: E402

from localkvflash.config import LFConfig
from localkvflash.core.scheduler import TieredCacheScheduler


def _make_hybrid_qwen4_like_cache(seq_len: int, quantize_main_kv: bool = False):
    """Build a realistic miniature Qwen4 hybrid prompt_cache:
    - Layer 0: ArraysCache(2) [conv bf16, ssm fp32]
    - Layer 1: ArraysCache(4) [conv bf16, ssm fp32, ple_conv bf16, ngram int32]
    - Layer 2: CacheList(KVCache/QuantizedKVCache, KVCache) [Main KV + Indexer KV]
    """
    mx.random.seed(42)

    l0 = ArraysCache(2)
    l0[0] = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
    l0[1] = mx.random.normal((1, 4, 16, 16)).astype(mx.float32)

    l1 = ArraysCache(4)
    l1[0] = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
    l1[1] = mx.random.normal((1, 4, 16, 16)).astype(mx.float32)
    l1[2] = mx.random.normal((1, 9, 64)).astype(mx.bfloat16)
    l1[3] = mx.array([[101, 202]], dtype=mx.int32)

    main_kv = KVCache()
    k = mx.random.normal((1, 2, seq_len, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, seq_len, 128)).astype(mx.bfloat16)
    main_kv.update_and_fetch(k, v)
    if quantize_main_kv:
        main_kv = main_kv.to_quantized(group_size=64, bits=8)

    idx_kv = KVCache()
    ik = mx.random.normal((1, 1, seq_len, 64)).astype(mx.bfloat16)
    iv = mx.random.normal((1, 1, seq_len, 64)).astype(mx.bfloat16)
    idx_kv.update_and_fetch(ik, iv)

    l2 = CacheList(main_kv, idx_kv)
    caches = [l0, l1, l2]
    mx.eval(l0[0], l0[1], l1[0], l1[1], l1[2], l1[3], idx_kv.keys, idx_kv.values)
    return caches


def _make_empty_hybrid_cache():
    return [ArraysCache(2), ArraysCache(4), CacheList(KVCache(), KVCache())]


def test_hybrid_cache_persist_and_restart_bit_exact_bf16(tmp_path: Path):
    """Verify 100% prefix hit (including unaligned tail tokens) and bit-exact BF16/FP32 restore across restart."""
    cfg = LFConfig()
    cfg.hardware.preset = "max-fidelity"
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    cfg.ssd.block_tokens = 256
    cfg.ssd.quota = "16GB"
    cfg.ssd.direct_io = True

    model_fp = "1" * 64
    tokens = list(range(1000, 1000 + 600))  # 2 full 256-tok blocks + 88 tail tokens!
    orig_cache = _make_hybrid_qwen4_like_cache(seq_len=len(tokens), quantize_main_kv=False)

    sched1 = TieredCacheScheduler(cfg, as_mlx=True)
    sched1.register_hot_session("sess-a", model_fp, tokens, orig_cache, title="Session A")
    p_res = sched1.persist_session("sess-a", boundary_kind="turn_end", quant_mode="none")
    assert p_res.new_blocks_written == 2
    assert p_res.checkpoint_written
    sched1.close()

    # Simulate full process restart: brand new scheduler reading the same cache_dir
    sched2 = TieredCacheScheduler(cfg, as_mlx=True)
    try:
        # Ask to resume with 600 cached tokens + 15 new tokens
        extended_tokens = tokens + list(range(9000, 9015))
        r_res = sched2.restore_prefix(
            session_id="sess-a",
            model_fp=model_fp,
            token_ids=extended_tokens,
            make_empty_cache_fn=_make_empty_hybrid_cache,
        )
        assert r_res.source == "ssd"
        assert r_res.matched_tokens == 600  # 100% hit including 88 tail tokens!
        assert r_res.blocks_read == 2
        assert r_res.checkpoint_read
        restored = r_res.prompt_cache
        assert restored is not None

        # Verify BIT-EXACT equality across all 3 layers (SSM, PLE, Main KV, Indexer KV)
        assert mx.array_equal(orig_cache[0][0], restored[0][0]).item()
        assert mx.array_equal(orig_cache[0][1], restored[0][1]).item()
        for j in range(4):
            assert mx.array_equal(orig_cache[1][j], restored[1][j]).item()

        orig_m, rest_m = orig_cache[2].caches[0], restored[2].caches[0]
        assert rest_m.offset == 600
        assert mx.array_equal(orig_m.keys[..., :600, :], rest_m.keys[..., :600, :]).item()
        assert mx.array_equal(orig_m.values[..., :600, :], rest_m.values[..., :600, :]).item()

        orig_i, rest_i = orig_cache[2].caches[1], restored[2].caches[1]
        assert rest_i.offset == 600
        assert mx.array_equal(orig_i.keys[..., :600, :], rest_i.keys[..., :600, :]).item()
    finally:
        sched2.close()


def test_hybrid_cache_native_q8_zero_requant_roundtrip(tmp_path: Path):
    """Verify native QuantizedKVCache (bits=8) persists & restores bit-exact without re-quantization."""
    cfg = LFConfig()
    cfg.hardware.preset = "balanced"
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    cfg.ssd.block_tokens = 256
    cfg.ssd.quota = "16GB"

    model_fp = "2" * 64
    tokens = list(range(500, 500 + 550))  # 2 blocks + 38 tail tokens
    orig_cache = _make_hybrid_qwen4_like_cache(seq_len=len(tokens), quantize_main_kv=True)

    sched = TieredCacheScheduler(cfg, as_mlx=True)
    try:
        sched.register_hot_session("sess-q8", model_fp, tokens, orig_cache)
        sched.evict_hot_session("sess-q8", persist=True)
        assert sched.get_hot_session("sess-q8") is None

        r_res = sched.restore_prefix(
            session_id="sess-q8",
            model_fp=model_fp,
            token_ids=tokens,
            make_empty_cache_fn=_make_empty_hybrid_cache,
        )
        assert r_res.source == "ssd"
        assert r_res.matched_tokens == 550
        rest_m = r_res.prompt_cache[2].caches[0]
        assert isinstance(rest_m, QuantizedKVCache)
        assert rest_m.offset == 550
        orig_m = orig_cache[2].caches[0]
        for p in range(3):
            assert mx.array_equal(orig_m.keys[p][..., :550, :], rest_m.keys[p][..., :550, :]).item()
            assert mx.array_equal(orig_m.values[p][..., :550, :], rest_m.values[p][..., :550, :]).item()
    finally:
        sched.close()


def test_shared_system_prompt_dedup_and_checkpoint_gc(tmp_path: Path):
    """Verify global block dedup, shared system_prompt checkpoint preservation, and old turn GC."""
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    cfg.ssd.block_tokens = 256
    cfg.ssd.quota = "16GB"

    model_fp = "3" * 64
    sys_tokens = list(range(1, 1 + 300))  # 1 block + 44 tail tokens
    turn1_tokens = sys_tokens + list(range(5000, 5000 + 260))  # 560 tokens
    turn2_tokens = turn1_tokens + list(range(6000, 6000 + 200))  # 760 tokens

    evict_callbacks = []
    sched = TieredCacheScheduler(cfg, on_ram_evict=lambda: evict_callbacks.append(1), as_mlx=True)
    try:
        # Persist system prompt boundary
        sched.register_hot_session("s1", model_fp, sys_tokens, _make_hybrid_qwen4_like_cache(300))
        r_sys = sched.persist_session("s1", boundary_kind="system_prompt")
        assert r_sys.new_blocks_written == 1

        # Advance s1 through turn1, turn2, turn3 -> turn1 & turn2 checkpoints GC'd, system_prompt kept!
        sched.register_hot_session("s1", model_fp, turn1_tokens, _make_hybrid_qwen4_like_cache(560))
        sched.persist_session("s1", boundary_kind="turn_end")
        sched.register_hot_session("s1", model_fp, turn2_tokens, _make_hybrid_qwen4_like_cache(760))
        sched.persist_session("s1", boundary_kind="turn_end")
        turn3_tokens = turn2_tokens + list(range(7000, 7000 + 80))
        sched.register_hot_session("s1", model_fp, turn3_tokens, _make_hybrid_qwen4_like_cache(840))
        sched.persist_session("s1", boundary_kind="turn_end")

        # Brand new session s2 sharing only sys_tokens + different user query -> hits sys_tokens (300)!
        s2_tokens = sys_tokens + list(range(8000, 8000 + 50))
        match = sched.restore_prefix("s2", model_fp, s2_tokens, _make_empty_hybrid_cache)
        assert match.source == "ssd"
        assert match.matched_tokens == 300

        # Evict s1 and verify callback fired
        assert sched.evict_hot_session("s1", persist=True)
        assert len(evict_callbacks) == 1

        # Compact fragmented checkpoint slab (turn1 checkpoint was GC'd) and verify s2 still restores
        compacted, reclaimed = sched.compact_slabs(dead_ratio_threshold=0.20)
        assert compacted >= 1
        assert reclaimed > 0
        sched.evict_hot_session("s2", persist=False)
        match_after = sched.restore_prefix("s2-again", model_fp, s2_tokens, _make_empty_hybrid_cache)
        assert match_after.source == "ssd"
        assert match_after.matched_tokens == 300
    finally:
        sched.close()


def test_state_only_gguf_checkpoint_match_without_kv_blocks(tmp_path: Path):
    """GGUF / pure-SSM models store 0 kv_blocks and anchor full-state checkpoints on block hashes."""
    from localkvflash.core.radix_index import RadixIndex, chain_block_hashes, hash_checkpoint_id
    from localkvflash.core.slab_store import RecordLocation

    idx = RadixIndex(tmp_path / "gguf_radix.sqlite")
    try:
        model_fp = "gguf-qwen3-4b-q4km"
        block_tokens = 256
        # Turn 1 prefill (600 tokens = 2 full blocks + 88 tail tokens)
        prefill_tokens = list(range(100, 700))
        chain, tail = chain_block_hashes(prefill_tokens, block_tokens, model_fp)
        assert len(chain) == 2
        assert len(tail) == 88
        prefix_block_id = chain[-1][0]
        ckpt_id = hash_checkpoint_id(prefix_block_id, tail, len(prefill_tokens), model_fp)

        idx.put_checkpoint(
            ckpt_id=ckpt_id,
            model_fp=model_fp,
            prefix_block_id=prefix_block_id,
            total_tokens=len(prefill_tokens),
            tail_token_ids=tail,
            boundary_kind="system_prompt",
            session_id="gguf-s1",
            location=RecordLocation(channel="ckpt", slab_id=1, offset=4096, total_bytes=8192),
        )

        # Turn 2 extends Turn 1 with a new user query (zero kv_blocks exist in DB!)
        turn2_tokens = prefill_tokens + list(range(9000, 9040))
        match = idx.match_prefix(
            model_fp=model_fp,
            token_ids=turn2_tokens,
            block_tokens=block_tokens,
            requires_checkpoint=True,
        )
        assert match.checkpoint is not None
        assert match.checkpoint.ckpt_id == ckpt_id
        assert match.matched_tokens == 600
        assert match.matched_blocks == ()
    finally:
        idx.close()
