"""Tests verifying universal Top-10 open-source model family cache architectures & cold tables."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
import numpy as np
from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    ChunkedKVCache,
    ConcatenateKVCache,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
)

from localkvflash.config import LFConfig
from localkvflash.core.codecs import CodecRegistry
from localkvflash.core.cold_table_store import ColdSingleEmbeddingStore, detect_offloadable_cold_tables
from localkvflash.core.model_compat import (
    TOP10_MODEL_FAMILIES,
    inspect_model_architecture,
    resolve_family_spec,
    resolve_safe_kv_group_size,
)
from localkvflash.core.scheduler import TieredCacheScheduler


def _make_cfg(tmp_path: Path) -> LFConfig:
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    cfg.ssd.block_tokens = 16
    cfg.ssd.direct_io = False
    cfg.ssd.kv_quantization = "native_q8"
    return cfg


def test_top10_family_matrix_and_kv_group_safety():
    assert len(TOP10_MODEL_FAMILIES) >= 10
    for mt, expected_family in [
        ("qwen3_moe", "qwen"),
        ("qwen4_exp", "qwen"),
        ("deepseek_v32", "deepseek"),
        ("llama4", "llama"),
        ("gemma4", "gemma"),
        ("mistral3", "mistral"),
        ("glm4_moe", "glm"),
        ("phi3", "phi"),
        ("minimax", "minimax"),
        ("kimi_linear", "kimi"),
        ("falcon_h1", "ssm_hybrid_open"),
        ("gpt_oss", "ssm_hybrid_open"),
    ]:
        spec = resolve_family_spec(mt)
        assert spec is not None and spec.family == expected_family

    # Safe KV group_size resolution
    assert resolve_safe_kv_group_size({"head_dim": 128}, preferred=64) == 64
    assert resolve_safe_kv_group_size({"kv_lora_rank": 512, "qk_rope_head_dim": 64}, preferred=64) == 64
    assert resolve_safe_kv_group_size({"head_dim": 96}, preferred=64) == 32
    assert resolve_safe_kv_group_size({"head_dim": 80}, preferred=64) is None


def test_llama4_chunked_kv_roundtrip(tmp_path: Path):
    """Verify Llama 4 hybrid ChunkedKVCache + QuantizedKVCache exact SSD round-trip."""
    cfg = _make_cfg(tmp_path)
    sched = TieredCacheScheduler(cfg, as_mlx=True)
    fp = "llama4" + "0" * 58
    try:
        # 2 layers: layer 0 = ChunkedKVCache(chunk_size=12), layer 1 = QuantizedKVCache
        c0 = ChunkedKVCache(chunk_size=12)
        c1 = QuantizedKVCache(group_size=64, bits=8)

        k_in = mx.random.normal((1, 2, 20, 64)).astype(mx.bfloat16)
        v_in = mx.random.normal((1, 2, 20, 64)).astype(mx.bfloat16)
        c0.update_and_fetch(k_in, v_in)
        c0.maybe_trim_front()  # trims from 20 -> 12 with start_position=8
        c1.update_and_fetch(k_in, v_in)
        mx.eval(c0.keys, c0.values, c1.keys, c1.values)

        assert c0.offset == 20 and c0.start_position == 8 and c0.chunk_size == 12
        assert sched.codecs.has_non_truncatable_layers([c0, c1]) is True

        tokens = list(range(100, 120))
        sched.register_hot_session("llama4-s1", fp, tokens, [c0, c1])
        sched.persist_session("llama4-s1", boundary_kind="turn_end")
        sched.evict_hot_session("llama4-s1", persist=False)

        def make_empty():
            return [ChunkedKVCache(chunk_size=12), QuantizedKVCache(group_size=64, bits=8)]

        res = sched.restore_prefix("llama4-s1", fp, tokens + [999], make_empty_cache_fn=make_empty)
        assert res.source == "ssd"
        assert res.matched_tokens == 20
        r0, r1 = res.prompt_cache
        assert type(r0).__name__ == "ChunkedKVCache"
        assert r0.offset == 20 and r0.start_position == 8 and r0.chunk_size == 12
        assert np.array_equal(np.asarray(r0.keys.astype(mx.float32)), np.asarray(c0.keys.astype(mx.float32)))
        assert r1.offset == 20
    finally:
        sched.close()


def test_gemma4_rotating_swa_and_deepseek_cachelist_roundtrip(tmp_path: Path):
    """Verify Gemma 4 RotatingKVCache + DeepSeek V3.2 CacheList(QuantizedKVCache, KVCache)."""
    cfg = _make_cfg(tmp_path)
    sched = TieredCacheScheduler(cfg, as_mlx=True)
    fp = "hybrid" + "0" * 58
    try:
        # Layer 0: Gemma 4 RotatingKVCache(max_size=16)
        # Layer 1: DeepSeek V3.2 / Qwen4 CacheList(QuantizedKVCache, KVCache)
        # Layer 2: Qwen4 / Mamba2 / MiniMax ArraysCache
        # Layer 3: AFM7 ConcatenateKVCache
        swa = RotatingKVCache(max_size=16, keep=2)
        ds_main = QuantizedKVCache(group_size=64, bits=8)
        ds_idx = KVCache()
        cl = CacheList(ds_main, ds_idx)
        rec = ArraysCache(size=2)
        cat = ConcatenateKVCache()

        k_in = mx.random.normal((1, 2, 36, 64)).astype(mx.bfloat16)
        v_in = mx.random.normal((1, 2, 36, 64)).astype(mx.bfloat16)
        swa.update_and_fetch(k_in, v_in)
        ds_main.update_and_fetch(k_in, v_in)
        ds_idx.update_and_fetch(k_in, v_in)
        rec[0] = mx.ones((1, 4, 8), dtype=mx.float32) * 3.25
        rec[1] = mx.arange(12, dtype=mx.int32)
        cat.update_and_fetch(k_in, v_in)
        mx.eval(swa.keys, swa.values, ds_main.keys, ds_idx.keys, rec[0], rec[1], cat.keys)

        caches = [swa, cl, rec, cat]
        tokens = list(range(1000, 1036))

        prof = inspect_model_architecture(
            model=object(),
            model_config={"model_type": "gemma4", "text_config": {"head_dim": 256}},
            prompt_cache=caches,
            codecs=sched.codecs,
            native_kv_quant_enabled=True,
            kv_group_size=64,
            kv_bits=8,
        )
        assert prof.family == "gemma"
        assert prof.checkpoint_strategy == "hybrid_semantic"
        assert prof.layer_count == 4

        sched.register_hot_session("mix-s1", fp, tokens, caches)
        sched.persist_session("mix-s1", boundary_kind="turn_end")
        sched.evict_hot_session("mix-s1", persist=False)

        def make_empty():
            return [
                RotatingKVCache(max_size=16, keep=2),
                CacheList(QuantizedKVCache(group_size=64, bits=8), KVCache()),
                ArraysCache(size=2),
                ConcatenateKVCache(),
            ]

        res = sched.restore_prefix("mix-s1", fp, tokens + [2000], make_empty_cache_fn=make_empty)
        assert res.source == "ssd"
        assert res.matched_tokens == 36
        r_swa, r_cl, r_rec, r_cat = res.prompt_cache

        assert r_swa.offset == 36 and r_swa.max_size == 16 and r_swa.keep == 2
        assert np.array_equal(
            np.asarray(r_swa.keys.astype(mx.float32)), np.asarray(swa.keys.astype(mx.float32))
        )
        assert r_cl.caches[0].offset == 36 and r_cl.caches[1].offset == 36
        assert np.allclose(np.asarray(r_rec[0]), np.asarray(rec[0]))
        assert np.array_equal(np.asarray(r_rec[1]), np.asarray(rec[1]))
        assert type(r_cat).__name__ == "ConcatenateKVCache" and r_cat.offset == 36
    finally:
        sched.close()


def test_falcon_h1_cachelist_with_recurrent_subcache_is_non_truncatable():
    """CacheList containing ArraysCache must be detected as non-truncatable."""
    reg = CodecRegistry()
    cl_hybrid = CacheList(KVCache(), ArraysCache(size=1))
    cl_pure = CacheList(QuantizedKVCache(), KVCache())
    assert reg.is_cache_truncatable(cl_hybrid) is False
    assert reg.is_cache_truncatable(cl_pure) is True
    assert reg.has_non_truncatable_layers([cl_pure]) is False
    assert reg.has_non_truncatable_layers([cl_pure, cl_hybrid]) is True


def test_cold_single_embedding_store_bit_exact(tmp_path: Path):
    """Verify generic ColdSingleEmbeddingStore (Gemma 3n/4 PLE style) matches mx.dequantize bit-exact."""
    rows, dim = 64, 128
    w_raw = mx.random.normal((rows, dim)).astype(mx.bfloat16)
    wq, scales, biases = mx.quantize(w_raw, group_size=64, bits=4)
    mx.eval(wq, scales, biases)

    shard_name = "model-00001-of-00001.safetensors"
    prefix = "language_model.model.embed_tokens_per_layer"
    tensors = {
        f"{prefix}.weight": wq,
        f"{prefix}.scales": scales,
        f"{prefix}.biases": biases,
    }
    mx.save_safetensors(str(tmp_path / shard_name), tensors)
    weight_map = {k: shard_name for k in tensors}

    # Verify metadata scanner detects it when threshold is small
    det = detect_offloadable_cold_tables(tmp_path, weight_map, min_table_bytes=1024)
    assert prefix in det["single_per_layer"]

    store = ColdSingleEmbeddingStore(
        model_dir=tmp_path,
        key_prefix=prefix,
        weight_map=weight_map,
        group_size=64,
        bits=4,
        direct_io=False,
    )
    try:
        query = mx.array([[0, 5, 63, 5, 17]])
        out_ssd = store.fetch_rows_mlx(query)
        mx.eval(out_ssd)

        full_deq = mx.dequantize(wq, scales, biases, group_size=64, bits=4)
        out_ref = full_deq[query]
        mx.eval(out_ref)

        diff = float(mx.max(mx.abs(out_ssd.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert diff == 0.0
        assert store.stats()["bytes_offloaded"] > 0
    finally:
        store.close()
