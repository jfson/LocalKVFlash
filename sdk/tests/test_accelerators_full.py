"""Comprehensive tests for all 6 open-source accelerator tiers, exact cache rollback,
fail-safe fallback, Active-Param Ratio Guard, and HTTP telemetry headers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn  # noqa: E402
from mlx_lm.models.cache import KVCache, RotatingKVCache  # noqa: E402

from localkvflash.backends.accelerators import (
    DFlash2Accelerator,
    Eagle3Accelerator,
    NGramMatcher,
    NativeMTPAccelerator,
    PromptLookupAccelerator,
    SpeculationGovernor,
    build_accelerator_plan,
    load_accelerator,
    rollback_caches,
    snapshot_rotating_caches,
)
from localkvflash.backends.accelerators.dflash2 import DFlash2Config, DFlash2DraftModel
from localkvflash.backends.accelerators.eagle3 import Eagle3Config, Eagle3DraftModel


# ---------------------------------------------------------------------------
# Minimal Deterministic MLX Target Model (supports KVCache & RotatingKVCache)
# ---------------------------------------------------------------------------

class _TinyAttnLayer(nn.Module):
    def __init__(self, hidden: int = 32, heads: int = 2) -> None:
        super().__init__()
        self.heads = heads
        self.hd = hidden // heads
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)

    def __call__(self, x: mx.array, cache: Any = None) -> mx.array:
        B, L, H = x.shape
        q = self.q(x).reshape(B, L, self.heads, self.hd).transpose(0, 2, 1, 3)
        k = self.k(x).reshape(B, L, self.heads, self.hd).transpose(0, 2, 1, 3)
        v = self.v(x).reshape(B, L, self.heads, self.hd).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        mask = "causal" if L > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd**-0.5, mask=mask)
        return x + self.o(out.transpose(0, 2, 1, 3).reshape(B, L, H))


class _TinyInnerModel(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = [_TinyAttnLayer(hidden=hidden) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(hidden)


class _TinyTargetModel(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.model = _TinyInnerModel(vocab=vocab, hidden=hidden, n_layers=n_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def __call__(self, ids: mx.array, cache: list[Any] | None = None) -> mx.array:
        h = self.model.embed_tokens(ids)
        caches = cache if cache is not None else [None] * len(self.model.layers)
        for layer, c in zip(self.model.layers, caches, strict=True):
            h = layer(h, cache=c)
        return self.lm_head(self.model.norm(h))


def _greedy_reference(model: _TinyTargetModel, prompt: list[int], max_tokens: int, rotating: bool = False) -> list[int]:
    cache = (
        [RotatingKVCache(max_size=8, keep=0) for _ in model.model.layers]
        if rotating
        else [KVCache() for _ in model.model.layers]
    )
    logits = model(mx.array([prompt], dtype=mx.int32), cache=cache)
    tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    out = [tok]
    for _ in range(max_tokens - 1):
        logits = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# 1. SpeculationGovernor & NGramMatcher Tests
# ---------------------------------------------------------------------------

def test_speculation_governor_adaptive_expand_and_cooldown():
    gov = SpeculationGovernor(
        initial_draft_len=4,
        min_draft_len=3,
        max_draft_len=10,
        max_consecutive_misses=3,
        cooldown_tokens=4,
    )
    assert gov.should_speculate()
    # High hit rate expands draft length
    for _ in range(4):
        gov.record(proposed=4, accepted=4)
    assert gov.current_draft_len > 4

    # Consecutive misses trigger cooldown circuit breaker
    gov.record(4, 0)
    gov.record(4, 0)
    gov.record(4, 0)
    assert gov.in_cooldown
    assert gov.current_draft_len == 3
    skipped = [gov.should_speculate() for _ in range(4)]
    assert skipped == [False, False, False, False]
    assert not gov.in_cooldown
    assert gov.should_speculate()


def test_ngram_matcher_o1_propose():
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 3, 4]
    m = NGramMatcher(prompt, ngram_orders=(4, 3, 2))
    # Trailing 3-gram (2, 3, 4) matches earlier occurrence -> proposes [5, 6, 7, 8]
    assert m.propose(4) == [5, 6, 7, 8]
    m.append(5)
    assert m.propose(3) == [6, 7, 8]


# ---------------------------------------------------------------------------
# 2. RotatingKVCache Exact Rollback Past max_size (Gemma 4 SWA Guarantee)
# ---------------------------------------------------------------------------

def test_rotating_kv_cache_exact_rollback_past_max_size():
    mx.random.seed(42)
    max_size = 8
    c_spec = RotatingKVCache(max_size=max_size, keep=0)
    c_ref = RotatingKVCache(max_size=max_size, keep=0)

    # Prefill 10 tokens (> max_size so ring buffer has rotated!)
    k_pre = mx.random.normal((1, 2, 10, 8))
    v_pre = mx.random.normal((1, 2, 10, 8))
    c_spec.update_and_fetch(k_pre, v_pre)
    c_ref.update_and_fetch(k_pre, v_pre)

    # Speculatively append a block of 5 tokens, then accept only 2 (reject 3)
    k_blk = mx.random.normal((1, 2, 5, 8))
    v_blk = mx.random.normal((1, 2, 5, 8))

    snaps = snapshot_rotating_caches([c_spec])
    c_spec.update_and_fetch(k_blk, v_blk)
    rollback_caches([c_spec], committed_len=2, block_len=5, rotating_snaps=snaps)

    # Reference only ingests the 2 committed tokens
    c_ref.update_and_fetch(k_blk[..., :2, :], v_blk[..., :2, :])

    # Next step forward must match bit-for-bit!
    k_next = mx.random.normal((1, 2, 1, 8))
    v_next = mx.random.normal((1, 2, 1, 8))
    ks, vs = c_spec.update_and_fetch(k_next, v_next)
    kr, vr = c_ref.update_and_fetch(k_next, v_next)

    assert c_spec.offset == c_ref.offset == 13
    assert float(mx.max(mx.abs(ks - kr)).item()) == 0.0
    assert float(mx.max(mx.abs(vs - vr)).item()) == 0.0


# ---------------------------------------------------------------------------
# 3. PromptLookupAccelerator Exact Greedy Equivalence (KVCache + RotatingKV)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rotating", [False, True])
def test_prompt_lookup_exact_greedy_equivalence(rotating: bool):
    mx.random.seed(7)
    model = _TinyTargetModel(vocab=32, hidden=32, n_layers=4)
    mx.eval(model.parameters())

    # Prompt containing repeated patterns to trigger N-gram speculative hits
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 2, 3]
    ref = _greedy_reference(model, prompt, max_tokens=16, rotating=rotating)

    cache = (
        [RotatingKVCache(max_size=8, keep=0) for _ in model.model.layers]
        if rotating
        else [KVCache() for _ in model.model.layers]
    )
    logits = model(mx.array([prompt], dtype=mx.int32), cache=cache)
    first_tok = mx.argmax(logits[:, -1, :], axis=-1)[0]

    pld = PromptLookupAccelerator()
    assert pld.can_accelerate(model, cache)
    got = list(
        pld.decode_loop(
            target_model=model,
            target_cache=cache,
            prompt_tokens=prompt,
            first_token=first_tok,
            sample_fn=lambda lg: mx.argmax(lg[:, -1, :], axis=-1)[0],
            max_tokens=16,
            eos_token_ids=set(),
            temperature=0.0,
        )
    )
    assert got == ref


# ---------------------------------------------------------------------------
# 4. DFlash v1 & DFlash 2 Unified Loader + Exact Greedy Equivalence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("is_v2", [False, True])
def test_dflash_v1_and_v2_from_pretrained_and_lossless_greedy(tmp_path: Path, is_v2: bool):
    mx.random.seed(11)
    model = _TinyTargetModel(vocab=32, hidden=32, n_layers=4)
    mx.eval(model.parameters())

    cfg_dict = {
        "architectures": ["DFlash2DraftModel" if is_v2 else "DFlashDraftModel"],
        "hidden_size": 32,
        "vocab_size": 32,
        "num_hidden_layers": 1,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "dflash_config": {
            "block_size": 4,
            "target_layer_ids": [1, 3],
            "mask_token_id": 0,
            **({"conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 8, "selector_top_k": 4} if is_v2 else {}),
        },
    }
    draft_dir = tmp_path / ("dflash2_mini" if is_v2 else "dflash1_mini")
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    dcfg = DFlash2Config.from_dict(cfg_dict)
    draft_m = DFlash2DraftModel(dcfg)
    mx.eval(draft_m.parameters())
    flat = dict(nn.utils.tree_flatten(draft_m.parameters()))
    # Test HuggingFace `model.` prefix normalization for v1 checkpoints!
    if not is_v2:
        flat = {f"model.{k}": v for k, v in flat.items()}
    mx.save_safetensors(str(draft_dir / "model.safetensors"), flat)

    accel = DFlash2Accelerator.from_pretrained(draft_dir, target_model=model)
    assert accel.mode == ("dflash2" if is_v2 else "dflash")

    prompt = [3, 5, 7, 9, 11, 13]
    ref = _greedy_reference(model, prompt, max_tokens=12, rotating=True)

    cache = [RotatingKVCache(max_size=8, keep=0) for _ in model.model.layers]
    from localkvflash.backends.accelerators.dflash2 import forward_target_with_hidden

    logits, init_h, _ = forward_target_with_hidden(model, mx.array([prompt], dtype=mx.int32), cache, [1, 3])
    first_id = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    got = list(
        accel.decode_loop(
            target_model=model,
            target_cache=cache,
            initial_hidden=init_h,
            first_token=first_id,
            sample_fn=lambda lg: mx.argmax(lg[:, -1, :], axis=-1)[0],
            max_tokens=12,
            eos_token_ids=set(),
            temperature=0.0,
        )
    )
    assert got == ref


# ---------------------------------------------------------------------------
# 5. Native MTP Accelerator Exact Greedy Equivalence + Fail-Safe Head Error
# ---------------------------------------------------------------------------

class _TinyMTPHead(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.enorm = nn.RMSNorm(hidden)
        self.hnorm = nn.RMSNorm(hidden)
        self.eh_proj = nn.Linear(hidden * 2, hidden, bias=False)
        self.norm = nn.RMSNorm(hidden)


def test_native_mtp_exact_greedy_and_failsafe():
    mx.random.seed(21)
    model = _TinyTargetModel(vocab=32, hidden=32, n_layers=4)
    model.mtp_layers = [_TinyMTPHead(32), _TinyMTPHead(32)]
    mx.eval(model.parameters())

    mtp = NativeMTPAccelerator.try_attach(model)
    assert mtp is not None and mtp.mode == "mtp"

    prompt = [2, 4, 6, 8, 10]
    ref = _greedy_reference(model, prompt, max_tokens=10)

    cache = [KVCache() for _ in model.model.layers]
    from localkvflash.backends.accelerators.governor import tap_target_layers

    logits, cap, _ = tap_target_layers(model, mx.array([prompt], dtype=mx.int32), cache, [3])
    first_id = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    got = list(
        mtp.decode_loop(
            target_model=model,
            target_cache=cache,
            initial_hidden=cap[3],
            first_token=first_id,
            sample_fn=lambda lg: mx.argmax(lg[:, -1, :], axis=-1)[0],
            max_tokens=10,
            eos_token_ids=set(),
            temperature=0.0,
        )
    )
    assert got == ref


# ---------------------------------------------------------------------------
# 6. EAGLE-3 Accelerator Exact Greedy Equivalence (with d2t vocab mapping)
# ---------------------------------------------------------------------------

def test_eagle3_from_pretrained_and_lossless_greedy(tmp_path: Path):
    mx.random.seed(33)
    model = _TinyTargetModel(vocab=32, hidden=32, n_layers=4)
    mx.eval(model.parameters())

    cfg_dict = {
        "architectures": ["LlamaForCausalLMEagle3"],
        "hidden_size": 32,
        "vocab_size": 32,
        "draft_vocab_size": 16,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "eagle_aux_hidden_state_layer_ids": [0, 1, 3],
        "num_draft_tokens": 3,
    }
    draft_dir = tmp_path / "eagle3_mini"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    ecfg = Eagle3Config.from_dict(cfg_dict, target_num_layers=4)
    draft_m = Eagle3DraftModel(ecfg, concat_input=True)
    mx.eval(draft_m.parameters())
    flat = dict(nn.utils.tree_flatten(draft_m.parameters()))
    mx.save_safetensors(str(draft_dir / "model.safetensors"), flat)

    accel = Eagle3Accelerator.from_pretrained(draft_dir, target_model=model)
    assert accel.mode == "eagle3"

    prompt = [1, 3, 5, 7, 9]
    ref = _greedy_reference(model, prompt, max_tokens=10)

    cache = [KVCache() for _ in model.model.layers]
    from localkvflash.backends.accelerators.governor import tap_target_layers

    logits, cap, _ = tap_target_layers(model, mx.array([prompt], dtype=mx.int32), cache, [0, 1, 3])
    aux_h = mx.concatenate([cap[0], cap[1], cap[3]], axis=-1)
    first_id = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    got = list(
        accel.decode_loop(
            target_model=model,
            target_cache=cache,
            initial_aux_hidden=aux_h,
            first_token=first_id,
            sample_fn=lambda lg: mx.argmax(lg[:, -1, :], axis=-1)[0],
            max_tokens=10,
            eos_token_ids=set(),
            temperature=0.0,
        )
    )
    assert got == ref


# ---------------------------------------------------------------------------
# 7. Load-Fail-Safe Guarantee & Active-Param Ratio Guard
# ---------------------------------------------------------------------------

def test_load_accelerator_failsafe_never_crashes(tmp_path: Path):
    broken = tmp_path / "broken_dflash2"
    broken.mkdir()
    (broken / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"]}), encoding="utf-8")
    # Missing .safetensors -> MUST NOT raise; must fall back cleanly to PromptLookupAccelerator!
    acc = load_accelerator(broken)
    assert isinstance(acc, PromptLookupAccelerator)


def test_matcher_active_param_guard_prevents_slow_dense_draft_on_moe(tmp_path: Path):
    target_30b_a3b = tmp_path / "Qwen3-30B-A3B-MLX-4bit"
    target_30b_a3b.mkdir()
    (target_30b_a3b / "config.json").write_text(
        json.dumps({"vocab_size": 151936, "hidden_size": 2048, "num_hidden_layers": 48}),
        encoding="utf-8",
    )

    dense_4b = tmp_path / "Qwen3-4B-MLX-4bit"
    dense_4b.mkdir()
    (dense_4b / "config.json").write_text(
        json.dumps({"vocab_size": 151936, "hidden_size": 2560, "num_hidden_layers": 36}),
        encoding="utf-8",
    )

    # 4B dense > 0.25 * 3B active -> MUST NOT auto-pair (would slow down MoE!)
    plan_with_4b = build_accelerator_plan(
        target_30b_a3b,
        local_models=[{"path": str(target_30b_a3b)}, {"path": str(dense_4b)}],
        extra_dirs=[tmp_path],
    )
    assert plan_with_4b.selected_kind == "prompt_lookup+async_eval"

    # Tiny 0.6B <= 0.25 * 3B active -> SHOULD auto-pair cleanly!
    tiny_06b = tmp_path / "Qwen3-0.6B-MLX-4bit"
    tiny_06b.mkdir()
    (tiny_06b / "config.json").write_text(
        json.dumps({"vocab_size": 151936, "hidden_size": 1024, "num_hidden_layers": 28}),
        encoding="utf-8",
    )
    plan_with_06b = build_accelerator_plan(
        target_30b_a3b,
        local_models=[{"path": str(target_30b_a3b)}, {"path": str(dense_4b)}, {"path": str(tiny_06b)}],
        extra_dirs=[tmp_path],
    )
    assert plan_with_06b.selected_kind == "standard"
    assert plan_with_06b.selected_draft_name == "Qwen3-0.6B-MLX-4bit"


# ---------------------------------------------------------------------------
# 8. HTTP Telemetry Headers & /lkvf/accelerators Endpoint
# ---------------------------------------------------------------------------

def test_api_telemetry_headers_and_accelerators_endpoint(tmp_path: Path):
    import importlib.util

    from localkvflash.config import LFConfig
    from localkvflash.server.api import create_app

    spec = importlib.util.spec_from_file_location("test_api_mod", Path(__file__).parent / "test_api.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    be = mod._DummyBackend(cfg)
    app = create_app(be, cfg, enable_webui=False)
    client = TestClient(app)

    r = client.post(
        "/v1/chat/completions",
        json={"model": "stub", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8},
    )
    assert r.status_code == 200
    assert "X-LKVF-Accelerator" in r.headers
    assert "X-LKVF-Accept-Len" in r.headers
    assert "X-LKVF-Restore-Source" in r.headers
    assert "X-LKVF-Decode-TPS" in r.headers
    body = r.json()
    assert "accelerator" in body["lkvf"]

    r_acc = client.get("/lkvf/accelerators")
    assert r_acc.status_code == 200
    assert "active" in r_acc.json()
    assert "models" in r_acc.json()

    # Verify accelerator toggle API (default ON -> OFF -> ON)
    st0 = client.get("/lkvf/status").json()
    assert st0["accelerator_enabled"] is True

    t_off = client.post("/lkvf/accelerator/toggle", json={"enabled": False})
    assert t_off.status_code == 200
    assert t_off.json()["enabled"] is False
    assert client.get("/lkvf/status").json()["accelerator_enabled"] is False

    t_on = client.post("/lkvf/accelerator/toggle", json={"enabled": True})
    assert t_on.status_code == 200
    assert t_on.json()["enabled"] is True
    assert client.get("/lkvf/status").json()["accelerator_enabled"] is True

    # Verify WebUI renders topbar toggle, Settings switch + ? help button, and GitHub OSS list
    app_ui = create_app(be, cfg, enable_webui=True)
    html = TestClient(app_ui).get("/").text
    assert 'id="btn-accel-toggle"' in html
    assert 'id="cfg-accel-switch"' in html
    assert 'id="btn-accel-help"' in html
    assert 'id="accel-info-modal"' in html
    assert 'id="btn-clear-logs"' in html
    assert "https://github.com/z-lab/dflash" in html
    assert "https://github.com/SafeAILab/EAGLE" in html

    # Verify DELETE /lkvf/events clears all logs
    assert len(client.get("/lkvf/events").json()) >= 1
    r_clr = client.delete("/lkvf/events")
    assert r_clr.status_code == 200
    assert r_clr.json()["cleared"] >= 1
    assert client.get("/lkvf/events").json() == []

    # Verify new quad-telemetry HTTP headers & payload fields
    assert "X-LKVF-Tokens-Per-Cycle" in r.headers
    assert "X-LKVF-Accept-Rate" in r.headers
    assert "X-LKVF-Draft-Precision" in r.headers
    assert "tokens_per_cycle" in body["lkvf"]
    assert "accept_rate" in body["lkvf"]
    assert "draft_precision" in body["lkvf"]
    assert "circuit_breaks" in body["lkvf"]


# ---------------------------------------------------------------------------
# 9. Suite A Release Qualification Tests (Precision Guard, Cost-Aware Governor,
#    Non-Greedy Leviathan Sampling, Multi-Step MTP KV, Sliding Window, ProfileStore)
# ---------------------------------------------------------------------------

def test_draft_precision_guard_prefers_bf16_and_mtp_over_4bit(tmp_path: Path):
    from localkvflash.backends.accelerators import detect_draft_precision

    target = tmp_path / "Qwen4-35B-A3B-oQ4e-mtp"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": 99123,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )
    (target / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.eh_proj.weight": "model-00001.safetensors"}}),
        encoding="utf-8",
    )

    # Create a 4-bit quantized DFlash2 draft
    d4 = tmp_path / "Qwen4-35B-A3B-DFlash2-4bit"
    d4.mkdir()
    d4_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "vocab_size": 99123,
        "hidden_size": 2048,
        "quantization": {"bits": 4, "group_size": 64},
        "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35]},
    }
    (d4 / "config.json").write_text(json.dumps(d4_cfg), encoding="utf-8")
    mx.save_safetensors(str(d4 / "model.safetensors"), {"dummy": mx.zeros((2, 2), dtype=mx.uint32)})

    p4 = detect_draft_precision(d4)
    assert p4.precision == "q4" and p4.bits == 4 and p4.is_quantized and p4.warning

    # With ONLY 4-bit DFlash2 + built-in Native MTP -> Native MTP MUST beat 4-bit DFlash2!
    plan_mtp = build_accelerator_plan(target, extra_dirs=[tmp_path])
    assert plan_mtp.selected_kind == "mtp"
    assert plan_mtp.selected_draft_precision == "native"
    assert plan_mtp.precision_warning  # Demoted 4-bit warning surfaced

    # Now add a BF16 DFlash2 draft -> BF16 DFlash2 MUST beat both Native MTP and 4-bit DFlash2!
    d16 = tmp_path / "Qwen4-35B-A3B-DFlash2-BF16"
    d16.mkdir()
    d16_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "vocab_size": 99123,
        "hidden_size": 2048,
        "torch_dtype": "bfloat16",
        "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35]},
    }
    (d16 / "config.json").write_text(json.dumps(d16_cfg), encoding="utf-8")
    mx.save_safetensors(str(d16 / "model.safetensors"), {"dummy": mx.zeros((2, 2), dtype=mx.bfloat16)})

    p16 = detect_draft_precision(d16)
    assert p16.precision == "bf16" and p16.bits == 16 and not p16.is_quantized and not p16.warning

    plan_bf16 = build_accelerator_plan(target, extra_dirs=[tmp_path])
    assert plan_bf16.selected_kind == "dflash2"
    assert plan_bf16.selected_draft_precision == "bf16"
    assert "BF16" in (plan_bf16.selected_draft_name or "")


def test_cost_aware_governor_protects_deep_draft_and_trips_on_negative_tps():
    # Baseline vanilla = 25 ms/tok (40 tok/s)
    gov = SpeculationGovernor(
        initial_draft_len=7,
        min_draft_len=3,
        max_draft_len=7,
        cooldown_tokens=16,
        max_cooldown_tokens=64,
        min_throughput_ratio=0.98,
        throughput_window=5,
    )
    gov.record_baseline_step(0.025)
    gov.record_baseline_step(0.025)
    assert gov.has_baseline
    assert abs(gov.baseline_tps - 40.0) < 0.5

    # Case 1: Deep block-8 drafter with ONLY 35% accept (~2.5 accepted -> 3.5 tok/cycle)
    # in 55 ms/cycle = 63.6 tok/s (1.59x baseline!) -> MUST NOT shrink or circuit-break!
    for _ in range(6):
        gov.record(proposed=7, accepted=2, step_seconds=0.055)  # 3/0.055 = 54.5 tok/s > 40
    assert gov.current_draft_len == 7
    assert gov.circuit_breaks == 0
    assert not gov.in_cooldown

    # Case 2: Story / 4-bit collapse: 2 tok/cycle in 58 ms/cycle = 34.5 tok/s (< 40 tok/s!)
    # Governor MUST first shrink current_draft_len (7 -> 5 -> 3) and then trip circuit breaker!
    for _ in range(5):
        gov.record(proposed=7, accepted=1, step_seconds=0.058)  # 34.5 tok/s < 39.2
    assert gov.current_draft_len == 5
    for _ in range(5):
        gov.record(proposed=5, accepted=1, step_seconds=0.054)
    assert gov.current_draft_len == 3
    for _ in range(5):
        gov.record(proposed=3, accepted=1, step_seconds=0.054)  # 37 tok/s < 39.2
    assert gov.circuit_breaks == 1
    assert gov.in_cooldown


def test_vectorized_leviathan_rejection_sampling_lossless_temp07(tmp_path: Path):
    from localkvflash.backends.accelerators import verify_and_accept_block
    from localkvflash.backends.accelerators.dflash2 import forward_target_with_hidden

    # 1. Exact distribution test: when draft_probs == target_probs, Leviathan accepts 100% of drafts!
    mx.random.seed(99)
    logits = mx.array([[[2.0, 1.0, 0.5, 0.1], [0.2, 2.5, 0.4, 0.1], [0.1, 0.3, 3.0, 0.2], [1.5, 1.2, 0.3, 0.1]]])
    from localkvflash.backends.accelerators.engine import _apply_top_p_probs

    q = _apply_top_p_probs(logits[0, :3], temperature=0.7, top_p=0.95)
    draft_toks = [0, 1, 2]
    acc, bonus = verify_and_accept_block(
        target_logits=logits,
        draft_tokens=draft_toks,
        temperature=0.7,
        top_p=0.95,
        draft_probs=q,
    )
    assert acc == 3
    assert 0 <= bonus < 4

    # 2. End-to-end non-greedy temp=0.7 DFlash2 run verifies KV cache offset alignment & quad telemetry
    mx.random.seed(123)
    model = _TinyTargetModel(vocab=32, hidden=32, n_layers=4)
    mx.eval(model.parameters())
    cfg_dict = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 32,
        "vocab_size": 32,
        "num_hidden_layers": 1,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "sliding_window": 4,  # Also exercises RotatingKVCache draft window past max_size!
        "torch_dtype": "bfloat16",
        "dflash_config": {
            "block_size": 4,
            "target_layer_ids": [1, 3],
            "mask_token_id": 0,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 8,
            "selector_top_k": 4,
        },
    }
    ddir = tmp_path / "dflash2_t07"
    ddir.mkdir()
    (ddir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    dcfg = DFlash2Config.from_dict(cfg_dict)
    dm = DFlash2DraftModel(dcfg)
    mx.eval(dm.parameters())
    mx.save_safetensors(str(ddir / "model.safetensors"), dict(nn.utils.tree_flatten(dm.parameters())))

    accel = DFlash2Accelerator.from_pretrained(ddir, target_model=model)
    assert accel.draft_precision in ("bf16", "fp32")
    cache = [KVCache() for _ in model.model.layers]
    prompt = [1, 2, 3, 4, 5, 6]
    lg, init_h, _ = forward_target_with_hidden(model, mx.array([prompt], dtype=mx.int32), cache, [1, 3])
    first_id = int(mx.argmax(lg[:, -1, :], axis=-1).item())

    out = list(
        accel.decode_loop(
            target_model=model,
            target_cache=cache,
            initial_hidden=init_h,
            first_token=first_id,
            sample_fn=lambda x: mx.argmax(x[:, -1, :], axis=-1)[0],
            max_tokens=16,
            eos_token_ids=set(),
            temperature=0.7,
            top_p=0.95,
        )
    )
    assert len(out) == 16
    # Cache offset must stay strictly <= len(prompt) + len(out) and aligned to committed tokens
    assert cache[0].offset in (len(prompt) + len(out) - 1, len(prompt) + len(out))
    st = accel.status()
    for key in ("draft_precision", "tokens_per_cycle", "accept_rate", "stage_ms", "circuit_breaks"):
        assert key in st


def test_native_mtp_multistep_recursive_with_kv_cache():
    class _CachedMTPHead(nn.Module):
        def __init__(self, hidden: int = 32) -> None:
            super().__init__()
            self.enorm = nn.RMSNorm(hidden)
            self.hnorm = nn.RMSNorm(hidden)
            self.eh_proj = nn.Linear(hidden * 2, hidden, bias=False)
            self.transformer_layer = _TinyAttnLayer(hidden=hidden)
            self.norm = nn.RMSNorm(hidden)

        # Wrap transformer_layer call signature (mask=None, cache=...) cleanly
        def __call__(self, x: mx.array, cache: Any = None) -> mx.array:
            return self.transformer_layer(x, cache=cache)

    class _MaskCompatLayer(nn.Module):
        def __init__(self, hidden: int = 32) -> None:
            super().__init__()
            self.inner = _TinyAttnLayer(hidden=hidden)

        def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
            return self.inner(x, cache=cache)

    mx.random.seed(55)
    model = _TinyTargetModel(vocab=32, hidden=32, n_layers=4)
    head = _CachedMTPHead(32)
    head.transformer_layer = _MaskCompatLayer(32)
    # Single shared MTP head (like Qwen4/Qwen3.5) -> must recursively draft k>1 with KV cache!
    model.mtp_layers = [head]
    mx.eval(model.parameters())

    mtp = NativeMTPAccelerator.try_attach(model)
    assert mtp is not None
    assert mtp.max_draft_tokens >= 3
    assert mtp.draft_precision == "native"

    prompt = [2, 3, 5, 7, 11, 13]
    ref = _greedy_reference(model, prompt, max_tokens=14)
    cache = [KVCache() for _ in model.model.layers]
    from localkvflash.backends.accelerators.governor import tap_target_layers

    lg, cap, _ = tap_target_layers(model, mx.array([prompt], dtype=mx.int32), cache, [3])
    first_id = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    got = list(
        mtp.decode_loop(
            target_model=model,
            target_cache=cache,
            initial_hidden=cap[3],
            first_token=first_id,
            sample_fn=lambda x: mx.argmax(x[:, -1, :], axis=-1)[0],
            max_tokens=14,
            eos_token_ids=set(),
            temperature=0.0,
        )
    )
    assert got == ref
    assert mtp.status()["draft_precision"] == "native"


def test_accel_profile_store_roundtrip(tmp_path: Path):
    from localkvflash.backends.accelerators import AccelProfileStore

    store = AccelProfileStore(tmp_path / "accel_profile.json")
    target = tmp_path / "dummy_model"
    target.mkdir()
    assert store.get(target) is None
    store.save_winner(
        target,
        {
            "selected_kind": "dflash2",
            "selected_draft_path": str(tmp_path / "draft_bf16"),
            "draft_precision": "bf16",
            "mean_tps": 155.4,
        },
    )
    loaded = store.get(target)
    assert loaded is not None
    assert loaded["selected_kind"] == "dflash2"
    assert loaded["mean_tps"] == 155.4
