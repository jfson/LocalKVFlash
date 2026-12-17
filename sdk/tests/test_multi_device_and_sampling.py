"""Suite E Multi-Device Qualification Tests (16 GB -> 128 GB+, Clean Venv, Sampling, Tokenizer).

Covers every regression and multi-hardware scenario documented in docs/RELEASE-TEST-PLAN.md Suite E:
  - E1: Hardware-adaptive ExecutionPlanner across 16 / 24 / 32 / 48 / 64 / 128 GB+ devices + pure-RAM override
  - E2: Bit-exact CPU NumPy n-gram hash vs MLX GPU n-gram hash (zero Layer-1 mx.eval barrier)
  - E3: Pre-flight dependency diagnostics for clean PyPI installs (qwen4_exp, tiktoken, xgrammar)
  - E4: generation_config.json inheritance + unified exact top_k / top_p / min_p sampling & Leviathan verification
  - E5: Borrowed-tiktoken TokenizerAdapter chat_template discovery (zero `user:/assistant:` marker leak)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from localkvflash.backends.model_loader import (
    diagnose_model_dependencies,
    encode_messages_with_template,
    ensure_tokenizer_chat_template,
    needs_unified_selective_loader,
)
from localkvflash.config import GIB, LFConfig, set_config_key
from localkvflash.core.execution_planner import plan_model_execution
from localkvflash.core.sampling import (
    SamplingParams,
    load_model_default_sampling,
    resolve_sampling_params,
)


# ---------------------------------------------------------------------------
# E1: Multi-Device Hardware-Adaptive Execution Planner (16 GB -> 128 GB+)
# ---------------------------------------------------------------------------


def test_e1_execution_planner_multi_device_tiers():
    """Verify automatic RAM vs Page-Cache vs F_NOCACHE selection across 16..128 GB devices."""
    cfg = LFConfig()
    assert cfg.memory.offload_cold_tables == "auto"
    assert cfg.ssd.cold_table_direct_io == "auto"

    model_bytes = 34 * GIB  # Qwen4-35B-A3B total weights
    cold_bytes = 12 * GIB   # Qwen4 11.92 GiB PLE table

    # 1. 16 GB / 32 GB / 48 GB Macs -> auto offload with F_NOCACHE direct I/O
    for total_gb, avail_gb, expected_tier in (
        (16, 10, "16GB"),
        (32, 24, "32GB"),
        (48, 32, "48GB"),
    ):
        plan = plan_model_execution(
            config=cfg,
            total_ram_bytes=total_gb * GIB,
            available_ram_bytes=avail_gb * GIB,
            model_weight_bytes=model_bytes,
            cold_table_bytes=cold_bytes,
        )
        assert plan.device_tier == expected_tier
        assert plan.offload_cold_tables is True
        assert plan.cold_table_direct_io is True
        assert plan.cold_table_mode == "direct_io"

    # 2. 128 GB M5 Max with 96 GiB free -> auto pure-RAM residency (zero SSD I/O tax!)
    plan_128 = plan_model_execution(
        config=cfg,
        total_ram_bytes=128 * GIB,
        available_ram_bytes=96 * GIB,
        model_weight_bytes=model_bytes,
        cold_table_bytes=cold_bytes,
    )
    assert plan_128.device_tier == "128GB+"
    assert plan_128.offload_cold_tables is False
    assert plan_128.cold_table_mode == "ram"

    # 3. 128 GB M5 Max with explicit offload=true -> auto page-cached streaming (+86% DFlash2)
    cfg_forced_offload = LFConfig()
    set_config_key(cfg_forced_offload, "memory.offload_cold_tables", "true")
    assert cfg_forced_offload.memory.offload_cold_tables is True
    plan_128_off = plan_model_execution(
        config=cfg_forced_offload,
        total_ram_bytes=128 * GIB,
        available_ram_bytes=96 * GIB,
        model_weight_bytes=model_bytes,
        cold_table_bytes=cold_bytes,
    )
    assert plan_128_off.offload_cold_tables is True
    assert plan_128_off.cold_table_direct_io is False
    assert plan_128_off.cold_table_mode == "mmap_cached"

    # 4. Explicit offload_cold_tables=false on 48 GB -> pure RAM override respected
    cfg_ram = LFConfig()
    set_config_key(cfg_ram, "memory.offload_cold_tables", "false")
    assert cfg_ram.memory.offload_cold_tables is False
    plan_ram = plan_model_execution(
        config=cfg_ram,
        total_ram_bytes=48 * GIB,
        available_ram_bytes=36 * GIB,
        model_weight_bytes=model_bytes,
        cold_table_bytes=cold_bytes,
    )
    assert plan_ram.offload_cold_tables is False
    assert plan_ram.cold_table_mode == "ram"

    # 5. Explicit ssd.direct_io=false on 48 GB with offload -> page-cached streaming respected
    cfg_pc = LFConfig()
    set_config_key(cfg_pc, "ssd.direct_io", "false")
    plan_pc = plan_model_execution(
        config=cfg_pc,
        total_ram_bytes=48 * GIB,
        available_ram_bytes=32 * GIB,
        model_weight_bytes=model_bytes,
        cold_table_bytes=cold_bytes,
    )
    assert plan_pc.offload_cold_tables is True
    assert plan_pc.cold_table_direct_io is False
    assert plan_pc.cold_table_mode == "mmap_cached"


def test_e1_pure_ram_qwen4_still_routes_through_unified_weight_sanitizer():
    """Setting offload_cold_tables=false must STILL route Qwen4 weight_scale checkpoints through unified loader."""
    wm = {
        "model.embed_tokens.weight": "model-00001-of-00006.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": "model-00002-of-00006.safetensors",
    }
    assert needs_unified_selective_loader(wm, offload_cold_tables=False, has_cold_tables=True) is True
    # Plain standard model without weight_scale or cold tables uses fast universal loader
    wm_plain = {"model.embed_tokens.weight": "model-00001-of-00002.safetensors"}
    assert needs_unified_selective_loader(wm_plain, offload_cold_tables=False, has_cold_tables=False) is False


def test_e1_estimate_checkpoint_sizes_reads_real_safetensors_headers(tmp_path: Path):
    """estimate_checkpoint_sizes must parse string prefixes from detect_offloadable_cold_tables."""
    import struct
    from localkvflash.backends.model_loader import estimate_checkpoint_sizes

    def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[int, int]]) -> None:
        hdr = {k: {"dtype": "U32", "shape": [1], "data_offsets": [lo, hi]} for k, (lo, hi) in tensors.items()}
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        max_end = max((hi for _, hi in tensors.values()), default=0)
        with path.open("wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            f.truncate(8 + len(hdr_bytes) + min(max_end, 16))

    sf_main = tmp_path / "model-00001-of-00002.safetensors"
    sf_ple = tmp_path / "model-00002-of-00002.safetensors"
    ple_bytes = 600 * 1024 * 1024  # 600 MiB (> 512 MiB threshold)
    _write_fake_safetensors(sf_main, {"model.embed_tokens.weight": (0, 1024)})
    _write_fake_safetensors(
        sf_ple,
        {"model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": (0, ple_bytes)},
    )
    wm = {
        "model.embed_tokens.weight": sf_main.name,
        "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": sf_ple.name,
    }
    total_b, cold_b, detected = estimate_checkpoint_sizes(tmp_path, wm)
    assert total_b > 0
    assert cold_b == ple_bytes
    assert detected["sharded"] == ["model.layers.1.ple.ple_embedding.ngram_embedding."]


# ---------------------------------------------------------------------------
# E3: Clean PyPI Environment Pre-Flight Dependency Diagnostics
# ---------------------------------------------------------------------------


def test_e3_dependency_diagnostics_catches_missing_qwen4_exp_and_tiktoken(tmp_path: Path, monkeypatch):
    """Missing qwen4_exp / tiktoken (without tokenizer.json) / runtime xgrammar must give exact pip fixes."""
    from localkvflash.backends.model_loader import format_missing_dependency_error

    model_dir = tmp_path / "Qwen4-35B-A3B-oQ4e-mtp"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    (model_dir / "tiktoken.model").write_text("dummy", encoding="utf-8")

    # Simulate clean PyPI venv: mlx-lm 0.32.2 (no qwen4_exp), no tiktoken, no tokenizer.json
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    diag = diagnose_model_dependencies(model_dir, available_mlx_models={"qwen3", "qwen3_moe", "llama"})
    assert diag.ok is False
    assert diag.model_type == "qwen4_moe"
    assert len(diag.missing_items) == 2
    assert "git+https://github.com/ml-explore/mlx-lm.git" in diag.fix_command
    assert "tiktoken" in diag.fix_command

    # Repo that ALSO ships HuggingFace tokenizer.json + has qwen4_exp must NOT false-block
    # when tiktoken/xgrammar are absent (e.g. Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX).
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    diag_hf = diagnose_model_dependencies(model_dir, available_mlx_models={"qwen4_exp", "qwen3"})
    assert diag_hf.ok is True
    assert diag_hf.missing_items == ()

    # Runtime ModuleNotFoundError (e.g. xgrammar imported by newer mlx-lm qwen4_exp) gets wrapped cleanly
    err = format_missing_dependency_error(model_dir, ModuleNotFoundError("No module named 'xgrammar'", name="xgrammar"))
    assert err is not None
    assert "Fix: pip install -U xgrammar" in str(err)


# ---------------------------------------------------------------------------
# E4: generation_config.json Inheritance & Exact Sampling / Leviathan Verification
# ---------------------------------------------------------------------------


def test_e4_generation_config_inheritance_and_sampling_overrides(tmp_path: Path):
    """Models with generation_config.json inherit temp/top_p/top_k unless explicitly overridden."""
    model_dir = tmp_path / "Qwen4"
    model_dir.mkdir()
    (model_dir / "generation_config.json").write_text(
        json.dumps({"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}),
        encoding="utf-8",
    )
    defaults = load_model_default_sampling(model_dir)
    assert defaults == SamplingParams(temperature=1.0, top_p=0.95, top_k=20)

    # Omitting request params inherits Qwen4 defaults
    inherited = resolve_sampling_params(defaults)
    assert inherited.temperature == 1.0 and inherited.top_p == 0.95 and inherited.top_k == 20

    # Explicit greedy override (temperature=0.0) is honored
    greedy = resolve_sampling_params(defaults, temperature=0.0)
    assert greedy.temperature == 0.0 and greedy.top_k == 20

    # do_sample=false yields greedy default
    d2 = tmp_path / "GreedyModel"
    d2.mkdir()
    (d2 / "generation_config.json").write_text(
        json.dumps({"do_sample": False, "temperature": 0.8}), encoding="utf-8"
    )
    assert load_model_default_sampling(d2).temperature == 0.0


def test_e4_exact_top_k_top_p_zero_masking_and_leviathan_consistency():
    """Filtered-out tokens must have strictly 0.0 probability and never be sampled by vanilla or Leviathan."""
    mx = pytest.importorskip("mlx.core")
    from localkvflash.backends.accelerators.engine import verify_and_accept_block
    from localkvflash.core.sampling import (
        logits_to_probs_mx,
        probs_to_safe_logprobs_mx,
        sample_next_token_mx,
    )

    # Construct 100-vocab logits where top-5 tokens have strong weight and 95 tail tokens are tied
    logits_np = np.full((1, 100), -2.0, dtype=np.float32)
    logits_np[0, [3, 7, 11, 19, 25]] = [5.0, 4.5, 4.0, 3.5, 3.0]
    logits = mx.array(logits_np)

    probs = logits_to_probs_mx(logits, temperature=1.0, top_p=0.95, top_k=5)
    probs_np = np.asarray(probs)[0]
    # Strictly zero probability outside top-5 (zero tie over-inclusion!)
    allowed = {3, 7, 11, 19, 25}
    for idx in range(100):
        if idx not in allowed:
            assert probs_np[idx] == 0.0
    assert abs(float(probs_np.sum()) - 1.0) < 1e-5

    # Log-probs for zero entries are strictly -1e9 (not -27.6)
    lp_np = np.asarray(probs_to_safe_logprobs_mx(probs))[0]
    assert lp_np[0] <= -1e8

    # Vanilla sampling and Leviathan verification with top_k=5 NEVER emit any token outside `allowed`
    block_logits = mx.broadcast_to(logits[:, None, :], (1, 4, 100))
    draft_probs = mx.broadcast_to(probs, (3, 100))
    mx.random.seed(123)
    for _ in range(30):
        tok = int(sample_next_token_mx(logits, temperature=1.0, top_p=0.95, top_k=5).item())
        assert tok in allowed
        acc, bonus = verify_and_accept_block(
            target_logits=block_logits,
            draft_tokens=[3, 7, 11],
            temperature=1.0,
            top_p=0.95,
            top_k=5,
            draft_probs=draft_probs,
        )
        assert 0 <= acc <= 3
        assert bonus in allowed


# ---------------------------------------------------------------------------
# E5: Borrowed-tiktoken TokenizerAdapter (zero `user:/assistant:` fallback leak)
# ---------------------------------------------------------------------------


def test_e5_borrowed_tiktoken_tokenizer_uses_jinja_template_without_marker_leak(tmp_path: Path):
    """When TokenizerWrapper.chat_template is None, adapter must discover chat_template.jinja or _tokenizer."""
    model_dir = tmp_path / "Qwen4-tiktoken"
    model_dir.mkdir()
    tmpl = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    (model_dir / "chat_template.jinja").write_text(tmpl, encoding="utf-8")

    class _InnerTok:
        chat_template = None

    class _BorrowedWrapper:
        def __init__(self) -> None:
            self._tokenizer = _InnerTok()
            self.chat_template = None
            self.last_rendered: str = ""

        def encode(self, text: str) -> list[int]:
            self.last_rendered = text
            return [ord(c) for c in text]

        def apply_chat_template(
            self, messages: list[dict[str, Any]], tokenize: bool = True, add_generation_prompt: bool = True, **kwargs: Any
        ) -> list[int]:
            # Mimic transformers rendering using attached chat_template
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            t = self.chat_template or self._tokenizer.chat_template
            assert t is not None
            rendered = ImmutableSandboxedEnvironment().from_string(t).render(
                messages=messages, add_generation_prompt=add_generation_prompt
            )
            return self.encode(rendered)

    tok = _BorrowedWrapper()
    discovered = ensure_tokenizer_chat_template(tok, model_dir=model_dir)
    assert discovered is not None
    assert tok.chat_template is not None

    ids = encode_messages_with_template(
        tok,
        [{"role": "user", "content": "Say SMOKE-OK"}],
        add_generation_prompt=True,
        model_dir=model_dir,
    )
    assert len(ids) > 0
    assert "<|im_start|>user\nSay SMOKE-OK<|im_end|>" in tok.last_rendered
    assert tok.last_rendered.endswith("<|im_start|>assistant\n")
    # Must NEVER fall back to plain-text `user: ... assistant:` format!
    assert "user: Say SMOKE-OK" not in tok.last_rendered


# ---------------------------------------------------------------------------
# E2: Bit-Exact CPU NumPy N-gram Hash vs MLX GPU N-gram Hash
# ---------------------------------------------------------------------------


def test_e2_cpu_ngram_hash_bit_exact_with_mlx_gpu():
    """CPU NumPy PLE n-gram hashing must match MLX GPU int64 hashing with 0 bit difference."""
    mx = pytest.importorskip("mlx.core")
    n, heads_per_ngram, eos = 4, 2, 248046
    mults = np.array([104729, 224737, 350377, 479909], dtype=np.int64)
    sizes = np.array([100003, 100019, 100043, 100049, 100057, 100069], dtype=np.int64)

    def _gpu_ref(ids_arr: np.ndarray, prev_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        history = mx.concatenate([mx.array(prev_arr, dtype=mx.int64), mx.array(ids_arr, dtype=mx.int64)], axis=1)
        new = history.shape[1] - (n - 1)
        toks = [history[:, n - 1 :], history[:, n - 2 : n - 2 + new]]
        for s in range(2, n):
            older = history[:, n - 1 - s : n - 1 - s + new]
            toks.append(mx.where(toks[-1] == eos, eos, older))
        mults_mx = mx.array(mults, dtype=mx.int64)
        sizes_mx = mx.array(sizes, dtype=mx.int64)
        mixed = toks[0] * mults_mx[0]
        rows_l = []
        for s in range(1, n):
            mixed = mx.bitwise_xor(mixed, toks[s] * mults_mx[s])
            lo = (s - 1) * heads_per_ngram
            rows_l.append(mixed[..., None] % sizes_mx[lo : lo + heads_per_ngram])
        rows = mx.concatenate(rows_l, axis=-1)
        mx.eval(rows)
        return np.asarray(rows, dtype=np.int64), np.asarray(history[:, -(n - 1) :], dtype=np.int64)

    def _cpu_fast(ids_arr: np.ndarray, prev_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        history_np = np.concatenate([prev_arr, ids_arr], axis=1)
        new = history_np.shape[1] - (n - 1)
        toks = [history_np[:, n - 1 :], history_np[:, n - 2 : n - 2 + new]]
        for s in range(2, n):
            older = history_np[:, n - 1 - s : n - 1 - s + new]
            toks.append(np.where(toks[-1] == eos, eos, older))
        mixed = toks[0] * mults[0]
        rows_l = []
        for s in range(1, n):
            mixed = np.bitwise_xor(mixed, toks[s] * mults[s])
            lo = (s - 1) * heads_per_ngram
            rows_l.append(mixed[..., None] % sizes[lo : lo + heads_per_ngram])
        return np.concatenate(rows_l, axis=-1), history_np[:, -(n - 1) :]

    # Test both prefill chunk (including EOS reset mid-sequence!) and single-token decode steps
    prev_g = np.full((1, n - 1), eos, dtype=np.int64)
    prev_c = prev_g.copy()
    for step_ids in (
        np.array([[10, 200, eos, 42, 99999, 123456, 7]], dtype=np.int64),
        np.array([[8888]], dtype=np.int64),
        np.array([[eos]], dtype=np.int64),
        np.array([[248000]], dtype=np.int64),
    ):
        rg, prev_g = _gpu_ref(step_ids, prev_g)
        rc, prev_c = _cpu_fast(step_ids, prev_c)
        assert np.array_equal(rg, rc)
        assert np.array_equal(prev_g, prev_c)


# ---------------------------------------------------------------------------
# E6: Universal Standalone MoE MTP Loader (Standard Concat + Hyper-Connection)
# ---------------------------------------------------------------------------


def test_e6_universal_moe_mtp_detection_canonicalization_and_cache_trim(tmp_path: Path):
    """Universal mtp_loader must classify & handle DeepSeek/GLM, Qwen3.5, and Hyper-Connection MoE MTP heads."""
    from localkvflash.backends.accelerators.mtp import (
        NativeMTPAccelerator,
        _snapshot_cache_offsets,
        _trim_cache_to_target,
    )
    from localkvflash.backends.accelerators.mtp_loader import (
        _canonicalize_standard_concat_keys,
        detect_standalone_mtp_spec,
        has_standalone_mtp_weights,
    )

    # 1. Paradigm B: Hyper-Connection multi-stream MTP (e.g. Qwen4 & future HC MoEs)
    d_hc = tmp_path / "moe_hc_mtp"
    d_hc.mkdir()
    (d_hc / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": "s1.safetensors",
                    "mtp.fc_hidden.weight": "s4.safetensors",
                    "mtp.fc_embedding.weight": "s4.safetensors",
                    "mtp.hyper_connection_mixer.hc_norm.weight": "s4.safetensors",
                    "mtp.layers.0.self_attn.q_proj.weight": "s4.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    spec_hc = detect_standalone_mtp_spec(d_hc)
    assert spec_hc is not None
    assert spec_hc.paradigm == "hyper_connection"
    assert spec_hc.prefixes == ("mtp.",)
    assert spec_hc.fold_zero_centered_norms is True

    # 2. Paradigm A1: Standard Concat MTP — Qwen3.5 / Qwen3-Next layout (`mtp.fc.*` + `mtp.pre_fc_norm_*`)
    d_q35 = tmp_path / "moe_qwen35_mtp"
    d_q35.mkdir()
    (d_q35 / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "mtp.pre_fc_norm_embedding.weight": "s5.safetensors",
                    "mtp.pre_fc_norm_hidden.weight": "s5.safetensors",
                    "mtp.fc.weight": "s5.safetensors",
                    "mtp.layers.0.self_attn.q_proj.weight": "s5.safetensors",
                    "mtp.norm.weight": "s5.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    spec_q35 = detect_standalone_mtp_spec(d_q35)
    assert spec_q35 is not None
    assert spec_q35.paradigm == "standard_concat"
    canon_q35, _ = _canonicalize_standard_concat_keys(
        {
            "pre_fc_norm_embedding.weight": 1,
            "pre_fc_norm_hidden.weight": 2,
            "fc.weight": 3,
            "layers.0.self_attn.q_proj.weight": 4,
            "norm.weight": 5,
        }
    )
    assert set(canon_q35.keys()) == {
        "enorm.weight",
        "hnorm.weight",
        "eh_proj.weight",
        "layers.0.self_attn.q_proj.weight",
        "norm.weight",
    }

    # 3. Paradigm A2: Standard Concat MTP — DeepSeek V3 / V3.2 / GLM-4.7 / 5 extra-layer layout
    d_ds = tmp_path / "moe_deepseek_mtp"
    d_ds.mkdir()
    (d_ds / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.60.self_attn.q_a_proj.weight": "s10.safetensors",
                    "model.layers.61.enorm.weight": "s11.safetensors",
                    "model.layers.61.hnorm.weight": "s11.safetensors",
                    "model.layers.61.eh_proj.weight": "s11.safetensors",
                    "model.layers.61.shared_head.norm.weight": "s11.safetensors",
                    "model.layers.61.shared_head.head.weight": "s11.safetensors",
                    "model.layers.61.self_attn.q_a_proj.weight": "s11.safetensors",
                    "model.layers.61.mlp.gate.weight": "s11.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    spec_ds = detect_standalone_mtp_spec(d_ds, base_num_layers=61)
    assert spec_ds is not None
    assert spec_ds.paradigm == "standard_concat"
    assert spec_ds.prefixes == ("model.layers.61.",)
    canon_ds, _ = _canonicalize_standard_concat_keys(
        {
            "enorm.weight": 1,
            "hnorm.weight": 2,
            "eh_proj.weight": 3,
            "shared_head.norm.weight": 4,
            "shared_head.head.weight": 5,  # duplicated lm_head -> must be dropped!
            "self_attn.q_a_proj.weight": 6,
            "mlp.gate.weight": 7,
        }
    )
    assert "shared_head.head.weight" not in canon_ds
    assert set(canon_ds.keys()) == {
        "enorm.weight",
        "hnorm.weight",
        "eh_proj.weight",
        "norm.weight",
        "layers.0.self_attn.q_a_proj.weight",
        "layers.0.mlp.gate.weight",
    }

    # 4. Plain model without MTP weights returns False
    d_plain = tmp_path / "plain_model"
    d_plain.mkdir()
    (d_plain / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "model-00001.safetensors"}}),
        encoding="utf-8",
    )
    assert has_standalone_mtp_weights(d_plain) is False

    # 5. NativeMTPAccelerator tap_options & nested CacheList step-0 keep/trim
    class _FakeRawMTP:
        wants_raw_hyper_hidden = True

        def make_cache(self):
            return []

        def __call__(self, h, e, cache=None):
            return h, e

    acc = NativeMTPAccelerator([_FakeRawMTP()])
    assert acc.tap_options() == {"hyper_collapse_mode": "raw"}

    class _LeafCache:
        def __init__(self, off: int):
            self.offset = off

        def is_trimmable(self) -> bool:
            return True

        def trim(self, n: int) -> int:
            self.offset -= n
            return n

    class CacheList:
        def __init__(self, *cs):
            self.caches = list(cs)

    nested = [CacheList(_LeafCache(10), _LeafCache(10))]
    snap = _snapshot_cache_offsets(nested)
    for leaf in nested[0].caches:
        leaf.offset += 3
    _trim_cache_to_target(snap, keep_extra=1)
    assert [leaf.offset for leaf in nested[0].caches] == [11, 11]
    _trim_cache_to_target(snap, keep_extra=0)
    assert [leaf.offset for leaf in nested[0].caches] == [10, 10]


def test_e6_standard_concat_mtp_head_forward_reuses_donor_decoder_layer():
    """StandardConcatMTPHead must dynamically reuse any target model's DecoderLayer and run cleanly in MLX."""
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from types import SimpleNamespace
    from localkvflash.backends.accelerators.mtp_loader import StandardConcatMTPHead

    class _MockDonorLayer(nn.Module):
        def __init__(self, args, layer_idx: int = 0):
            super().__init__()
            self.proj = nn.Linear(args.hidden_size, args.hidden_size, bias=False)

        def __call__(self, x, mask=None, cache=None):
            return x + self.proj(x)

    args = SimpleNamespace(hidden_size=16, rms_norm_eps=1e-6)
    head = StandardConcatMTPHead(
        hidden_size=16,
        rms_norm_eps=1e-6,
        donor_layer_cls=_MockDonorLayer,
        layer_args=args,
        num_layers=1,
        has_output_norm=True,
    )
    h = mx.ones((1, 3, 16))
    e = mx.ones((1, 3, 16)) * 0.5
    next_h, out_h = head(h, e, cache=None)
    mx.eval(next_h, out_h)
    assert next_h.shape == (1, 3, 16)
    assert out_h.shape == (1, 3, 16)
    assert head.wants_raw_hyper_hidden is False
