"""Comprehensive tests for Module A (Phase 2.5) and Module B (Phase 3) features."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from localkvflash.backends.llama_cpp_backend import LlamaCppBackend
from localkvflash.bench.report import (
    compute_user_impact_metrics,
    render_community_card,
    render_markdown_report,
)
from localkvflash.config import GIB, LFConfig
from localkvflash.core.codecs import CodecRegistry
from localkvflash.core.model_discovery import discover_local_models, resolve_model_query
from localkvflash.core.profiles import collect_mlx_remappings, match_profile
from localkvflash.core.radix_index import RadixIndex
from localkvflash.core.scheduler import TieredCacheScheduler
from localkvflash.core.self_probe import run_mlx_self_probe
from localkvflash.core.slab_store import RecordType, SlabStore
from localkvflash.core.sparse_pager import GlobalBlockLRUPool, SparseIndexBlockPager
from localkvflash.backends.base import CacheBackend, GenerationMetrics, GenerationResult
from localkvflash.server.api import create_app, derive_auto_session_id


class _StubBackend(CacheBackend):
    name = "stub"

    def __init__(self, cfg: LFConfig) -> None:
        self.scheduler = TieredCacheScheduler(cfg, as_mlx=False)

    def load(self, model_path: str) -> None:
        pass

    def model_fingerprint(self) -> str:
        return "0" * 64

    def make_empty_cache(self):
        return []

    def clear_device_cache(self) -> None:
        pass

    def active_memory_bytes(self) -> int:
        return 1024 * 1024

    def encode_messages(self, messages, add_generation_prompt: bool = True):
        return [1, 2, 3, 4]

    def encode_text(self, text: str):
        return [1, 2]

    def decode_tokens(self, token_ids):
        return "hello"

    def _m(self, sid: str) -> GenerationMetrics:
        return GenerationMetrics(
            session_id=sid,
            restore_source="ssd",
            total_prompt_tokens=4,
            matched_tokens=4,
            prefill_tokens=1,
            decode_tokens=2,
            restore_io_seconds=0.01,
            restore_decode_seconds=0.01,
            prefill_seconds=0.01,
            ttft_seconds=0.03,
            decode_seconds=0.02,
            decode_tps=50.0,
            bytes_read=4096,
            active_memory_bytes=1024 * 1024,
        )

    def generate(self, session_id: str, prompt_tokens, **kwargs) -> GenerationResult:
        return GenerationResult(text="hello from ssd", token_ids=[1, 2], metrics=self._m(session_id))

    def stream_generate(self, session_id: str, prompt_tokens, **kwargs):
        yield "hello from ssd", None
        yield "", self._m(session_id)


def test_external_yaml_profile_loader_and_override(tmp_path: Path):
    user_prof = tmp_path / "custom_future.yaml"
    user_prof.write_text(
        """
name: future_llm_v9
description: Community profile for hypothetical FutureLLM-v9
match:
  model_types: ["future_v9"]
mlx_remapping:
  future_v9: llama
cache_policy:
  block_tokens: 256
  quantize_kv: false
  quantize_cache_list_sub_indices: [0]
""",
        encoding="utf-8",
    )
    prof = match_profile("future_v9", user_dir=tmp_path)
    assert prof is not None
    assert prof.name == "future_llm_v9"
    assert prof.quantize_kv is False
    remaps = collect_mlx_remappings(user_dir=tmp_path)
    assert remaps["future_v9"] == "llama"


def test_self_probe_caches_and_downgrades_on_error(tmp_path: Path):
    mx = pytest.importorskip("mlx.core")
    KVCache = pytest.importorskip("mlx_lm.models.cache").KVCache
    idx = RadixIndex(tmp_path / "cache")
    reg = CodecRegistry()

    class _ToyModel:
        def __call__(self, x: mx.array, cache: list[Any]) -> mx.array:
            # Simple deterministic KV cache update + linear projection
            bsz, seq = x.shape
            k = mx.ones((bsz, 2, seq, 64), dtype=mx.bfloat16) * (x.astype(mx.bfloat16)[..., None, None].transpose(0, 2, 1, 3) + 1.0)
            v = k * 0.5
            k_all, v_all = cache[0].update_and_fetch(k, v)
            out = mx.sum(k_all + v_all, axis=(1, 2))  # (B, 64)
            return out[:, None, :]

    try:
        fp = "probe_ok_" + "0" * 55
        r1 = run_mlx_self_probe(
            model=_ToyModel(),
            model_fp=fp,
            model_type="future_unknown_arch",
            make_cache_fn=lambda: [KVCache()],
            codecs=reg,
            index=idx,
            requested_quant_mode="none",
        )
        assert r1.roundtrip_ok is True
        assert r1.max_logit_diff == 0.0
        assert r1.used_cached is False

        # Second load hits SQLite cache immediately (0 model calls!)
        r2 = run_mlx_self_probe(
            model=None,
            model_fp=fp,
            model_type="future_unknown_arch",
            make_cache_fn=lambda: [KVCache()],
            codecs=reg,
            index=idx,
            requested_quant_mode="none",
        )
        assert r2.used_cached is True
        assert r2.roundtrip_ok is True

        # Broken model triggers safe lossless downgrade without crashing
        class _BrokenModel:
            def __call__(self, x, cache):
                raise RuntimeError("unsupported quant op")

        r_bad = run_mlx_self_probe(
            model=_BrokenModel(),
            model_fp="probe_bad_" + "1" * 54,
            model_type="weird_new_arch",
            make_cache_fn=lambda: [KVCache()],
            codecs=reg,
            index=idx,
            requested_quant_mode="native_q8",
        )
        assert r_bad.native_q8_ok is False
        assert r_bad.recommended_quant_mode == "none"
        assert r_bad.force_semantic_checkpoint is True
    finally:
        idx.close()


def test_zero_footprint_lifecycles_ephemeral_and_pin_only(tmp_path: Path):
    class KVCache:
        def __init__(self, keys, values, offset):
            self.keys = keys
            self.values = values
            self.offset = offset

    def _dummy_cache(seed: int):
        rng = np.random.default_rng(seed)
        return [
            KVCache(
                keys=rng.standard_normal((1, 2, 16, 16)).astype(np.float16),
                values=rng.standard_normal((1, 2, 16, 16)).astype(np.float16),
                offset=16,
            )
        ]

    # 1. Ephemeral mode: exit wipes 100% of SSD slabs (0 bytes left)
    cfg_eph = LFConfig()
    cfg_eph.ssd.cache_dir = str(tmp_path / "eph")
    cfg_eph.ssd.block_tokens = 8
    cfg_eph.ssd.direct_io = False
    cfg_eph.ssd.require_ssd = False
    cfg_eph.ssd.reserve_free = "0"
    cfg_eph.ssd.lifecycle = "ephemeral"
    cfg_eph.memory.idle_ram_reclaim_seconds = 0
    s_eph = TieredCacheScheduler(cfg_eph, as_mlx=False)
    fp = "e" * 64
    s_eph.register_hot_session("temp-1", fp, list(range(16)), _dummy_cache(1))
    s_eph.persist_session("temp-1")
    assert s_eph.store.total_disk_bytes() > 0
    s_eph.close(run_lifecycle_cleanup=True)
    # Reopen store: zero slabs and zero disk bytes!
    st_check = SlabStore(tmp_path / "eph", direct_io=False)
    assert st_check.total_disk_bytes() == 0
    st_check.close()

    # 2. Pin-only mode: unpinned session wiped on exit, pinned session survives!
    cfg_pin = LFConfig()
    cfg_pin.ssd.cache_dir = str(tmp_path / "pin")
    cfg_pin.ssd.block_tokens = 8
    cfg_pin.ssd.direct_io = False
    cfg_pin.ssd.require_ssd = False
    cfg_pin.ssd.reserve_free = "0"
    cfg_pin.ssd.lifecycle = "pin_only"
    cfg_pin.memory.idle_ram_reclaim_seconds = 0
    s_pin = TieredCacheScheduler(cfg_pin, as_mlx=False)
    s_pin.register_hot_session("keep-me", fp, list(range(100, 116)), _dummy_cache(2), pinned=True)
    s_pin.persist_session("keep-me")
    s_pin.register_hot_session("drop-me", fp, list(range(200, 216)), _dummy_cache(3), pinned=False)
    s_pin.persist_session("drop-me")
    s_pin.close(run_lifecycle_cleanup=True)

    idx_check = RadixIndex(tmp_path / "pin")
    sids = [s.session_id for s in idx_check.list_sessions()]
    assert "keep-me" in sids and "drop-me" not in sids
    idx_check.close()


def test_auto_session_cors_and_ollama_api(tmp_path: Path, monkeypatch):
    # Prevent API config endpoints in tests from touching real ~/.localkvflash/config.toml
    monkeypatch.setattr("localkvflash.server.api.save_config", lambda cfg: tmp_path / "config.toml")

    # Deterministic auto session ID for multi-turn external clients
    s1 = derive_auto_session_id([{"role": "system", "content": "You are helpful"}, {"role": "user", "content": "Hello"}])
    s2 = derive_auto_session_id([
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "Follow-up"},
    ])
    assert s1 == s2 and s1.startswith("auto-")

    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "api_cache")
    cfg.memory.idle_ram_reclaim_seconds = 0
    backend = _StubBackend(cfg)
    try:
        app = create_app(backend, cfg, model_name="qwen4-local", enable_webui=False)
        client = TestClient(app)

        # Headless --no-ui serves minimal API info page
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "API Running" in r_root.text

        # CORS preflight echoes matched loopback origin (never insecure wildcard *)
        r_opt = client.options(
            "/v1/chat/completions",
            headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
        )
        assert r_opt.status_code == 200
        assert r_opt.headers.get("access-control-allow-origin") == "http://localhost:3000"

        # Ollama-compatible endpoints work out of the box
        assert client.get("/api/version").status_code == 200
        tags = client.get("/api/tags").json()
        assert tags["models"][0]["name"] == "qwen4-local"

        r_ochat = client.post(
            "/api/chat",
            json={"model": "any-alias", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_ochat.status_code == 200
        assert r_ochat.json()["done"] is True
        assert r_ochat.json()["message"]["content"] == "hello from ssd"

        r_ogen = client.post("/api/generate", json={"model": "qwen4-local", "prompt": "hi", "stream": False})
        assert r_ogen.status_code == 200
        assert r_ogen.json()["response"] == "hello from ssd"

        # Lifecycle switch endpoint works
        r_lc = client.post("/lkvf/config/lifecycle", json={"lifecycle": "ephemeral"})
        assert r_lc.status_code == 200
        assert r_lc.json()["lifecycle"] == "ephemeral"

        # Full GUI config GET/POST & live throughput/unlocked_hardware status
        r_cfg = client.get("/lkvf/config")
        assert r_cfg.status_code == 200
        assert "ssd" in r_cfg.json() and "memory" in r_cfg.json()

        r_patch = client.post(
            "/lkvf/config",
            json={"values": {"ssd.max_quota_ratio": "0.5", "memory.idle_ram_reclaim_seconds": "300"}},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["config"]["memory"]["idle_ram_reclaim_seconds"] == 300

        r_st = client.get("/lkvf/status")
        assert r_st.status_code == 200
        st_j = r_st.json()
        assert st_j["throughput"]["peak_decode_tps"] >= 50.0
        assert "headline" in st_j["unlocked_hardware"]
    finally:
        backend.scheduler.close()


def test_model_discovery_mlx_and_gguf(tmp_path: Path):
    mlx_dir = tmp_path / "MyQwen4-MLX"
    mlx_dir.mkdir()
    (mlx_dir / "config.json").write_text('{"model_type": "qwen4_moe"}', encoding="utf-8")
    (mlx_dir / "model-00001.safetensors").write_bytes(b"12345678")

    gguf_file = tmp_path / "llama3-8b-q4.gguf"
    gguf_file.write_bytes(b"GGUF0000")

    found = discover_local_models(extra_roots=[tmp_path])
    names = {m.name for m in found}
    assert "MyQwen4-MLX" in names
    assert "llama3-8b-q4" in names
    assert resolve_model_query("myqwen4", extra_roots=[tmp_path]) == mlx_dir.resolve()
    assert resolve_model_query("llama3-8b", extra_roots=[tmp_path]) == gguf_file.resolve()


def test_llama_cpp_backend_gguf_ssd_roundtrip(tmp_path: Path):
    gguf_path = tmp_path / "demo.gguf"
    gguf_path.write_bytes(b"GGUF_FAKE_WEIGHTS" * 100)

    class _FakeLlama:
        def __init__(self, **kwargs):
            self.tokens_seen: list[int] = []
            self.loaded_raw: bytes = b""
            self._step = 0

        def tokenize(self, raw: bytes, add_bos: bool = True) -> list[int]:
            return [10 + (b % 50) for b in raw[:12]]

        def detokenize(self, toks: list[int]) -> bytes:
            return ("ok " * len(toks)).encode("utf-8")

        def token_eos(self) -> int:
            return 999

        def reset(self) -> None:
            self.tokens_seen.clear()

        def eval(self, toks: list[int]) -> None:
            self.tokens_seen.extend(toks)

        def sample(self, temp: float = 0.0, top_p: float = 0.95) -> int:
            self._step += 1
            return 999 if self._step > 3 else (70 + self._step)

        def save_state(self):
            return SimpleNamespace(llama_state=b"GGUF_KV_STATE_BLOB_" + bytes(self.tokens_seen))

        def load_state(self, st):
            self.loaded_raw = st if isinstance(st, (bytes, bytearray)) else getattr(st, "llama_state", b"")

    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "gguf_cache")
    cfg.ssd.direct_io = False
    cfg.ssd.require_ssd = False
    cfg.ssd.reserve_free = "0"
    cfg.memory.idle_ram_reclaim_seconds = 0

    b = LlamaCppBackend(config=cfg, llama_cls=_FakeLlama)
    try:
        b.load(str(gguf_path))
        toks = b.encode_text("hello gguf world")
        r1 = b.generate("g-s1", toks, max_tokens=3, persist_after_turn=True)
        assert r1.metrics.restore_source == "miss"

        # Evict from RAM and restore from SSD on next turn!
        b.scheduler.evict_hot_session("g-s1", persist=False)
        b.llm._step = 0
        r2 = b.generate("g-s1", toks + [71, 72, 73, 55], max_tokens=2, persist_after_turn=False)
        assert r2.metrics.restore_source == "ssd"
        assert r2.metrics.matched_tokens == len(toks) + 3
        assert b.llm.loaded_raw.startswith(b"GGUF_KV_STATE_BLOB_")
    finally:
        b.close(run_lifecycle_cleanup=True)


def test_global_block_lru_sink_pinning_and_sparse_pager(tmp_path: Path):
    # GlobalBlockLRUPool pins Sink blocks permanently while evicting cold non-sink blocks
    pool = GlobalBlockLRUPool(max_bytes=256)
    pool.put("L0:sink0", b"S" * 100, nbytes=100, is_sink=True)
    pool.put("L0:b1", b"A" * 100, nbytes=100, is_sink=False)
    evicted = pool.put("L0:b2", b"B" * 100, nbytes=100, is_sink=False)
    assert evicted == ["L0:b1"]  # b1 evicted, sink0 protected!
    assert pool.get("L0:sink0") == b"S" * 100
    assert pool.get("L0:b1") is None

    # SparseIndexBlockPager fetches missing Top-K blocks from SlabStore via coalesced batch read
    store = SlabStore(tmp_path / "sparse_store", direct_io=False)
    try:
        loc_map = {}
        for i in range(4):
            key = f"L0:blk{i}"
            loc_map[key] = store.append_record(
                channel="kv",
                record_id=f"{i:064x}",
                model_fp="a" * 64,
                record_type=RecordType.KV_BLOCK,
                token_start=i * 16,
                token_count=16,
                manifest={"k": key},
                payload=f"PAYLOAD_{i}".encode() * 10,
            )
        pager_pool = GlobalBlockLRUPool(max_bytes=4096)
        pager = SparseIndexBlockPager(store=store, ram_pool=pager_pool)

        # First fetch: 0 RAM hits, 3 SSD fetches (sink blk0 + blk2 + blk3)
        res1, st1 = pager.fetch_selected_blocks(["L0:blk0", "L0:blk2", "L0:blk3"], loc_map, sink_keys={"L0:blk0"})
        assert st1.ram_hits == 0 and st1.ssd_fetches == 3
        assert len(res1) == 3

        # Second fetch: blk0 & blk2 hit RAM, only blk1 pulled from SSD!
        res2, st2 = pager.fetch_selected_blocks(["L0:blk0", "L0:blk1", "L0:blk2"], loc_map, sink_keys={"L0:blk0"})
        assert st2.ram_hits == 2 and st2.ssd_fetches == 1
        assert res2["L0:blk1"].startswith(b"PAYLOAD_1")
    finally:
        store.close()


def test_user_impact_metrics_and_markdown_report():
    u = compute_user_impact_metrics(
        ram_total_bytes=48 * GIB,
        base_ram_bytes=21 * GIB,
        cold_tables_offloaded_bytes=12 * GIB,
        ssd_effective_limit_bytes=100 * GIB,
        context_tokens=32768,
        kv_bytes_for_context=565 * 1024 * 1024,
        cold_prefill_sec=75.3,
        ssd_restore_sec=0.3,
        decode_tps=39.5,
        max_logit_diff=0.0,
        memory_pressure="NORMAL",
        lifecycle="ephemeral",
        simulate_ram_gb=32,
    )
    assert u["native_fits_ram"] is False  # 33 GiB > 24 GiB (75% of 32 GiB)
    assert u["lkvf_fits_ram"] is True     # 21 GiB <= 24 GiB -> Unlocked!
    assert u["concurrent_32k_sessions"] >= 150
    assert u["saved_10_switches_min"] == 12.5
    assert "0 B SSD" in u["exit_footprint"]

    md = render_markdown_report(
        {
            "timestamp": "2026-12-12 16:00:00",
            "host": "Darwin arm64",
            "model": "Qwen4-35B",
            "family": "Qwen",
            "checkpoint_strategy": "hybrid_semantic",
            "user_metrics": u,
            "engineering_metrics": {
                "context_tokens": 32812,
                "cold_prefill_sec": 75.3,
                "ssd_restore_sec": 0.3,
                "restore_io_ms": 125.0,
                "restore_build_ms": 155.0,
                "speedup": 251.0,
                "active_ram_bytes": 21 * GIB,
                "cold_offloaded_bytes": 12 * GIB,
                "decode_tps": 39.5,
                "max_logit_diff": 0.0,
                "greedy_exact": True,
            },
        }
    )
    assert "Screen 1: User-Facing Quantitative Metrics" in md
    assert "Screen 2: Engineering Verification Metrics" in md
    assert "32GB (Simulated)" in render_community_card(
        {
            "host": "Darwin arm64",
            "model": "Qwen4-35B",
            "user_metrics": u,
            "engineering_metrics": {
                "cold_prefill_sec": 75.3,
                "ssd_restore_sec": 0.3,
                "speedup": 251.0,
                "active_ram_bytes": 21 * GIB,
                "decode_tps": 39.5,
                "max_logit_diff": 0.0,
            },
        }
    )


def test_webui_serves_agent_handoff_modal_and_settings_ssd_slider(tmp_path: Path):
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "ui_cache")
    cfg.memory.idle_ram_reclaim_seconds = 0
    backend = _StubBackend(cfg)
    try:
        app = create_app(backend, cfg, model_name="qwen4-local", enable_webui=True)
        client = TestClient(app)
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        # Top bar has 1-Click Connect Agent button immediately left of Settings
        idx_agent = html.index('id="btn-agent"')
        idx_settings = html.index('id="btn-settings"')
        assert idx_agent < idx_settings
        # Agent handoff modal with copy button and prompt container
        assert 'id="agent-modal"' in html
        assert 'id="agent-prompt-box"' in html
        assert 'id="btn-copy-agent"' in html
        # Settings & Quick SSD Quota modals have 1%-step free-space percentage sliders
        assert 'id="cfg-ssd-quota"' in html
        assert 'id="cfg-ssd-slider"' in html
        assert 'id="ssd-quota-modal"' in html
        assert 'id="qm-slider"' in html
        assert 'step="1"' in html
        assert 'class="fish-emblem"' in html
        assert 'class="model-chevron"' in html
        # Brand + version live centered at the bottom of Settings (not in top-left header)
        header_block = html[html.index("<header>"):html.index("</header>")]
        assert "LocalKVFlash" not in header_block
        assert 'id="settings-brand"' in html
        assert 'id="settings-version"' in html
        assert 'class="close-btn" id="btn-close-modal"' in html
        assert 'class="close-btn" id="btn-close-agent"' in html
        assert 'data-i18n="done"' not in html
        # All settings (language + Light/Dark switch) live strictly inside Settings modal
        modal_block = html[html.index('id="modal"'):html.index('id="agent-modal"')]
        assert 'id="lang-select"' in modal_block
        assert 'id="theme-switch"' in modal_block
        assert 'data-theme-opt="light"' in modal_block
        assert 'data-theme-opt="dark"' in modal_block
        assert 'localStorage.getItem("lkvf_theme") || "light"' in html
        # Status API returns package version
        st = client.get("/lkvf/status").json()
        assert st["version"]
    finally:
        backend.scheduler.close(run_lifecycle_cleanup=False)
