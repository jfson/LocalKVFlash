"""Real End-to-End Cross-Platform GGUF (llama.cpp) + SSD KV-Cache Smoke Tests.

Activated when `LKVF_GGUF_TEST_MODEL` points to a real `.gguf` model file
(e.g. TinyLlama `stories15M-q4_0.gguf` downloaded in GitHub Actions CI across
Linux, Windows, and macOS). Skipped automatically during fast offline unit runs.

Verifies the full production path on Windows, Linux, and macOS:
  1. Real `llama-cpp-python` model load + Turn 1 prefill/decode + 4 KiB SSD slab persist
  2. Full cold-restart SSD KV state restore (`llama_state_set_data` + positional read)
  3. Live OpenAI `/v1/chat/completions` + `/lkvf/status` HTTP flow + strict `0 B` exit cleanup
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

GGUF_MODEL_PATH = os.environ.get("LKVF_GGUF_TEST_MODEL", "").strip()

pytestmark = pytest.mark.skipif(
    not GGUF_MODEL_PATH or not Path(GGUF_MODEL_PATH).is_file(),
    reason="Set LKVF_GGUF_TEST_MODEL=/path/to/model.gguf to run real GGUF E2E tests",
)


def _dir_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def _make_ci_config(cache_dir: Path, lifecycle: str = "persistent"):
    from localkvflash.config import LFConfig

    cfg = LFConfig()
    cfg.hardware.backend = "llama_cpp"
    cfg.hardware.preset = "balanced"
    cfg.ssd.cache_dir = str(cache_dir)
    cfg.ssd.quota = "256MB"
    cfg.ssd.require_ssd = False
    cfg.ssd.reserve_free = "0"
    cfg.ssd.lifecycle = lifecycle
    return cfg


def test_gguf_real_inference_and_cold_restart_ssd_restore(tmp_path: Path) -> None:
    pytest.importorskip("llama_cpp")
    from localkvflash.backends.llama_cpp_backend import LlamaCppBackend

    cache_dir = tmp_path / "gguf_slab_cache"
    cfg1 = _make_ci_config(cache_dir, lifecycle="persistent")

    # 1. Turn 1: real GGUF load + prefill + decode + persist to 4 KiB NVMe slab
    be1 = LlamaCppBackend(config=cfg1, n_ctx=512, n_gpu_layers=0, n_batch=128)
    try:
        be1.load(GGUF_MODEL_PATH)
        prompt_t1 = (
            "Once upon a time there was a little blue fish named Koi who lived in a quiet "
            "mountain river. Every morning Koi swam past the silver stones and watched the "
            "sunlight shimmer across the water. "
        )
        toks_t1 = be1.encode_text(prompt_t1)
        assert len(toks_t1) >= 24

        res1 = be1.generate(
            session_id="ci-gguf-s1",
            prompt_tokens=toks_t1,
            max_tokens=16,
            temperature=0.0,
            persist_after_turn=True,
            title="Koi Story Turn 1",
        )
        assert res1.metrics.decode_tokens > 0
        assert res1.text.strip() != ""
        slab_used_after_t1 = _dir_bytes(cache_dir)
        assert slab_used_after_t1 > 0, "Expected non-zero SSD slab + index bytes after persist"
    finally:
        # Simulate process restart: keep persistent slabs on disk, drop all RAM state
        be1.close(run_lifecycle_cleanup=False)

    # 2. Turn 2 (brand new backend instance = cold restart): restore exact prefix from SSD!
    cfg2 = _make_ci_config(cache_dir, lifecycle="persistent")
    be2 = LlamaCppBackend(config=cfg2, n_ctx=512, n_gpu_layers=0, n_batch=128)
    try:
        be2.load(GGUF_MODEL_PATH)
        followup_toks = be2.encode_text(prompt_t1 + res1.text + " Then Koi jumped")
        res2 = be2.generate(
            session_id="ci-gguf-s1",
            prompt_tokens=followup_toks,
            max_tokens=16,
            temperature=0.0,
            persist_after_turn=True,
            title="Koi Story Turn 2",
        )
        assert res2.metrics.restore_source == "ssd", f"Expected SSD restore, got {res2.metrics.restore_source}"
        assert res2.metrics.matched_tokens >= len(toks_t1), (
            f"Expected matched_tokens >= {len(toks_t1)}, got {res2.metrics.matched_tokens}"
        )
        assert res2.metrics.bytes_read > 0, "Expected bytes_read > 0 from SSD slab"
        assert res2.metrics.decode_tokens > 0
        assert res2.text.strip() != ""
    finally:
        be2.close(run_lifecycle_cleanup=False)


def test_gguf_http_openai_api_and_zero_byte_ephemeral_exit(tmp_path: Path) -> None:
    pytest.importorskip("llama_cpp")
    from fastapi.testclient import TestClient

    from localkvflash.backends.llama_cpp_backend import LlamaCppBackend
    from localkvflash.server.api import create_app

    cache_dir = tmp_path / "gguf_ephemeral_cache"
    cfg = _make_ci_config(cache_dir, lifecycle="ephemeral")
    be = LlamaCppBackend(config=cfg, n_ctx=512, n_gpu_layers=0, n_batch=128)
    be.load(GGUF_MODEL_PATH)

    app = create_app(backend=be, config=cfg, model_name=Path(GGUF_MODEL_PATH).name)
    client = TestClient(app)

    try:
        # 1. Health & live OpenAI /v1/chat/completions
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "local",
                "messages": [
                    {"role": "user", "content": "Once upon a time, a tiny wooden boat sailed down the river."},
                ],
                "max_tokens": 16,
                "temperature": 0.0,
                "session_id": "ci-http-gguf-1",
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["choices"][0]["message"]["content"].strip() != ""
        assert body["usage"]["completion_tokens"] > 0

        # 2. Verify /lkvf/status telemetry reports llama_cpp & non-zero SSD pool usage
        status = client.get("/lkvf/status")
        assert status.status_code == 200
        st = status.json()
        assert st["architecture"]["backend"] == "llama_cpp"
        assert _dir_bytes(cache_dir) > 0
    finally:
        # 3. Ephemeral exit must release all open file/SQLite handles (crucial on Windows!)
        # and leave strictly 0 B on disk.
        be.close(run_lifecycle_cleanup=True)

    leftover = _dir_bytes(cache_dir)
    assert leftover == 0, f"Expected 0 B ephemeral exit residue, found {leftover} bytes"
