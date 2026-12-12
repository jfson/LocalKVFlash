"""Tests for FlashKernel, RuntimeController 6 primitives, SDK facade, and Model Registry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from localkvflash import FlashKernel, FlashKVPool, __version__
from localkvflash.backends.base import CacheBackend, GenerationMetrics, GenerationResult
from localkvflash.config import LFConfig
from localkvflash.core.kernel import BasePlugin
from localkvflash.core.model_registry import import_model_path, scan_registered_models
from localkvflash.core.scheduler import TieredCacheScheduler
from localkvflash.runtime import RuntimeController
from localkvflash.server.api import create_app


class _MiniBackend(CacheBackend):
    name = "stub"

    def __init__(self, cfg: LFConfig):
        self.config = cfg
        self.scheduler = TieredCacheScheduler(cfg, as_mlx=False)
        self.model = object()

    def load(self, model_path: str) -> None:
        self.model = object()

    def unload_model(self) -> None:
        self.scheduler.evict_all_hot(persist=True)
        self.model = None

    def model_fingerprint(self) -> str:
        return "9" * 64

    def make_empty_cache(self):
        return []

    def clear_device_cache(self) -> None:
        pass

    def active_memory_bytes(self) -> int:
        return 1024 if self.model is not None else 0

    def encode_messages(self, messages, add_generation_prompt: bool = True):
        return [1, 2, 3, 4]

    def encode_text(self, text: str):
        return [1, 2, 3]

    def decode_tokens(self, token_ids):
        return "ok"

    def stream_generate(
        self,
        session_id: str,
        prompt_tokens,
        max_tokens: int = 16,
        temperature: float = 0.0,
        top_p: float = 0.95,
        persist_after_turn: bool = True,
        title: str = "",
        cancel_event=None,
    ):
        yield "hello", None
        yield "", GenerationMetrics(
            session_id=session_id,
            restore_source="miss",
            total_prompt_tokens=len(prompt_tokens),
            matched_tokens=0,
            prefill_tokens=len(prompt_tokens),
            decode_tokens=1,
            restore_io_seconds=0.0,
            restore_decode_seconds=0.0,
            prefill_seconds=0.01,
            ttft_seconds=0.01,
            decode_seconds=0.01,
            decode_tps=100.0,
            bytes_read=0,
            active_memory_bytes=1024,
        )

    def generate(self, session_id: str, prompt_tokens, **kwargs) -> GenerationResult:
        chunks = []
        m = None
        for d, met in self.stream_generate(session_id, prompt_tokens):
            if d:
                chunks.append(d)
            if met is not None:
                m = met
        assert m is not None
        return GenerationResult(text="".join(chunks), token_ids=[1], metrics=m)

    def close(self, run_lifecycle_cleanup: bool = False) -> None:
        self.scheduler.close(run_lifecycle_cleanup=run_lifecycle_cleanup)


def test_flash_kernel_lifecycle():
    events: list[str] = []

    class _DummyPlugin(BasePlugin):
        def start(self, kernel):
            super().start(kernel)
            events.append("start")

        def pause(self):
            super().pause()
            events.append("pause")

        def resume(self):
            super().resume()
            events.append("resume")

        def dispose(self):
            super().dispose()
            events.append("dispose")

    k = FlashKernel()
    p = _DummyPlugin(name="test", kind="accelerator")
    k.register(p)
    k.start_all()
    assert k.state == "running"
    assert k.get("accelerator", "test") is p
    k.pause_all()
    assert k.state == "paused"
    k.resume_all()
    assert k.state == "running"
    k.dispose_all()
    assert k.state == "disposed"
    assert events == ["start", "pause", "resume", "dispose"]


def test_empty_launch_pause_resume_eject_and_abort(tmp_path: Path):
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "rt_cache")
    cfg.memory.idle_ram_reclaim_seconds = 0

    # 1. Empty launch (backend=None) starts cleanly and reports 503 on /ready and /v1/chat/completions
    app_empty = create_app(None, cfg, enable_webui=True)
    c_empty = TestClient(app_empty)
    assert c_empty.get("/health").json()["state"] == "empty"
    assert c_empty.get("/ready").status_code == 503
    assert c_empty.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 503
    # Verify enlarged log-box & model switcher modal exist in WebUI
    html = c_empty.get("/").text
    assert "min-height: 260px;" in html
    assert 'id="model-modal"' in html
    assert 'id="btn-refresh-models"' in html
    assert '@keyframes lkvf-spin' in html
    assert 'id="btn-pause-resume"' in html
    assert 'id="btn-eject-model"' in html
    app_empty.state.runtime.close(run_lifecycle_cleanup=False)

    # 2. Loaded runtime: pause -> 503, resume -> 200, abort -> ok, eject -> empty (503)
    be = _MiniBackend(cfg)
    rt = RuntimeController(config=cfg, backend=be, model_name="demo-model", registry_path=tmp_path / "models.json")
    app = create_app(rt, cfg, enable_webui=True)
    client = TestClient(app)
    try:
        assert client.get("/ready").status_code == 200
        assert client.get("/health").json()["version"] == __version__
        # Pause
        r_p = client.post("/lkvf/pause")
        assert r_p.status_code == 200 and r_p.json()["paused"] is True
        assert client.get("/ready").status_code == 503
        assert client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 503
        # Resume
        r_r = client.post("/lkvf/resume")
        assert r_r.status_code == 200 and r_r.json()["paused"] is False
        assert client.get("/ready").status_code == 200
        r_chat = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r_chat.status_code == 200
        # Abort
        ev = rt.begin_generation()
        assert client.post("/lkvf/abort").json()["aborted"] is True
        assert ev.is_set()
        rt.end_generation(ev)
        # Eject
        r_ej = client.post("/lkvf/model/eject")
        assert r_ej.status_code == 200 and r_ej.json()["model_loaded"] is False
        assert client.get("/ready").status_code == 503
    finally:
        rt.close(run_lifecycle_cleanup=False)


def test_model_registry_import_and_scan(tmp_path: Path):
    reg_file = tmp_path / "models.json"
    fake_mlx = tmp_path / "MyCustomModel-MLX"
    fake_mlx.mkdir()
    (fake_mlx / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (fake_mlx / "model.safetensors").write_bytes(b"0" * 1024)

    entry = import_model_path(fake_mlx, registry_path=reg_file)
    assert entry["name"] == "MyCustomModel-MLX"
    assert entry["format"] == "mlx"

    scanned = scan_registered_models(registry_path=reg_file, extra_dirs=[])
    paths = [m["path"] for m in scanned["models"]]
    assert str(fake_mlx.resolve()) in paths


def test_public_sdk_flashkv_pool_ephemeral(tmp_path: Path):
    class KVCache:
        def __init__(self, keys, values, offset):
            self.keys = keys
            self.values = values
            self.offset = offset

    rng = np.random.default_rng(7)
    cache = [KVCache(rng.standard_normal((1, 2, 16, 16)).astype(np.float16), rng.standard_normal((1, 2, 16, 16)).astype(np.float16), 16)]

    cache_dir = tmp_path / "sdk_pool"
    cfg = LFConfig()
    cfg.ssd.block_tokens = 8
    cfg.ssd.require_ssd = False
    cfg.ssd.reserve_free = "0"
    cfg.memory.idle_ram_reclaim_seconds = 0
    with FlashKVPool(cache_dir=cache_dir, ssd_quota="50%", lifecycle="ephemeral", as_mlx=False, config=cfg) as pool:
        pool.persist(session_id="sdk-1", model_fp="f" * 64, token_ids=list(range(16)), prompt_cache=cache)
        assert pool.status()["ssd_disk_used_bytes"] > 0
        pool.flush_ram()
        res = pool.restore(
            session_id="sdk-1",
            model_fp="f" * 64,
            token_ids=list(range(16)),
            make_cache=lambda: [KVCache(None, None, 0)],
        )
        assert res.source == "ssd"
        assert res.matched_tokens == 16

    # Context exit in ephemeral mode guarantees 0 B SSD footprint
    assert list(cache_dir.glob("*.lkvf")) == []
