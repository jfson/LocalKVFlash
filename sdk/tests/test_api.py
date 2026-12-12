"""Tests for LocalKVFlash FastAPI endpoints and Bearer auth guard."""

from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from fastapi.testclient import TestClient

from localkvflash.backends.base import CacheBackend, GenerationMetrics, GenerationResult
from localkvflash.config import LFConfig
from localkvflash.core.scheduler import TieredCacheScheduler
from localkvflash.server.api import create_app


class _DummyBackend(CacheBackend):
    name = "dummy"

    def __init__(self, cfg: LFConfig) -> None:
        self.scheduler = TieredCacheScheduler(cfg, as_mlx=False)

    def load(self, model_path: str) -> None:
        pass

    def model_fingerprint(self) -> str:
        return "0" * 64

    def make_empty_cache(self) -> list[Any]:
        return []

    def clear_device_cache(self) -> None:
        pass

    def active_memory_bytes(self) -> int:
        return 1024 * 1024

    def encode_messages(self, messages: Sequence[dict[str, str]], add_generation_prompt: bool = True) -> list[int]:
        return [1, 2, 3, 4]

    def encode_text(self, text: str) -> list[int]:
        return [1, 2]

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return "hello"

    def _metrics(self, sid: str) -> GenerationMetrics:
        return GenerationMetrics(
            session_id=sid,
            restore_source="ssd",
            total_prompt_tokens=4,
            matched_tokens=4,
            prefill_tokens=1,
            decode_tokens=2,
            restore_io_seconds=0.05,
            restore_decode_seconds=0.02,
            prefill_seconds=0.03,
            ttft_seconds=0.10,
            decode_seconds=0.05,
            decode_tps=40.0,
            bytes_read=65536,
            active_memory_bytes=1024 * 1024,
        )

    def generate(self, session_id: str, prompt_tokens: Sequence[int], **kwargs) -> GenerationResult:
        return GenerationResult(text="hello from ssd", token_ids=[1, 2], metrics=self._metrics(session_id))

    def stream_generate(
        self, session_id: str, prompt_tokens: Sequence[int], **kwargs
    ) -> Iterator[tuple[str, Optional[GenerationMetrics]]]:
        yield "hello ", None
        yield "world", None
        yield "", self._metrics(session_id)


def test_api_health_chat_and_status(tmp_path: Path):
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    cfg.server.api_key = "secret-token"
    backend = _DummyBackend(cfg)
    try:
        app = create_app(backend, cfg, model_name="test-qwen4")
        client = TestClient(app)

        assert client.get("/health").status_code == 200
        # Auth enforced on protected endpoints
        assert client.get("/v1/models").status_code == 401

        headers = {"Authorization": "Bearer secret-token"}
        r_models = client.get("/v1/models", headers=headers)
        assert r_models.status_code == 200
        assert r_models.json()["data"][0]["id"] == "test-qwen4"

        r_chat = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "test-qwen4",
                "session_id": "s-test",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_chat.status_code == 200
        body = r_chat.json()
        assert body["choices"][0]["message"]["content"] == "hello from ssd"
        assert body["lkvf"]["restore_source"] == "ssd"

        r_status = client.get("/lkvf/status", headers=headers)
        assert r_status.status_code == 200
        assert r_status.json()["model"] == "test-qwen4"
        assert "architecture" in r_status.json()
        assert "cold_tables" in r_status.json()

        # Verify WebUI HTML serves at root without auth blocker
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "LocalKVFlash" in r_ui.text

        # Verify persisted messages endpoint
        r_msgs = client.get("/lkvf/sessions/s-test/messages", headers=headers)
        assert r_msgs.status_code == 200
        msgs = r_msgs.json()["messages"]
        assert len(msgs) == 2
        assert msgs[0] == {"role": "user", "content": "hi"}
        assert msgs[1] == {"role": "assistant", "content": "hello from ssd"}

        # Verify streaming also persists messages
        r_stream = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "test-qwen4",
                "session_id": "s-stream",
                "stream": True,
                "messages": [{"role": "user", "content": "stream hi"}],
            },
        )
        assert r_stream.status_code == 200
        assert "[DONE]" in r_stream.text
        r_smsgs = client.get("/lkvf/sessions/s-stream/messages", headers=headers)
        assert r_smsgs.json()["messages"][-1]["content"] == "hello world"

        # Verify disks, compat matrix, and prune endpoints
        r_disks = client.get("/lkvf/disks", headers=headers)
        assert r_disks.status_code == 200
        assert isinstance(r_disks.json(), list)

        r_compat = client.get("/lkvf/models/compat", headers=headers)
        assert r_compat.status_code == 200
        assert len(r_compat.json()) >= 10

        r_prune = client.post("/lkvf/cache/prune?compact=true", headers=headers)
        assert r_prune.status_code == 200
        assert "pruned_bytes" in r_prune.json()
    finally:
        backend.scheduler.close()
