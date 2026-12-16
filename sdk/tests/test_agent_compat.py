"""Comprehensive 'Agent Compatibility' test suite (P0 + P1 + P2).

Simulates real-world wire protocols, streaming concurrency, KV prefix reuse,
and memory pressure behavior for:
  - WorkBuddy   (OpenAI Chat Completions + 30K tools + volatile <system-reminder>)
  - Cursor      (OpenAI Chat Completions + developer role + prompt_cache_key + FIM)
  - Codex CLI   (OpenAI Responses API /v1/responses streaming & non-streaming)
  - Claude Code (Anthropic Messages API /v1/messages + count_tokens + cache_control)
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np
from fastapi.testclient import TestClient

from localkvflash.backends.base import CacheBackend, GenerationMetrics, GenerationResult
from localkvflash.config import LFConfig
from localkvflash.core.engine_worker import EngineExecutor
from localkvflash.core.hardware import MemoryPressureLevel
from localkvflash.core.scheduler import TieredCacheScheduler
from localkvflash.server.api import create_app


READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read contents of a workspace file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


class _StrictThreadAffinityBackend(CacheBackend):
    """Test backend that enforces strict single-thread GPU affinity (catches Stream(gpu, N) bugs)."""

    name = "strict-mlx-sim"

    def __init__(
        self,
        cfg: LFConfig,
        reply_text: str = "ok",
        stream_chunks: Optional[list[str]] = None,
        chunk_delay: float = 0.0,
        matched_tokens: int = 128,
    ) -> None:
        self.scheduler = TieredCacheScheduler(cfg, as_mlx=False)
        self.reply_text = reply_text
        self.stream_chunks = stream_chunks if stream_chunks is not None else [reply_text]
        self.chunk_delay = chunk_delay
        self.matched_tokens = matched_tokens

        self.bound_thread_id: Optional[int] = None
        self.observed_thread_ids: set[int] = set()
        self.last_session_id: Optional[str] = None
        self.last_messages: list[dict[str, Any]] = []
        self.last_tools: Optional[list[dict[str, Any]]] = None
        self.last_prefix_boundaries: Optional[list[int]] = None
        self.last_max_tokens: Optional[int] = None

    def _assert_single_gpu_thread(self) -> None:
        tid = threading.get_ident()
        self.observed_thread_ids.add(tid)
        if self.bound_thread_id is None:
            self.bound_thread_id = tid
        elif tid != self.bound_thread_id:
            raise RuntimeError(
                f"There is no Stream(gpu, 2) in current thread (expected {self.bound_thread_id}, got {tid})."
            )

    def load(self, model_path: str) -> None:
        self._assert_single_gpu_thread()

    def model_fingerprint(self) -> str:
        return "b" * 64

    def make_empty_cache(self) -> list[Any]:
        return []

    def clear_device_cache(self) -> None:
        pass

    def active_memory_bytes(self) -> int:
        return 2 * 1024 * 1024

    def encode_messages(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = True,
        tools: Optional[Sequence[dict[str, Any]]] = None,
    ) -> list[int]:
        """Deterministic prefix-preserving mock tokenizer for boundary tests."""
        self.last_messages = [dict(m) for m in messages]
        self.last_tools = list(tools) if tools else None
        toks: list[int] = []
        if tools:
            # Tools prefix (fixed 200 deterministic tokens)
            toks.extend([9000 + (i % 50) for i in range(200)])
        for m in messages:
            role = str(m.get("role") or "user")
            role_id = {"system": 10, "user": 20, "assistant": 30, "tool": 40}.get(role, 50)
            toks.append(role_id)
            content = str(m.get("content") or "")
            for ch in content.encode("utf-8"):
                toks.append(100 + ch)
            if m.get("tool_calls"):
                for ch in json.dumps(m["tool_calls"], sort_keys=True).encode("utf-8"):
                    toks.append(400 + ch)
        if add_generation_prompt:
            toks.append(999)
        return toks

    def encode_text(self, text: str) -> list[int]:
        return [100 + b for b in text.encode("utf-8")] or [1]

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return self.reply_text

    def _metrics(self, sid: str, prompt_len: int) -> GenerationMetrics:
        matched = min(self.matched_tokens, prompt_len)
        return GenerationMetrics(
            session_id=sid,
            restore_source="ssd" if matched > 0 else "miss",
            total_prompt_tokens=prompt_len,
            matched_tokens=matched,
            prefill_tokens=max(0, prompt_len - matched),
            decode_tokens=max(1, len(self.stream_chunks)),
            restore_io_seconds=0.02,
            restore_decode_seconds=0.01,
            prefill_seconds=0.02,
            ttft_seconds=0.05,
            decode_seconds=0.05,
            decode_tps=85.0,
            bytes_read=65536 if matched > 0 else 0,
            active_memory_bytes=2 * 1024 * 1024,
            accelerator_mode="dflash2",
        )

    def stream_generate(
        self,
        session_id: str,
        prompt_tokens: Sequence[int],
        cancel_event: Optional[threading.Event] = None,
        prefix_boundary_tokens: int = 0,
        prefix_boundaries: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ) -> Iterator[tuple[str, Optional[GenerationMetrics]]]:
        self._assert_single_gpu_thread()
        self.last_session_id = session_id
        self.last_max_tokens = kwargs.get("max_tokens")
        self.last_prefix_boundaries = list(prefix_boundaries) if prefix_boundaries else None
        for ch in self.stream_chunks:
            if cancel_event is not None and cancel_event.is_set():
                break
            self._assert_single_gpu_thread()
            if self.chunk_delay > 0:
                time.sleep(self.chunk_delay)
            yield ch, None
        self._assert_single_gpu_thread()
        yield "", self._metrics(session_id, len(prompt_tokens))

    def generate(
        self,
        session_id: str,
        prompt_tokens: Sequence[int],
        cancel_event: Optional[threading.Event] = None,
        prefix_boundary_tokens: int = 0,
        prefix_boundaries: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ) -> GenerationResult:
        self._assert_single_gpu_thread()
        self.last_session_id = session_id
        self.last_max_tokens = kwargs.get("max_tokens")
        self.last_prefix_boundaries = list(prefix_boundaries) if prefix_boundaries else None
        return GenerationResult(
            text=self.reply_text,
            token_ids=[1, 2],
            metrics=self._metrics(session_id, len(prompt_tokens)),
        )


def _parse_named_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse SSE text with optional `event:` lines into `(event_name, json_data)` pairs."""
    out: list[tuple[str, dict[str, Any]]] = []
    cur_event = "message"
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                continue
            out.append((cur_event, json.loads(data_str)))
            cur_event = "message"
    return out


# ---------------------------------------------------------------------------
# P0: Dedicated Single-Thread GPU Engine & Cancellation Tests
# ---------------------------------------------------------------------------


def test_p0_single_thread_gpu_affinity_under_concurrent_polling(tmp_path: Path):
    """Multiple concurrent streaming requests + WebUI polling must NEVER switch GPU threads."""
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    be = _StrictThreadAffinityBackend(
        cfg,
        stream_chunks=["tok1 ", "tok2 ", "tok3 ", "tok4 ", "tok5 ", "tok6"],
        chunk_delay=0.005,
    )
    app = create_app(be, cfg, model_name="qwen4-35b")
    try:
        client = TestClient(app)
        stop_poll = threading.Event()
        poll_ok = 0

        def _poll_webui() -> None:
            nonlocal poll_ok
            while not stop_poll.is_set():
                r1 = client.get("/lkvf/status")
                r2 = client.get("/lkvf/events")
                if r1.status_code == 200 and r2.status_code == 200:
                    poll_ok += 1
                time.sleep(0.005)

        poller = threading.Thread(target=_poll_webui, daemon=True)
        poller.start()

        def _stream_req(idx: int) -> str:
            r = client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen4-35b",
                    "stream": True,
                    "session_id": f"concurrent-{idx}",
                    "messages": [{"role": "user", "content": f"hello {idx}"}],
                },
            )
            assert r.status_code == 200, r.text
            return r.text

        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(_stream_req, range(6)))
        finally:
            stop_poll.set()
            poller.join(timeout=2.0)

        assert len(results) == 6
        for body in results:
            assert "[DONE]" in body
            assert "tok1 " in body and "tok6" in body
        assert poll_ok > 0
        # Crucial P0 invariant: EVERY GPU step ran on ONE single OS thread!
        assert len(be.observed_thread_ids) == 1
        assert be.bound_thread_id == app.state.runtime.executor.worker_thread_id
        # Verify engine status exposed in /lkvf/status
        st = client.get("/lkvf/status").json()
        assert st["engine"]["alive"] is True
        assert st["engine"]["thread_id"] == be.bound_thread_id
    finally:
        app.state.runtime.close()


def test_p0_queued_request_skipped_when_cancelled():
    """A queued streaming job whose cancel_event fires before start must skip GPU execution."""
    ex = EngineExecutor(thread_name="test-gpu-cancel")
    try:
        blocker = threading.Event()
        ran_second = False

        def _first():
            blocker.wait(timeout=2.0)
            yield "first"

        def _second():
            nonlocal ran_second
            ran_second = True
            yield "second"

        async def _run() -> None:
            c1 = threading.Event()
            c2 = threading.Event()
            # Pre-cancel second job while first job occupies the GPU thread
            c2.set()

            async def _drain_first():
                out = []
                async for x in ex.stream_async(_first, cancel_event=c1):
                    out.append(x)
                return out

            async def _drain_second():
                out = []
                async for x in ex.stream_async(_second, cancel_event=c2):
                    out.append(x)
                return out

            t1 = asyncio.create_task(_drain_first())
            await asyncio.sleep(0.02)
            t2 = asyncio.create_task(_drain_second())
            await asyncio.sleep(0.02)
            blocker.set()
            r1, r2 = await asyncio.gather(t1, t2)
            assert r1 == ["first"]
            assert r2 == []

        asyncio.run(_run())
        assert ran_second is False
        assert ex.status()["cancelled_queued"] >= 1
    finally:
        ex.close()


# ---------------------------------------------------------------------------
# P1: WorkBuddy, Cursor, Codex CLI, Claude Code Protocol Simulations
# ---------------------------------------------------------------------------


def test_p1_workbuddy_simulation(tmp_path: Path):
    """Simulate WorkBuddy: GET /v1/models/{id}, 3-msg <system-reminder>, volatile time, cached_tokens."""
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    be = _StrictThreadAffinityBackend(
        cfg,
        reply_text="Here are 10 IELTS words.",
        stream_chunks=["Here are ", "10 IELTS words."],
        matched_tokens=512,
    )
    app = create_app(be, cfg, model_name="Qwen4-35B-A3B-QAT-5.2bit-MLX")
    try:
        client = TestClient(app)

        # WorkBuddy queries single model metadata
        r_m = client.get("/v1/models/Qwen4-35B-A3B-QAT-5.2bit-MLX")
        assert r_m.status_code == 200
        assert r_m.json()["id"] == "Qwen4-35B-A3B-QAT-5.2bit-MLX"

        sys_prompt = "This conversation is powered by LocalKVFlash Qwen4-35B. " + ("Rule. " * 60)
        static_ctx = '<system-reminder data-role="user-context">\n' + ("Workspace file info. " * 40) + "\n</system-reminder>"

        # Turn 1 with timestamp T1 and extra Agent fields (must not 422!)
        r1 = client.post(
            "/v1/chat/completions",
            json={
                "model": "Qwen4-35B-A3B-QAT-5.2bit-MLX",
                "stream": True,
                "stream_options": {"include_usage": True},
                "parallel_tool_calls": True,
                "reasoning_effort": "medium",
                "tools": [READ_FILE_TOOL],
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": static_ctx},
                    {
                        "role": "user",
                        "content": '<system-reminder data-role="additional-data">\n<current_time>\n22:54:49 GMT+8\n</current_time>\n</system-reminder>\n<user_query>给我 10 个雅思单词</user_query>',
                    },
                ],
            },
        )
        assert r1.status_code == 200
        sid_turn1 = be.last_session_id
        bounds_turn1 = be.last_prefix_boundaries
        # Multi-level semantic boundaries captured: system+tools AND static user-context!
        assert bounds_turn1 is not None and len(bounds_turn1) >= 2

        events = [
            json.loads(line[5:].strip())
            for line in r1.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        # First delta includes role: "assistant"
        assert events[0]["choices"][0]["delta"].get("role") == "assistant"
        # Final event reports prompt_tokens_details.cached_tokens
        assert events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 512

        # Turn 2 with DIFFERENT <current_time> keeps the SAME stable session_id!
        r2 = client.post(
            "/v1/chat/completions",
            json={
                "model": "Qwen4-35B-A3B-QAT-5.2bit-MLX",
                "stream": False,
                "tools": [READ_FILE_TOOL],
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": static_ctx},
                    {
                        "role": "user",
                        "content": '<system-reminder data-role="additional-data">\n<current_time>\n22:56:10 GMT+8\n</current_time>\n</system-reminder>\n<user_query>给我 10 个雅思单词</user_query>',
                    },
                    {"role": "assistant", "content": "Here are 10 IELTS words."},
                    {"role": "user", "content": "再给 5 个"},
                ],
            },
        )
        assert r2.status_code == 200
        assert be.last_session_id == sid_turn1
        assert r2.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 512
    finally:
        app.state.runtime.close()


def test_p1_cursor_simulation(tmp_path: Path):
    """Simulate Cursor: developer role, prompt_cache_key, multipart content, tools, FIM."""
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    be = _StrictThreadAffinityBackend(
        cfg,
        reply_text='Opening file.\n<tool_call>{"name": "read_file", "arguments": {"path": "app.py"}}</tool_call>',
        stream_chunks=["Opening ", "file.\n<tool_call>", '{"name": "read_file", "arguments": {"path": "app.py"}}</tool_call>'],
        matched_tokens=200,
    )
    app = create_app(be, cfg, model_name="qwen4-cursor")
    try:
        client = TestClient(app)
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen4-cursor",
                "prompt_cache_key": "cursor-tab-42",
                "max_completion_tokens": 256,
                "stream": True,
                "stream_options": {"include_usage": True},
                "tools": [READ_FILE_TOOL],
                "messages": [
                    {"role": "developer", "content": "You are Cursor IDE coding assistant. " + ("Spec. " * 40)},
                    {"role": "user", "content": [{"type": "text", "text": "Inspect app.py"}]},
                ],
            },
        )
        assert r.status_code == 200
        # `prompt_cache_key` used as session_id; `developer` normalized to `system`
        assert be.last_session_id == "cursor-tab-42"
        assert be.last_messages[0]["role"] == "system"
        assert be.last_max_tokens == 256
        events = [
            json.loads(line[5:].strip())
            for line in r.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        tool_calls = [tc for ev in events for tc in (ev["choices"][0]["delta"].get("tool_calls") or [])]
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "read_file"
        assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"

        # FIM /v1/completions streaming
        be.stream_chunks = ["return ", "x * 2"]
        r_fim = client.post(
            "/v1/completions",
            json={"model": "qwen4-cursor", "prompt": "def double(x):\n    ", "stream": True},
        )
        assert r_fim.status_code == 200
        assert "return " in r_fim.text and "x * 2" in r_fim.text and "[DONE]" in r_fim.text
    finally:
        app.state.runtime.close()


def test_p1_codex_responses_api_simulation(tmp_path: Path):
    """Simulate Codex CLI (`wire_api = 'responses'`): /v1/responses streaming + non-streaming + tools."""
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    be = _StrictThreadAffinityBackend(
        cfg,
        reply_text='Checking file.\n<tool_call>{"name": "read_file", "arguments": {"path": "README.md"}}</tool_call>',
        stream_chunks=["Checking ", "file.\n<tool_call>", '{"name": "read_file", "arguments": {"path": "README.md"}}</tool_call>'],
        matched_tokens=256,
    )
    app = create_app(be, cfg, model_name="qwen4-codex")
    codex_tool = {
        "type": "function",
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    }
    payload = {
        "model": "qwen4-codex",
        "instructions": "You are Codex CLI. " + ("Rule. " * 40),
        "prompt_cache_key": "codex-session-99",
        "max_output_tokens": 512,
        "reasoning": {"effort": "high"},
        "tools": [codex_tool],
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Read README.md"}]},
            {"type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": '{"path":"a.txt"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": "file content"},
            {"type": "message", "role": "user", "content": "Now read README.md"},
        ],
    }
    try:
        client = TestClient(app)

        # 1. Non-streaming /v1/responses
        r_ns = client.post("/v1/responses", json={**payload, "stream": False})
        assert r_ns.status_code == 200
        body = r_ns.json()
        assert body["object"] == "response"
        assert body["status"] == "completed"
        assert body["output_text"] == "Checking file."
        assert body["usage"]["input_tokens_details"]["cached_tokens"] == 256
        fc_items = [it for it in body["output"] if it["type"] == "function_call"]
        assert len(fc_items) == 1
        assert fc_items[0]["name"] == "read_file"
        assert json.loads(fc_items[0]["arguments"]) == {"path": "README.md"}
        assert be.last_session_id == "codex-session-99"

        # 2. Streaming SSE /v1/responses
        r_st = client.post("/v1/responses", json={**payload, "stream": True})
        assert r_st.status_code == 200
        sse = _parse_named_sse(r_st.text)
        ev_names = [name for name, _ in sse]
        assert ev_names[0] == "response.created"
        assert "response.output_text.delta" in ev_names
        assert "response.function_call_arguments.delta" in ev_names
        assert ev_names[-1] == "response.completed"
        done_payload = sse[-1][1]["response"]
        assert done_payload["output_text"].strip() == "Checking file."
        assert any(it["type"] == "function_call" and it["name"] == "read_file" for it in done_payload["output"])
    finally:
        app.state.runtime.close()


def test_p1_claude_code_anthropic_messages_simulation(tmp_path: Path):
    """Simulate Claude Code: x-api-key auth, /v1/messages/count_tokens, /v1/messages SSE + cache_control."""
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    cfg.server.api_key = "claude-local-key"
    be = _StrictThreadAffinityBackend(
        cfg,
        reply_text='Let me read it.\n<tool_call>{"name": "read_file", "arguments": {"path": "src/main.py"}}</tool_call>',
        stream_chunks=["Let me ", "read it.\n<tool_call>", '{"name": "read_file", "arguments": {"path": "src/main.py"}}</tool_call>'],
        matched_tokens=300,
    )
    app = create_app(be, cfg, model_name="qwen4-claude")
    anth_headers = {"x-api-key": "claude-local-key", "anthropic-version": "2023-06-01"}
    anth_payload = {
        "model": "qwen4-claude",
        "max_tokens": 1024,
        "system": [
            {"type": "text", "text": "You are Claude Code. " + ("Guideline. " * 40), "cache_control": {"type": "ephemeral"}},
        ],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file from disk",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
        "tool_choice": {"type": "auto"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Inspect the project codebase: " + ("module details " * 30),
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Reading file..."},
                    {"type": "tool_use", "id": "toolu_prev1", "name": "read_file", "input": {"path": "README.md"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_prev1", "content": "Project docs"},
                    {"type": "text", "text": "Now read src/main.py"},
                ],
            },
        ],
    }
    try:
        client = TestClient(app)

        # Auth rejects missing x-api-key
        assert client.post("/v1/messages", json=anth_payload).status_code == 401

        # count_tokens works with x-api-key
        r_cnt = client.post("/v1/messages/count_tokens", headers=anth_headers, json=anth_payload)
        assert r_cnt.status_code == 200
        assert r_cnt.json()["input_tokens"] > 300

        # Non-streaming /v1/messages
        r_ns = client.post("/v1/messages", headers=anth_headers, json={**anth_payload, "stream": False})
        assert r_ns.status_code == 200
        body = r_ns.json()
        assert body["type"] == "message"
        assert body["stop_reason"] == "tool_use"
        assert body["usage"]["cache_read_input_tokens"] == 300
        tool_blocks = [b for b in body["content"] if b["type"] == "tool_use"]
        assert len(tool_blocks) == 1
        assert tool_blocks[0]["name"] == "read_file"
        assert tool_blocks[0]["input"] == {"path": "src/main.py"}
        # cache_control breakpoints produced multi-level boundaries
        assert be.last_prefix_boundaries is not None and len(be.last_prefix_boundaries) >= 2

        # Streaming SSE /v1/messages
        r_st = client.post("/v1/messages", headers=anth_headers, json={**anth_payload, "stream": True})
        assert r_st.status_code == 200
        sse = _parse_named_sse(r_st.text)
        ev_names = [name for name, _ in sse]
        assert ev_names[0] == "message_start"
        assert "content_block_start" in ev_names
        assert "content_block_delta" in ev_names
        assert "message_delta" in ev_names
        assert ev_names[-1] == "message_stop"
        # Verify both text_delta and input_json_delta were emitted
        deltas = [d["delta"]["type"] for name, d in sse if name == "content_block_delta"]
        assert "text_delta" in deltas and "input_json_delta" in deltas
        msg_delta = [d for name, d in sse if name == "message_delta"][-1]
        assert msg_delta["delta"]["stop_reason"] == "tool_use"
        assert msg_delta["usage"]["cache_read_input_tokens"] == 300
    finally:
        app.state.runtime.close()


# ---------------------------------------------------------------------------
# P1 (Hybrid Cache) & P2 (Memory Pressure Guard) Scheduler Tests
# ---------------------------------------------------------------------------


class _FakeHybridLayer:
    """Minimal non-truncatable stateful layer handled by built-in GenericStateCodec."""

    def __init__(self, state_arr: Optional[np.ndarray] = None) -> None:
        arr = state_arr if state_arr is not None else np.zeros((4, 16), dtype=np.float32)
        self.state = [arr]

    @property
    def nbytes(self) -> int:
        return sum(int(a.nbytes) for a in self.state)


def test_p1_hybrid_prefix_guard_survives_gc_and_recovers_diverged_agent_prompt(tmp_path: Path):
    """If a hybrid model prompt diverges at token 10K (before 12K system end), prefix_guard at 8K must hit!"""
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    cfg.ssd.block_tokens = 256
    sched = TieredCacheScheduler(cfg, as_mlx=False)
    try:
        fp = "h" * 64
        shared_prefix = [100 + (i % 97) for i in range(10000)]
        prompt_a = shared_prefix + [500 + (i % 50) for i in range(3000)]  # 13,000 tokens

        # Simulate periodic prefix_guard checkpoints saved at 4096 and 8192, then turn_end at 13000
        for cut, kind in ((4096, "prefix_guard"), (8192, "prefix_guard"), (12000, "system_prompt"), (13000, "turn_end")):
            sched.register_hot_session("sess-a", fp, prompt_a[:cut], [_FakeHybridLayer(np.full((4, 16), cut, dtype=np.float32))])
            sched.persist_session("sess-a", boundary_kind=kind, gc_old_checkpoints=(kind == "turn_end"))

        # Evict sess-a to SSD
        sched.evict_hot_session("sess-a", persist=False)

        # New WorkBuddy workspace diverges at token 10,000 (BEFORE the 12,000 system_prompt!)
        prompt_b = shared_prefix + [900 + (i % 33) for i in range(2500)]
        res = sched.restore_prefix(
            session_id="sess-b",
            model_fp=fp,
            token_ids=prompt_b,
            make_empty_cache_fn=lambda: [_FakeHybridLayer()],
        )
        assert res.source == "ssd"
        assert res.matched_tokens == 8192  # Recovered 8192 tokens via prefix_guard instead of 0!
        assert res.prompt_cache is not None
        assert float(res.prompt_cache[0].state[0][0, 0]) == 8192.0
    finally:
        sched.close()


def test_p2_proactive_prefill_eviction_and_post_turn_pressure_guard(tmp_path: Path, monkeypatch):
    """P2: Large prefills evict idle hot sessions to SSD before running; CRITICAL evicts post-turn too."""
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    clear_calls = 0

    def _on_evict() -> None:
        nonlocal clear_calls
        clear_calls += 1

    sched = TieredCacheScheduler(cfg, on_ram_evict=_on_evict, as_mlx=False)
    try:
        fp = "p" * 64
        for sid in ("idle-1", "idle-2", "active"):
            sched.register_hot_session(sid, fp, [1, 2, 3, 4], [_FakeHybridLayer()])
        assert len(sched._hot_pool) == 3

        # 1. Proactive prefill guard on large incoming prompt (>= 2048 tokens)
        monkeypatch.setattr("localkvflash.core.scheduler.get_memory_pressure", lambda: MemoryPressureLevel.NORMAL)
        info = sched.prepare_for_prefill("active", incoming_prefill_tokens=4096)
        assert info["reclaimed"] is True
        assert info["evicted_sessions"] == 2
        assert list(sched._hot_pool.keys()) == ["active"]
        assert clear_calls >= 1

        # 2. Post-turn guard under CRITICAL pressure evicts even active session once persisted
        sched.persist_session("active", boundary_kind="turn_end")
        monkeypatch.setattr("localkvflash.core.scheduler.get_memory_pressure", lambda: MemoryPressureLevel.CRITICAL)
        ev = sched.post_turn_pressure_guard("active", persisted=True)
        assert ev == 1
        assert len(sched._hot_pool) == 0
    finally:
        sched.close()


def test_p1_gemini_cli_native_api_simulation(tmp_path: Path):
    """Simulate Gemini CLI & Google GenAI SDK: x-goog-api-key / ?key=, /v1beta/models/*, tools, SSE."""
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    cfg.server.api_key = "gem-local-key"
    be = _StrictThreadAffinityBackend(
        cfg,
        reply_text='Inspecting code.\n<tool_call>{"name": "read_file", "arguments": {"path": "server.py"}}</tool_call>',
        stream_chunks=["Inspecting ", "code.\n<tool_call>", '{"name": "read_file", "arguments": {"path": "server.py"}}</tool_call>'],
        matched_tokens=400,
    )
    app = create_app(be, cfg, model_name="qwen4-gemini")
    gem_headers = {"x-goog-api-key": "gem-local-key"}
    gem_payload = {
        "systemInstruction": {
            "parts": [{"text": "You are Gemini CLI coding agent. " + ("Rule. " * 40)}],
        },
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "read_file",
                        "description": "Read a workspace file",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {"path": {"type": "STRING"}},
                            "required": ["path"],
                        },
                    }
                ]
            }
        ],
        "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
        "generationConfig": {"maxOutputTokens": 512, "temperature": 0.1, "topP": 0.9},
        "contents": [
            {"role": "user", "parts": [{"text": "Check README.md"}]},
            {
                "role": "model",
                "parts": [
                    {"text": "Reading README.md"},
                    {"functionCall": {"name": "read_file", "args": {"path": "README.md"}}},
                ],
            },
            {
                "role": "user",
                "parts": [
                    {"functionResponse": {"name": "read_file", "response": {"content": "# Docs"}}},
                    {"text": "Now inspect server.py"},
                ],
            },
        ],
    }
    try:
        client = TestClient(app)

        # Auth rejects missing key
        assert client.get("/v1beta/models").status_code == 401

        # Auth accepts both x-goog-api-key header AND ?key= query param
        r_list = client.get("/v1beta/models", headers=gem_headers)
        assert r_list.status_code == 200
        assert r_list.json()["models"][0]["name"] == "models/qwen4-gemini"

        r_get = client.get("/v1beta/models/gemini-2.5-pro?key=gem-local-key")
        assert r_get.status_code == 200
        assert "streamGenerateContent" in r_get.json()["supportedGenerationMethods"]

        # :countTokens
        r_cnt = client.post(
            "/v1beta/models/gemini-2.5-pro:countTokens",
            headers=gem_headers,
            json=gem_payload,
        )
        assert r_cnt.status_code == 200
        assert r_cnt.json()["totalTokens"] > 300

        # Non-streaming :generateContent + uppercase JSON schema normalization
        r_gen = client.post(
            "/v1beta/models/gemini-2.5-pro:generateContent",
            headers=gem_headers,
            json=gem_payload,
        )
        assert r_gen.status_code == 200
        body = r_gen.json()
        assert be.last_tools is not None
        assert be.last_tools[0]["function"]["parameters"]["type"] == "object"
        assert be.last_tools[0]["function"]["parameters"]["properties"]["path"]["type"] == "string"
        cand = body["candidates"][0]
        assert cand["finishReason"] == "STOP"
        parts = cand["content"]["parts"]
        assert any(p.get("text") == "Inspecting code." for p in parts)
        fc_parts = [p["functionCall"] for p in parts if "functionCall" in p]
        assert len(fc_parts) == 1
        assert fc_parts[0]["name"] == "read_file"
        assert fc_parts[0]["args"] == {"path": "server.py"}
        assert body["usageMetadata"]["cachedContentTokenCount"] == 400

        # Streaming SSE :streamGenerateContent?alt=sse (what Gemini CLI & google-genai SDK use)
        r_sse = client.post(
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
            headers=gem_headers,
            json=gem_payload,
        )
        assert r_sse.status_code == 200
        chunks = [
            json.loads(line[5:].strip())
            for line in r_sse.text.splitlines()
            if line.startswith("data:")
        ]
        assert len(chunks) >= 2
        streamed_text = "".join(
            p.get("text", "")
            for ch in chunks
            for p in ch["candidates"][0]["content"]["parts"]
        )
        streamed_fcs = [
            p["functionCall"]
            for ch in chunks
            for p in ch["candidates"][0]["content"]["parts"]
            if "functionCall" in p
        ]
        assert streamed_text.strip() == "Inspecting code."
        assert len(streamed_fcs) == 1 and streamed_fcs[0]["name"] == "read_file"
        assert chunks[-1]["candidates"][0]["finishReason"] == "STOP"
        assert chunks[-1]["usageMetadata"]["cachedContentTokenCount"] == 400

        # Raw JSON array fallback (:streamGenerateContent without alt=sse)
        r_arr = client.post(
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent?key=gem-local-key",
            json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        )
        assert r_arr.status_code == 200
        arr_body = r_arr.json()
        assert isinstance(arr_body, list) and len(arr_body) >= 1
        assert arr_body[-1]["candidates"][0]["finishReason"] == "STOP"
    finally:
        app.state.runtime.close()


def test_p0_sse_prefill_keepalive_prevents_client_idle_timeout(tmp_path: Path, monkeypatch):
    """During long 32K+ prefills, all SSE endpoints must emit `: keep-alive` comments without corrupting JSON."""
    monkeypatch.setenv("LKVF_SSE_KEEPALIVE_SECONDS", "0.05")
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    be = _StrictThreadAffinityBackend(
        cfg,
        stream_chunks=["hello ", "world"],
        chunk_delay=0.14,  # Exceeds 0.05s keep-alive threshold to trigger >= 2 heartbeats
    )
    app = create_app(be, cfg, model_name="qwen4-keepalive")
    try:
        client = TestClient(app)

        # 1. OpenAI Chat Completions SSE
        r_chat = client.post(
            "/v1/chat/completions",
            json={"model": "qwen4-keepalive", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_chat.status_code == 200
        assert ": keep-alive" in r_chat.text
        chat_evs = [
            json.loads(line[5:].strip())
            for line in r_chat.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        assert "".join(e["choices"][0]["delta"].get("content", "") for e in chat_evs) == "hello world"

        # 2. Gemini SSE (:streamGenerateContent?alt=sse)
        r_gem = client.post(
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
            json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        )
        assert r_gem.status_code == 200
        assert ": keep-alive" in r_gem.text
        gem_evs = [
            json.loads(line[5:].strip())
            for line in r_gem.text.splitlines()
            if line.startswith("data:")
        ]
        assert "".join(
            p.get("text", "") for e in gem_evs for p in e["candidates"][0]["content"]["parts"]
        ) == "hello world"

        # 3. Raw JSON array Gemini fallback must NOT contain SSE `: keep-alive` comments
        r_gem_raw = client.post(
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent",
            json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        )
        assert r_gem_raw.status_code == 200
        assert ": keep-alive" not in r_gem_raw.text
        assert isinstance(r_gem_raw.json(), list)
    finally:
        app.state.runtime.close()


def test_p1_qwen4_tool_calls_string_arguments_normalized_to_dict():
    """OpenAI sends tool_calls[].function.arguments as JSON str; Qwen4 Jinja2 requires a dict."""
    from localkvflash.server.tool_parser import normalize_messages_for_chat_template

    msgs = [
        {"role": "user", "content": "Read foo.py"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "foo.py", "limit": 50}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "noop", "arguments": ""},
                },
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "broken", "arguments": "{not-json"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
    ]
    norm = normalize_messages_for_chat_template(msgs)
    # Original input must NOT be mutated
    assert isinstance(msgs[1]["tool_calls"][0]["function"]["arguments"], str)
    # Normalized arguments are all Python dicts (mapping) as required by Qwen4 Jinja2 template
    tcs = norm[1]["tool_calls"]
    assert tcs[0]["function"]["arguments"] == {"path": "foo.py", "limit": 50}
    assert tcs[1]["function"]["arguments"] == {}
    assert tcs[2]["function"]["arguments"] == {"raw": "{not-json"}
