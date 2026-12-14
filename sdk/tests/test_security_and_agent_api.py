"""Tests for OpenAI Agent tool calling, stop sequences, security hardening, and GGUF native chat templates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from fastapi.testclient import TestClient

from localkvflash.backends.base import CacheBackend, GenerationMetrics, GenerationResult
from localkvflash.backends.llama_cpp_backend import LlamaCppBackend
from localkvflash.config import LFConfig
from localkvflash.core.scheduler import TieredCacheScheduler
from localkvflash.server.api import create_app
from localkvflash.server.tool_parser import (
    StopSequenceFilter,
    apply_stop_sequences,
    extract_tool_calls,
    prepare_tools_for_prompt,
)

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


class _ConfigurableBackend(CacheBackend):
    name = "configurable-dummy"

    def __init__(self, cfg: LFConfig, reply_text: str = "ok", stream_chunks: Optional[list[str]] = None) -> None:
        self.scheduler = TieredCacheScheduler(cfg, as_mlx=False)
        self.reply_text = reply_text
        self.stream_chunks = stream_chunks if stream_chunks is not None else [reply_text]
        self.last_messages: list[dict[str, Any]] = []
        self.last_tools: Optional[list[dict[str, Any]]] = None
        self.last_max_tokens: Optional[int] = None

    def load(self, model_path: str) -> None:
        pass

    def model_fingerprint(self) -> str:
        return "a" * 64

    def make_empty_cache(self) -> list[Any]:
        return []

    def clear_device_cache(self) -> None:
        pass

    def active_memory_bytes(self) -> int:
        return 1024 * 1024

    def encode_messages(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = True,
        tools: Optional[Sequence[dict[str, Any]]] = None,
    ) -> list[int]:
        self.last_messages = [dict(m) for m in messages]
        self.last_tools = list(tools) if tools else None
        return [1, 2, 3, 4, 5]

    def encode_text(self, text: str) -> list[int]:
        return [10, 11, 12]

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return self.reply_text

    def _metrics(self, sid: str) -> GenerationMetrics:
        return GenerationMetrics(
            session_id=sid,
            restore_source="ram",
            total_prompt_tokens=5,
            matched_tokens=0,
            prefill_tokens=5,
            decode_tokens=8,
            restore_io_seconds=0.0,
            restore_decode_seconds=0.0,
            prefill_seconds=0.01,
            ttft_seconds=0.01,
            decode_seconds=0.08,
            decode_tps=100.0,
            bytes_read=0,
            active_memory_bytes=1024 * 1024,
        )

    def generate(self, session_id: str, prompt_tokens: Sequence[int], **kwargs: Any) -> GenerationResult:
        self.last_max_tokens = kwargs.get("max_tokens")
        return GenerationResult(text=self.reply_text, token_ids=[1, 2], metrics=self._metrics(session_id))

    def stream_generate(
        self, session_id: str, prompt_tokens: Sequence[int], **kwargs: Any
    ) -> Iterator[tuple[str, Optional[GenerationMetrics]]]:
        self.last_max_tokens = kwargs.get("max_tokens")
        for c in self.stream_chunks:
            yield c, None
        yield "", self._metrics(session_id)


# ---------------------------------------------------------------------------
# 1. Security Hardening Tests (CORS, CSRF, DNS Rebinding, Secret Masking, Paths)
# ---------------------------------------------------------------------------


def test_security_cors_dns_rebinding_secret_masking_and_cache_dir(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("localkvflash.server.api.save_config", lambda cfg: tmp_path / "config.toml")
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    cfg.server.host = "127.0.0.1"
    cfg.server.api_key = "super-secret-key"
    cfg.server.cors_origins = ["https://trusted-ui.local"]
    be = _ConfigurableBackend(cfg)
    try:
        app = create_app(be, cfg, model_name="sec-model")
        client = TestClient(app)

        # HTTP security headers always attached
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.headers.get("x-content-type-options") == "nosniff"
        assert r_health.headers.get("x-frame-options") == "DENY"
        assert r_health.headers.get("referrer-policy") == "no-referrer"

        # CORS: localhost allowed, configured origin allowed, evil origin rejected
        r_local = client.options(
            "/v1/models",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert r_local.headers.get("access-control-allow-origin") == "http://localhost:3000"

        r_trusted = client.options(
            "/v1/models",
            headers={
                "Origin": "https://trusted-ui.local",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert r_trusted.headers.get("access-control-allow-origin") == "https://trusted-ui.local"

        r_evil_cors = client.options(
            "/v1/models",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert r_evil_cors.headers.get("access-control-allow-origin") is None

        auth = {"Authorization": "Bearer super-secret-key"}

        # /lkvf/* management API blocks cross-origin requests (CSRF)
        r_csrf = client.get("/lkvf/status", headers={**auth, "Origin": "https://evil.example"})
        assert r_csrf.status_code == 403

        r_sec_fetch = client.get("/lkvf/status", headers={**auth, "Sec-Fetch-Site": "cross-site"})
        assert r_sec_fetch.status_code == 403

        # /lkvf/* blocks non-loopback Host header (DNS Rebinding)
        r_rebind = client.get("/lkvf/status", headers={**auth, "Host": "attacker.example:8100"})
        assert r_rebind.status_code == 403

        # Loopback & trusted origin succeed
        r_ok = client.get("/lkvf/status", headers={**auth, "Origin": "http://127.0.0.1:8100"})
        assert r_ok.status_code == 200

        # GET /lkvf/config masks api_key and exposes api_key_set
        r_cfg = client.get("/lkvf/config", headers=auth)
        assert r_cfg.status_code == 200
        srv = r_cfg.json()["server"]
        assert srv["api_key"] == "***"
        assert srv["api_key_set"] is True

        # POST /lkvf/config ignores unchanged "***" sentinel and preserves key
        r_patch_noop = client.post(
            "/lkvf/config",
            headers=auth,
            json={"values": {"server.api_key": "***"}},
        )
        assert r_patch_noop.status_code == 200
        assert cfg.server.api_key == "super-secret-key"

        # POST /lkvf/config rejects dangerous cache directories (/, ~)
        for bad_dir in ("/", str(Path.home())):
            r_bad = client.post(
                "/lkvf/config",
                headers=auth,
                json={"values": {"ssd.cache_dir": bad_dir}},
            )
            assert r_bad.status_code == 400
    finally:
        be.scheduler.close()


# ---------------------------------------------------------------------------
# 2. Tool Parser & Stop Sequence Unit Tests (Multi-Family)
# ---------------------------------------------------------------------------


def test_tool_parser_all_model_families_and_stop_sequences():
    allowed = {"get_weather", "read_file"}

    # Qwen JSON format
    clean, calls = extract_tool_calls(
        'Thinking...\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>',
        allowed,
    )
    assert clean == "Thinking..."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Tokyo"}

    # Qwen XML <function=...> format
    clean, calls = extract_tool_calls(
        "<tool_call><function=read_file><parameter=path>src/main.py</parameter><parameter=limit>20</parameter></function></tool_call>",
        allowed,
    )
    assert clean == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "src/main.py", "limit": 20}

    # Mistral [TOOL_CALLS]
    _, calls = extract_tool_calls(
        '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Paris"}}]',
        allowed,
    )
    assert len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"

    # Llama 3.1 <|python_tag|>
    _, calls = extract_tool_calls(
        '<|python_tag|>{"name": "get_weather", "parameters": {"city": "Berlin"}}',
        allowed,
    )
    assert len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]) == {"city": "Berlin"}

    # Gemma 4 <|call:func{...}|> with Gemma quote syntax
    _, calls = extract_tool_calls(
        '<|call:get_weather{city:<|"|>Osaka<|"|>}|>',
        allowed,
    )
    assert len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]) == {"city": "Osaka"}

    # Stop sequence filtering across chunk boundaries
    truncated, hit = apply_stop_sequences("hello STOP world", ["STOP", "END"])
    assert truncated == "hello " and hit is True

    flt = StopSequenceFilter(["</tool>", "STOP"])
    out: list[str] = []
    stopped = False
    for ch in ["abc ", "ST", "OP", " ignored"]:
        seg, is_stop = flt.push(ch)
        if seg:
            out.append(seg)
        if is_stop:
            stopped = True
            break
    assert stopped is True
    assert "".join(out) == "abc "

    # tool_choice="none" strips tools; forced dict narrows to single tool
    _, t_none, names_none = prepare_tools_for_prompt([{"role": "user", "content": "hi"}], [WEATHER_TOOL], "none")
    assert t_none is None and names_none == set()

    msgs_forced, t_forced, names_forced = prepare_tools_for_prompt(
        [{"role": "user", "content": "hi"}],
        [WEATHER_TOOL],
        {"type": "function", "function": {"name": "get_weather"}},
    )
    assert t_forced is not None and names_forced == {"get_weather"}
    assert "get_weather" in msgs_forced[0]["content"]


# ---------------------------------------------------------------------------
# 3. End-to-End OpenAI Agent Endpoints (Tools, Streaming SSE, Stop, Completions)
# ---------------------------------------------------------------------------


def test_openai_agent_tools_nonstream_stream_stop_and_completions(tmp_path: Path):
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    tool_reply = 'Let me check.\n<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>'
    be = _ConfigurableBackend(
        cfg,
        reply_text=tool_reply,
        stream_chunks=["Let me ", "check.\n<to", 'ol_call>{"name": "get_weather", ', '"arguments": {"city": "Tokyo"}}</tool_call>'],
    )
    try:
        app = create_app(be, cfg, model_name="qwen4-agent")
        client = TestClient(app)

        # Non-streaming tool call + max_completion_tokens + assistant null content message
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen4-agent",
                "session_id": "agent-1",
                "max_completion_tokens": 128,
                "tools": [WEATHER_TOOL],
                "tool_choice": "auto",
                "messages": [
                    {"role": "user", "content": "Weather in Tokyo?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_prev",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_prev", "name": "get_weather", "content": "22C sunny"},
                    {"role": "user", "content": "Check again"},
                ],
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert be.last_max_tokens == 128
        assert be.last_tools is not None and len(be.last_tools) == 1
        choice = body["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["content"] == "Let me check."
        assert len(choice["message"]["tool_calls"]) == 1
        assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"

        # Streaming SSE tool call + stream_options.include_usage (splits <tool_call across chunks!)
        r_s = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen4-agent",
                "session_id": "agent-stream",
                "stream": True,
                "stream_options": {"include_usage": True},
                "tools": [WEATHER_TOOL],
                "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            },
        )
        assert r_s.status_code == 200
        events = [
            json.loads(line[5:].strip())
            for line in r_s.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        streamed_content = "".join(
            ev["choices"][0]["delta"].get("content", "") for ev in events
        )
        streamed_tool_calls = [
            tc
            for ev in events
            for tc in (ev["choices"][0]["delta"].get("tool_calls") or [])
        ]
        assert "<tool_call>" not in streamed_content
        assert streamed_content.strip() == "Let me check."
        assert len(streamed_tool_calls) == 1
        assert streamed_tool_calls[0]["function"]["name"] == "get_weather"
        assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
        assert events[-1]["usage"]["total_tokens"] == 13

        # Stop sequence truncation (non-stream + stream)
        be.reply_text = "alpha beta STOP gamma"
        be.stream_chunks = ["alpha ", "beta ST", "OP gamma"]
        r_stop = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen4-agent",
                "stop": ["STOP"],
                "messages": [{"role": "user", "content": "say alpha"}],
            },
        )
        assert r_stop.status_code == 200
        assert r_stop.json()["choices"][0]["message"]["content"] == "alpha beta "

        r_stop_s = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen4-agent",
                "stream": True,
                "stop": "STOP",
                "messages": [{"role": "user", "content": "say alpha"}],
            },
        )
        assert r_stop_s.status_code == 200
        s_events = [
            json.loads(line[5:].strip())
            for line in r_stop_s.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        assert "".join(e["choices"][0]["delta"].get("content", "") for e in s_events) == "alpha beta "
        assert s_events[-1]["choices"][0]["finish_reason"] == "stop"

        # Legacy / FIM /v1/completions endpoint
        be.reply_text = "return a + b\n# END\nmore"
        r_cmpl = client.post(
            "/v1/completions",
            json={"model": "qwen4-agent", "prompt": "def add(a, b):\n    ", "stop": ["# END"]},
        )
        assert r_cmpl.status_code == 200
        assert r_cmpl.json()["object"] == "text_completion"
        assert r_cmpl.json()["choices"][0]["text"] == "return a + b\n"
    finally:
        be.scheduler.close()


# ---------------------------------------------------------------------------
# 4. GGUF Native Jinja2 Chat Template & Architecture Fallback Tests
# ---------------------------------------------------------------------------


class _FakeLlama:
    def __init__(self, metadata: dict[str, Any], bos_text: str = "") -> None:
        self.metadata = metadata
        self._bos_text = bos_text
        self.last_tokenized_text: str = ""
        self.last_add_bos: Optional[bool] = None

    def token_bos(self) -> int:
        return 1 if self._bos_text else -1

    def token_eos(self) -> int:
        return 2

    def detokenize(self, toks: list[int], special: bool = False) -> bytes:
        if toks == [1]:
            return self._bos_text.encode("utf-8")
        return b"</s>"

    def tokenize(self, data: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
        self.last_tokenized_text = data.decode("utf-8")
        self.last_add_bos = add_bos
        return [1, 2, 3]


def test_gguf_native_jinja_template_double_bos_and_arch_fallbacks(tmp_path: Path):
    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    be = LlamaCppBackend(cfg)
    try:
        # 1. Native GGUF Jinja2 template with explicit BOS + tools
        llama_tmpl = (
            "{{ bos_token }}"
            "{% if tools %}TOOLS:{{ tools|length }}|{% endif %}"
            "{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>{{ m['content'] }}<|eot_id|>{% endfor %}"
            "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>{% endif %}"
        )
        fake = _FakeLlama(
            metadata={"tokenizer.chat_template": llama_tmpl, "general.architecture": "llama"},
            bos_text="<|begin_of_text|>",
        )
        be.llm = fake
        be.encode_messages([{"role": "user", "content": "hi"}], add_generation_prompt=True, tools=[WEATHER_TOOL])
        assert fake.last_tokenized_text.startswith("<|begin_of_text|>TOOLS:1|<|start_header_id|>user")
        # Must NOT prepend a second BOS when rendered template already starts with bos_token
        assert fake.last_add_bos is False

        # 2. Fallback when no chat_template exists: Gemma architecture
        fake_gemma = _FakeLlama(metadata={"general.architecture": "gemma2", "general.name": "Gemma-2-9B"})
        be.llm = fake_gemma
        be._compiled_chat_template = None
        be.encode_messages([{"role": "user", "content": "hello"}], add_generation_prompt=True)
        assert "<start_of_turn>user\nhello<end_of_turn>" in fake_gemma.last_tokenized_text
        assert fake_gemma.last_tokenized_text.endswith("<start_of_turn>model\n")
        assert "<|im_start|>" not in fake_gemma.last_tokenized_text

        # 3. Fallback when no chat_template exists: Llama 3 architecture
        fake_l3 = _FakeLlama(metadata={"general.architecture": "llama", "general.name": "Llama-3.1-8B-Instruct"})
        be.llm = fake_l3
        be.encode_messages([{"role": "user", "content": "hi"}], add_generation_prompt=True)
        assert fake_l3.last_tokenized_text.startswith("<|begin_of_text|><|start_header_id|>user<|end_header_id|>")
        assert fake_l3.last_add_bos is False

        # 4. Fallback when no chat_template exists: Mistral architecture
        fake_mis = _FakeLlama(metadata={"general.architecture": "mistral", "general.name": "Mistral-7B-Instruct"})
        be.llm = fake_mis
        be.encode_messages(
            [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "hi"}],
            add_generation_prompt=True,
        )
        assert "[INST] Be brief\n\nhi [/INST]" in fake_mis.last_tokenized_text
    finally:
        be.scheduler.close()
