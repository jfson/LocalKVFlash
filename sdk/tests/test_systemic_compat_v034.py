"""Systemic cross-family & fast-hardware regression tests (Issue #1 root-cause suite).

Covers all 4 architectural layers refactored for universal compatibility:
  1. Performance Control: M5-Max-like fast-chip vanilla async_eval baseline calibration,
     severe net-negative fast circuit-breaking, and cross-request DrafterThroughputMemory.
  2. Dialogue / Reasoning Protocol: Multi-family reasoning extraction & streaming splitter
     (Gemma 4 `<|channel>thought...<channel|>`, Qwen/DeepSeek `<think>...</think>`,
     implicit open tag), plus `chat_template_kwargs` / `enable_thinking` / `reasoning_effort`
     end-to-end pass-through across Chat Completions, Responses, and Anthropic APIs.
  3. Built-in Drafter / MTP Discovery: Single source of truth across Qwen4 `mtp.*`,
     DeepSeek `nextn_predict_layers.*`, Gemma 4 `assistant.*`/`drafter.*`, and live modules.
  4. Clean-Env Dependency Pre-flight: Universal `mlx-lm` module diagnostics covering
     Gemma 4, Qwen4, and any future unreleased architecture.
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from fastapi.testclient import TestClient

from localkvflash.backends.accelerators.governor import (
    DrafterThroughputMemory,
    SpeculationGovernor,
)
from localkvflash.backends.accelerators.matcher import detect_builtin_mtp
from localkvflash.backends.accelerators.mtp import find_native_mtp_modules
from localkvflash.backends.accelerators.mtp_loader import detect_standalone_mtp_spec
from localkvflash.backends.base import CacheBackend, GenerationMetrics, GenerationResult
from localkvflash.backends.model_loader import (
    diagnose_model_dependencies,
    encode_messages_with_template,
)
from localkvflash.config import LFConfig
from localkvflash.core.scheduler import TieredCacheScheduler
from localkvflash.server.api import create_app
from localkvflash.server.reasoning_parser import (
    ReasoningStreamSplitter,
    extract_reasoning,
    resolve_thinking_controls,
)


# ---------------------------------------------------------------------------
# 1. Performance Control Layer: Severe Net-Negative Fast Break + Memory
# ---------------------------------------------------------------------------


def test_governor_fast_circuit_break_on_m5_max_gemma4_negative_draft():
    """Simulate M5 Max 128GB: vanilla 138.4 tok/s (7.22ms/tok) vs Gemma4 DFlash 95.5 tok/s (-31%)."""
    gov = SpeculationGovernor(
        initial_draft_len=15,  # e.g. block_size=16 z-lab DFlash
        min_draft_len=3,
        max_draft_len=15,
        cooldown_tokens=32,
        max_cooldown_tokens=1024,
        min_throughput_ratio=0.96,
        throughput_window=5,
    )
    # Seed true vanilla async_eval baseline: 7.22 ms/tok (~138.5 tok/s)
    gov.record_baseline_step(0.00722)
    gov.record_baseline_step(0.00722)
    assert gov.has_baseline
    assert 135.0 <= gov.baseline_tps <= 142.0

    # Window 1: DFlash produces 2.2 tok/cycle in 23 ms (~95.6 tok/s, -31% severe regression!)
    # Must drop straight from 15 -> 3 (min_draft_len) in ONE window instead of wasting 30+ cycles!
    for _ in range(5):
        gov.record(proposed=15, accepted=1, step_seconds=0.021)  # 2 / 0.021 = 95.2 tok/s
    assert gov.current_draft_len == 3

    # Window 2: Still net-negative at min_draft_len -> MUST trip circuit breaker immediately!
    for _ in range(5):
        gov.record(proposed=3, accepted=1, step_seconds=0.020)  # 100 tok/s < 138.5 * 0.96
    assert gov.circuit_breaks == 1
    assert gov.in_cooldown


def test_cross_request_throughput_memory_persists_negative_pair():
    """Persistent net-negative (model, drafter) pair starts in cooldown on subsequent requests."""
    mem = DrafterThroughputMemory()
    key = ("gemma4-26b-fp", "dflash", DrafterThroughputMemory.temp_bucket(1.0))

    # Simulate 2 consecutive requests where draft circuit-broke against 138 tok/s vanilla baseline
    for _ in range(2):
        gov = SpeculationGovernor(
            initial_draft_len=7,
            min_draft_len=3,
            max_draft_len=7,
            cooldown_tokens=32,
            max_cooldown_tokens=1024,
            min_throughput_ratio=0.96,
            throughput_window=5,
        )
        mem.seed(key, gov)
        if not gov.has_baseline:
            gov.record_baseline_step(0.0072)
            gov.record_baseline_step(0.0072)
        for _ in range(5):
            gov.record(proposed=7, accepted=1, step_seconds=0.022)
        for _ in range(5):
            gov.record(proposed=3, accepted=1, step_seconds=0.020)
        mem.update(key, gov, had_spec_steps=True)

    # Request 3 MUST inherit baseline AND start directly in cooldown (skipping negative speculation!)
    gov3 = SpeculationGovernor(
        initial_draft_len=7,
        min_draft_len=3,
        max_draft_len=7,
        cooldown_tokens=32,
        max_cooldown_tokens=1024,
        min_throughput_ratio=0.96,
        throughput_window=5,
    )
    seeded = mem.seed(key, gov3)
    assert seeded is True
    assert gov3.has_baseline
    assert gov3.baseline_tps > 130.0
    assert gov3.in_cooldown
    assert gov3.current_draft_len == 3
    assert gov3.should_speculate() is False


def test_engine_vanilla_calibration_ignores_tapped_overhead_and_breaks():
    """Verify SpeculativeEngine measures true vanilla async_eval baseline without tap distortion."""
    import pytest

    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx_lm.models.cache import KVCache

    from localkvflash.backends.accelerators.engine import Drafter, DraftProposal, SpeculativeEngine

    class _TinyModel(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.layers = [nn.Linear(hidden, hidden, bias=False)]
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def __call__(self, x: mx.array, cache: Any = None) -> mx.array:
            h = self.embed_tokens(x)
            for lyr in self.layers:
                h = lyr(h)
            if cache and cache[0] is not None:
                # Minimal cache offset tracking
                k = mx.zeros((1, 1, x.shape[1], 4), dtype=mx.float32)
                cache[0].update_and_fetch(k, k)
            return self.lm_head(h)

    class _SlowNetNegativeDrafter(Drafter):
        """Simulates a slow drafter whose propose() adds heavy wall-clock overhead and misses."""

        def __init__(self) -> None:
            super().__init__(name="slow_dflash", draft_precision="bf16")

        @property
        def mode(self) -> str:
            return "slow_dflash"

        def tap_layer_ids(self, target_model: Any) -> list[int]:
            return []

        def can_accelerate(self, target_model: Any, target_cache: list[Any]) -> bool:
            return True

        def make_governor(self) -> SpeculationGovernor:
            return SpeculationGovernor(
                initial_draft_len=5,
                min_draft_len=3,
                max_draft_len=5,
                cooldown_tokens=16,
                max_cooldown_tokens=128,
                min_throughput_ratio=0.96,
                throughput_window=3,
            )

        def begin_session(self, **kwargs: Any) -> dict[str, Any]:
            return {}

        def propose(self, session: Any, *, anchor_token: int, max_k: int, **kwargs: Any) -> DraftProposal:
            time.sleep(0.015)  # Slow draft: ~15ms vs <1ms vanilla tiny model -> guaranteed severe regression
            return DraftProposal(tokens=[(anchor_token + 1) % 32] * max_k)

        def on_commit(self, session: Any, **kwargs: Any) -> None:
            pass

    model = _TinyModel()
    mx.eval(model.parameters())
    cache = [KVCache()]
    drafter = _SlowNetNegativeDrafter()
    mem = DrafterThroughputMemory()

    out = list(
        SpeculativeEngine.run(
            drafter,
            target_model=model,
            target_cache=cache,
            prompt_tokens=[1, 2, 3],
            initial_hidden=None,
            first_token=mx.array(4, dtype=mx.int32),
            sample_fn=lambda lg: mx.argmax(lg[:, -1, :], axis=-1)[0],
            max_tokens=30,
            eos_token_ids=set(),
            temperature=0.0,
            throughput_memory=mem,
            memory_key="tiny-test-model",
        )
    )
    assert len(out) == 30
    assert drafter.stats.circuit_breaks >= 1
    assert drafter.stats.fallback_steps > 5
    rec = mem.get(("tiny-test-model", "slow_dflash", "greedy"))
    assert rec is not None and rec.net_negative_turns >= 1


# ---------------------------------------------------------------------------
# 2. Dialogue / Reasoning Protocol Layer: Multi-Family + Streaming + Template
# ---------------------------------------------------------------------------


def test_reasoning_parser_gemma4_qwen4_and_streaming_chunks():
    # Gemma 4 channel thought format (Issue #1 exact marker)
    gemma_raw = "<|channel>thought\nLet's compute 2+2 carefully.<channel|>\nThe answer is 4."
    r, v = extract_reasoning(gemma_raw)
    assert r == "Let's compute 2+2 carefully."
    assert v == "The answer is 4."
    assert "<|channel>thought" not in v and "<channel|>" not in v

    # Streaming fragmented across arbitrary 3-char chunks (splitting right through `<|channel>thought`)
    splitter = ReasoningStreamSplitter()
    r_chunks: list[str] = []
    v_chunks: list[str] = []
    for i in range(0, len(gemma_raw), 3):
        for kind, seg in splitter.push(gemma_raw[i : i + 3]):
            (r_chunks if kind == "reasoning" else v_chunks).append(seg)
    for kind, seg in splitter.flush():
        (r_chunks if kind == "reasoning" else v_chunks).append(seg)
    assert "".join(r_chunks) == "Let's compute 2+2 carefully."
    assert "".join(v_chunks) == "The answer is 4."

    # Implicit open tag (when chat_template pre-fills `<think>\n` in prompt)
    implicit_raw = "Internal chain of thought...</think>\nClean visible reply."
    r2, v2 = extract_reasoning(implicit_raw)
    assert r2 == "Internal chain of thought..."
    assert v2 == "Clean visible reply."

    # Thinking control normalization
    assert resolve_thinking_controls(chat_template_kwargs={"enable_thinking": False}) == {
        "enable_thinking": False
    }
    assert resolve_thinking_controls(reasoning_effort="none") == {
        "reasoning_effort": "none",
        "enable_thinking": False,
    }
    assert resolve_thinking_controls(anthropic_thinking={"type": "disabled"}) == {
        "enable_thinking": False
    }
    assert resolve_thinking_controls(enable_thinking=False, reasoning_effort="high") == {
        "reasoning_effort": "high",
        "enable_thinking": False,
    }


def test_gemma4_jinja_enable_thinking_template_passthrough(tmp_path: Path):
    """Simulate Gemma 4 chat_template.jinja with `enable_thinking` toggle."""
    jinja_tmpl = (
        "{% for m in messages %}<start_of_turn>{{ m.role }}\n{{ m.content }}<end_of_turn>\n{% endfor %}"
        "{% if add_generation_prompt %}<start_of_turn>model\n"
        "{% if enable_thinking is not defined or enable_thinking %}<|channel>thought\n{% endif %}"
        "{% endif %}"
    )
    (tmp_path / "chat_template.jinja").write_text(jinja_tmpl, encoding="utf-8")

    class _FakeTokenizer:
        bos_token = ""
        eos_token = ""
        chat_template = None

        def encode(self, s: str) -> list[int]:
            return [ord(c) for c in s]

    tok = _FakeTokenizer()
    msgs = [{"role": "user", "content": "hi"}]

    ids_on = encode_messages_with_template(
        tok, msgs, add_generation_prompt=True, chat_template_kwargs={"enable_thinking": True}, model_dir=tmp_path
    )
    ids_off = encode_messages_with_template(
        tok, msgs, add_generation_prompt=True, chat_template_kwargs={"enable_thinking": False}, model_dir=tmp_path
    )
    txt_on = "".join(chr(i) for i in ids_on)
    txt_off = "".join(chr(i) for i in ids_off)

    assert "<|channel>thought" in txt_on
    assert "<|channel>thought" not in txt_off


def test_api_gemma4_reasoning_no_leak_and_thinking_kwargs_passthrough(tmp_path: Path):
    """End-to-end FastAPI test: Gemma 4 thinking cleanly separated + kwargs passed to backend."""
    captured_kwargs: list[Optional[dict[str, Any]]] = []

    class _GemmaDummyBackend(CacheBackend):
        name = "dummy_gemma4"

        def __init__(self, cfg: LFConfig) -> None:
            self.scheduler = TieredCacheScheduler(cfg, as_mlx=False)

        def load(self, model_path: str) -> None:
            pass

        def model_fingerprint(self) -> str:
            return "g" * 64

        def make_empty_cache(self) -> list[Any]:
            return []

        def clear_device_cache(self) -> None:
            pass

        def active_memory_bytes(self) -> int:
            return 1024

        def encode_messages(
            self,
            messages: Sequence[dict[str, Any]],
            add_generation_prompt: bool = True,
            tools: Optional[Sequence[dict[str, Any]]] = None,
            chat_template_kwargs: Optional[dict[str, Any]] = None,
        ) -> list[int]:
            captured_kwargs.append(chat_template_kwargs)
            return [1, 2, 3, 4]

        def encode_text(self, text: str) -> list[int]:
            return [1, 2]

        def decode_tokens(self, token_ids: Sequence[int]) -> str:
            return ""

        def _metrics(self, sid: str) -> GenerationMetrics:
            return GenerationMetrics(
                session_id=sid,
                restore_source="miss",
                total_prompt_tokens=4,
                matched_tokens=0,
                prefill_tokens=4,
                decode_tokens=10,
                restore_io_seconds=0.0,
                restore_decode_seconds=0.0,
                prefill_seconds=0.01,
                ttft_seconds=0.02,
                decode_seconds=0.08,
                decode_tps=125.0,
                bytes_read=0,
                active_memory_bytes=1024,
            )

        def generate(self, session_id: str, prompt_tokens: Sequence[int], **kwargs: Any) -> GenerationResult:
            raw = "<|channel>thought\nCheck policy.<channel|>\nFinal clean answer."
            return GenerationResult(text=raw, token_ids=[1, 2], metrics=self._metrics(session_id))

        def stream_generate(
            self, session_id: str, prompt_tokens: Sequence[int], **kwargs: Any
        ) -> Iterator[tuple[str, Optional[GenerationMetrics]]]:
            for part in ["<|chan", "nel>thought\nStep 1.", "<chan", "nel|>\nHello ", "world!"]:
                yield part, None
            yield "", self._metrics(session_id)

    cfg = LFConfig()
    cfg.ssd.cache_dir = str(tmp_path / "cache")
    be = _GemmaDummyBackend(cfg)
    try:
        app = create_app(be, cfg, model_name="gemma-4-26b-a4b-it-4bit")
        client = TestClient(app)

        # 1. Non-streaming with chat_template_kwargs={"enable_thinking": False}
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemma-4-26b-a4b-it-4bit",
                "messages": [{"role": "user", "content": "test"}],
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        assert r.status_code == 200
        msg = r.json()["choices"][0]["message"]
        assert msg["content"] == "Final clean answer."
        assert msg["reasoning_content"] == "Check policy."
        assert "<|channel>thought" not in msg["content"]
        assert captured_kwargs[-1] == {"enable_thinking": False}

        # 2. Streaming with reasoning_effort="none"
        r_s = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemma-4-26b-a4b-it-4bit",
                "messages": [{"role": "user", "content": "stream test"}],
                "reasoning_effort": "none",
                "stream": True,
            },
        )
        assert r_s.status_code == 200
        assert captured_kwargs[-1] == {"reasoning_effort": "none", "enable_thinking": False}
        reasoning_out = []
        content_out = []
        for line in r_s.text.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            delta = chunk["choices"][0]["delta"]
            if "reasoning_content" in delta:
                reasoning_out.append(delta["reasoning_content"])
            if "content" in delta:
                content_out.append(delta["content"])
        assert "".join(reasoning_out) == "Step 1."
        assert "".join(content_out) == "Hello world!"

        # 3. OpenAI Responses API (/v1/responses — Codex CLI): both non-stream and SSE
        r_resp = client.post(
            "/v1/responses",
            json={"model": "gemma-4-26b-a4b-it-4bit", "input": "hi", "reasoning": {"effort": "low"}},
        )
        assert r_resp.status_code == 200
        body_resp = r_resp.json()
        assert body_resp["output_text"] == "Final clean answer."
        assert "<|channel>thought" not in body_resp["output_text"]
        assert any(it.get("type") == "reasoning" for it in body_resp["output"])

        r_resp_s = client.post(
            "/v1/responses",
            json={"model": "gemma-4-26b-a4b-it-4bit", "input": "hi", "stream": True},
        )
        assert r_resp_s.status_code == 200
        assert "<|channel>thought" not in r_resp_s.text
        assert "Hello " in r_resp_s.text

        # 4. Anthropic Messages API (/v1/messages — Claude Code): native thinking block + thinking_delta
        r_anth = client.post(
            "/v1/messages",
            json={
                "model": "gemma-4-26b-a4b-it-4bit",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_anth.status_code == 200
        anth_blocks = r_anth.json()["content"]
        assert anth_blocks[0] == {"type": "thinking", "thinking": "Check policy."}
        assert anth_blocks[1] == {"type": "text", "text": "Final clean answer."}

        r_anth_s = client.post(
            "/v1/messages",
            json={
                "model": "gemma-4-26b-a4b-it-4bit",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        assert r_anth_s.status_code == 200
        assert "thinking_delta" in r_anth_s.text
        assert "<|channel>thought" not in r_anth_s.text

        # 5. Google Gemini Native API (/v1beta/models/* — Gemini CLI): thinkingConfig + thought part
        r_gem = client.post(
            "/v1beta/models/gemma-4-26b-a4b-it-4bit:generateContent",
            json={
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "generationConfig": {"thinkingConfig": {"thinkingBudget": 0}},
            },
        )
        assert r_gem.status_code == 200
        assert captured_kwargs[-1] == {"enable_thinking": False}
        gem_parts = r_gem.json()["candidates"][0]["content"]["parts"]
        assert {"text": "Check policy.", "thought": True} in gem_parts
        assert {"text": "Final clean answer."} in gem_parts

        r_gem_s = client.post(
            "/v1beta/models/gemma-4-26b-a4b-it-4bit:streamGenerateContent?alt=sse",
            json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        )
        assert r_gem_s.status_code == 200
        assert '"thought": true' in r_gem_s.text
        assert "<|channel>thought" not in r_gem_s.text

        # 6. Ollama /api/chat: native message.thinking, zero leakage into message.content
        r_oll = client.post(
            "/api/chat",
            json={
                "model": "gemma-4-26b-a4b-it-4bit",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            },
        )
        assert r_oll.status_code == 200
        oll_msg = r_oll.json()["message"]
        assert oll_msg["content"] == "Final clean answer."
        assert oll_msg["thinking"] == "Check policy."

        # 7. Prompt-open implicit reasoning tag (template appended `<|channel>thought\n` in prompt)
        be.decode_tokens = lambda ids: "<start_of_turn>model\n<|channel>thought\n"  # type: ignore[method-assign]
        be.generate = lambda session_id, prompt_tokens, **kw: GenerationResult(  # type: ignore[method-assign]
            text="Implicit thinking body.<channel|>\nClean reply after implicit open.",
            token_ids=[1, 2],
            metrics=be._metrics(session_id),
        )
        r_imp = client.post(
            "/v1/chat/completions",
            json={"model": "gemma-4-26b-a4b-it-4bit", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_imp.status_code == 200
        imp_msg = r_imp.json()["choices"][0]["message"]
        assert imp_msg["reasoning_content"] == "Implicit thinking body."
        assert imp_msg["content"] == "Clean reply after implicit open."
    finally:
        be.scheduler.close()


# ---------------------------------------------------------------------------
# 3. Built-in Drafter / MTP Discovery: Unified Single Source of Truth
# ---------------------------------------------------------------------------


def test_unified_builtin_drafter_discovery_covers_gemma4_and_single_shard(tmp_path: Path):
    # Case A: Gemma 4 checkpoint with embedded `assistant.*` Q-only drafter in index.json
    gemma_dir = tmp_path / "gemma-4-26b-with-assistant"
    gemma_dir.mkdir()
    (gemma_dir / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "text_config": {"num_hidden_layers": 30}}),
        encoding="utf-8",
    )
    (gemma_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
                    "assistant.pre_projection.weight": "model-00002.safetensors",
                    "assistant.post_projection.weight": "model-00002.safetensors",
                    "assistant.layers.0.self_attn.q_proj.weight": "model-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    spec = detect_standalone_mtp_spec(gemma_dir, base_num_layers=30)
    assert spec is not None
    assert spec.paradigm == "q_only_assistant"
    assert detect_builtin_mtp(gemma_dir) is True

    # Case B: Single-shard safetensors (no index.json) with built-in drafter weights
    single_dir = tmp_path / "single-shard-gemma4"
    single_dir.mkdir()
    (single_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    hdr = json.dumps(
        {
            "drafter.pre_projection.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]},
            "drafter.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [64, 96]},
        }
    ).encode("utf-8")
    (single_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 96)
    assert detect_builtin_mtp(single_dir) is True

    # Case C: Live model exposing `.drafter` attribute (e.g. Gemma 4 MLX port)
    class _FakeGemmaPort:
        def __init__(self) -> None:
            self.drafter = lambda h, e, cache=None: (h, h)

    mods = find_native_mtp_modules(_FakeGemmaPort())
    assert len(mods) == 1


# ---------------------------------------------------------------------------
# 4. Clean-Env Dependency Pre-flight: Universal mlx-lm Module Check
# ---------------------------------------------------------------------------


def test_dependency_preflight_flags_missing_gemma4_and_qwen4_on_pypi_mlx_lm(tmp_path: Path):
    pypi_0322_modules = {"llama", "qwen3", "qwen3_moe", "gemma3", "deepseek_v3"}

    gemma4_dir = tmp_path / "gemma-4-26b-a4b-it-4bit"
    gemma4_dir.mkdir()
    (gemma4_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")

    diag_fail = diagnose_model_dependencies(gemma4_dir, available_mlx_models=pypi_0322_modules)
    assert diag_fail.ok is False
    assert "gemma4" in diag_fail.summary
    assert "git+https://github.com/ml-explore/mlx-lm.git" in diag_fail.fix_command

    diag_ok = diagnose_model_dependencies(
        gemma4_dir, available_mlx_models=pypi_0322_modules | {"gemma4"}
    )
    assert diag_ok.ok is True

    # Also verify Qwen4 still caught uniformly
    qwen4_dir = tmp_path / "Qwen4-35B-A3B"
    qwen4_dir.mkdir()
    (qwen4_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    q_fail = diagnose_model_dependencies(qwen4_dir, available_mlx_models=pypi_0322_modules)
    assert q_fail.ok is False
    assert "qwen4_exp" in q_fail.summary
