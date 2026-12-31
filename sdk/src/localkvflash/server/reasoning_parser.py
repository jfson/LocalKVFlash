"""Universal multi-family reasoning / thinking protocol parser & template control layer.

Provides one model-agnostic contract across Qwen (3/3.5/4), Gemma 4, DeepSeek (R1/V3/V4),
GLM, MiniMax, and future reasoning models — mirroring ``tool_parser.py``:

  1. **Unified Thinking Control Resolution** (``resolve_thinking_controls``):
     Normalizes OpenAI ``reasoning_effort``, vLLM/SGLang ``chat_template_kwargs``,
     top-level ``enable_thinking``, and Anthropic ``thinking`` objects into one
     clean ``dict[str, Any]`` passed into native Jinja2 chat templates.
  2. **Non-Streaming Extraction** (``extract_reasoning``):
     Cleanly splits ``(reasoning_content, visible_content)`` across:
       - Gemma 4: ``<|channel>thought ... <channel|>`` (and ``<|thought|>...</|thought|>``)
       - Qwen / DeepSeek / GLM / MiniMax: ``<think>...</think>``
       - Generic: ``<thought>...</thought>``, ``<reasoning>...</reasoning>``
     Also handles templates that pre-fill the opening tag in the prompt (implicit open tag).
  3. **Streaming Splitter** (``ReasoningStreamSplitter``):
     Zero-leakage finite-state splitter with minimal suffix buffering that routes
     thinking deltas to ``reasoning_content`` and visible deltas to ``content``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence


@dataclass(frozen=True)
class ReasoningTagSpec:
    name: str
    open_tag: str
    close_tag: str


# Ordered registry of open-source reasoning tag pairs (extensible without per-model forks)
DEFAULT_REASONING_TAGS: tuple[ReasoningTagSpec, ...] = (
    ReasoningTagSpec(name="gemma4_channel", open_tag="<|channel>thought", close_tag="<channel|>"),
    ReasoningTagSpec(name="gemma4_thought", open_tag="<|thought|>", close_tag="</|thought|>"),
    ReasoningTagSpec(name="harmony_analysis", open_tag="<|channel|>analysis<|message|>", close_tag="<|end|>"),
    ReasoningTagSpec(name="muse_self", open_tag="to=self<|message|>", close_tag="<|eom|>"),
    ReasoningTagSpec(name="xml_think", open_tag="<think>", close_tag="</think>"),
    ReasoningTagSpec(name="xml_thought", open_tag="<thought>", close_tag="</thought>"),
    ReasoningTagSpec(name="xml_reasoning", open_tag="<reasoning>", close_tag="</reasoning>"),
)


def resolve_thinking_controls(
    *,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    anthropic_thinking: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Normalize client thinking/reasoning controls into chat-template kwargs.

    Precedence (most explicit wins):
      1. Explicit ``chat_template_kwargs`` keys
      2. Top-level ``enable_thinking`` boolean
      3. Anthropic ``thinking: {"type": "enabled"|"disabled"}``
      4. OpenAI ``reasoning_effort`` (``none``/``off``/``disabled`` -> False; others -> True)
    """
    out: dict[str, Any] = {}
    if isinstance(chat_template_kwargs, dict):
        for k, v in chat_template_kwargs.items():
            if isinstance(k, str) and k.strip():
                out[k.strip()] = v

    effort_norm: Optional[str] = None
    if isinstance(reasoning_effort, str) and reasoning_effort.strip():
        effort_norm = reasoning_effort.strip().lower()
        out.setdefault("reasoning_effort", effort_norm)

    if "enable_thinking" not in out:
        if enable_thinking is not None:
            out["enable_thinking"] = bool(enable_thinking)
        elif isinstance(anthropic_thinking, dict):
            ttype = str(anthropic_thinking.get("type") or "").strip().lower()
            if ttype in ("disabled", "none", "off"):
                out["enable_thinking"] = False
            elif ttype in ("enabled", "adaptive", "on"):
                out["enable_thinking"] = True
        elif effort_norm is not None:
            if effort_norm in ("none", "off", "disabled", "false", "0"):
                out["enable_thinking"] = False
            elif effort_norm in ("minimal", "low", "medium", "high", "xhigh", "max", "on", "true", "1"):
                out["enable_thinking"] = True

    return out


def detect_prompt_open_reasoning_spec(
    rendered_prompt: str,
    tags: Sequence[ReasoningTagSpec] = DEFAULT_REASONING_TAGS,
) -> Optional[ReasoningTagSpec]:
    """Return the active ``ReasoningTagSpec`` if ``rendered_prompt`` ends inside an unclosed thinking block."""
    if not rendered_prompt:
        return None
    tail = rendered_prompt[-256:]
    for spec in tags:
        o_idx = tail.rfind(spec.open_tag)
        if o_idx == -1:
            continue
        c_idx = tail.rfind(spec.close_tag)
        if c_idx < o_idx:
            return spec
    return None


def extract_reasoning(
    text: str,
    *,
    tags: Sequence[ReasoningTagSpec] = DEFAULT_REASONING_TAGS,
    implicit_open_spec: Optional[ReasoningTagSpec] = None,
) -> tuple[str, str]:
    """Split ``text`` into ``(reasoning_content, visible_content)``.

    Never leaks ``<|channel>thought``, ``<channel|>``, ``<think>``, or ``</think>``
    markers into ``visible_content``.
    """
    if not text:
        return "", ""

    splitter = ReasoningStreamSplitter(tags=tags, initial_open_spec=implicit_open_spec)
    r_parts: list[str] = []
    c_parts: list[str] = []

    # Handle implicit leading closing tag (e.g. template pre-filled `<think>\n` or `<|channel>thought\n`
    # when caller didn't pass `implicit_open_spec`)
    if implicit_open_spec is None:
        earliest_open: int | None = None
        for spec in tags:
            oi = text.find(spec.open_tag)
            if oi != -1 and (earliest_open is None or oi < earliest_open):
                earliest_open = oi
        earliest_close_spec: Optional[ReasoningTagSpec] = None
        earliest_close_idx: int | None = None
        for spec in tags:
            ci = text.find(spec.close_tag)
            if ci != -1 and (earliest_close_idx is None or ci < earliest_close_idx):
                earliest_close_idx = ci
                earliest_close_spec = spec
        if earliest_close_spec is not None and (
            earliest_open is None or earliest_close_idx < earliest_open  # type: ignore[operator]
        ):
            splitter = ReasoningStreamSplitter(tags=tags, initial_open_spec=earliest_close_spec)

    for kind, seg in splitter.push(text):
        if kind == "reasoning":
            r_parts.append(seg)
        else:
            c_parts.append(seg)
    for kind, seg in splitter.flush():
        if kind == "reasoning":
            r_parts.append(seg)
        else:
            c_parts.append(seg)

    reasoning = "".join(r_parts).strip()
    visible = "".join(c_parts).lstrip("\r\n") if reasoning else "".join(c_parts)
    return reasoning, visible


class ReasoningStreamSplitter:
    """Streaming finite-state splitter separating reasoning blocks from visible content."""

    def __init__(
        self,
        *,
        tags: Sequence[ReasoningTagSpec] = DEFAULT_REASONING_TAGS,
        initial_open_spec: Optional[ReasoningTagSpec] = None,
    ) -> None:
        self.tags = tuple(tags)
        self._active_spec: Optional[ReasoningTagSpec] = initial_open_spec
        self._buf: str = ""
        self._seen_any_reasoning: bool = initial_open_spec is not None
        self._strip_leading_newlines_after_close: bool = False
        self._max_open_tail = max((len(t.open_tag) for t in self.tags), default=1) - 1

    @property
    def in_reasoning(self) -> bool:
        return self._active_spec is not None

    @staticmethod
    def _partial_suffix_len(text: str, needles: Sequence[str]) -> int:
        best = 0
        for needle in needles:
            limit = min(len(text), len(needle) - 1)
            for k in range(limit, best, -1):
                if text.endswith(needle[:k]):
                    best = k
                    break
        return best

    def push(self, chunk: str) -> list[tuple[str, str]]:
        """Feed next decoded text delta; returns list of ``('reasoning' | 'content', text)``."""
        if not chunk:
            return []
        self._buf += chunk
        events: list[tuple[str, str]] = []

        while self._buf:
            if self._active_spec is None:
                # Searching for earliest open_tag
                earliest_idx: Optional[int] = None
                earliest_spec: Optional[ReasoningTagSpec] = None
                for spec in self.tags:
                    idx = self._buf.find(spec.open_tag)
                    if idx != -1 and (earliest_idx is None or idx < earliest_idx):
                        earliest_idx = idx
                        earliest_spec = spec

                if earliest_idx is not None and earliest_spec is not None:
                    before = self._buf[:earliest_idx]
                    if before:
                        if self._strip_leading_newlines_after_close:
                            before = before.lstrip("\r\n")
                            if before:
                                self._strip_leading_newlines_after_close = False
                        if before:
                            events.append(("content", before))
                    self._buf = self._buf[earliest_idx + len(earliest_spec.open_tag) :]
                    # Trim single leading newline immediately after opening tag
                    if self._buf.startswith("\r\n"):
                        self._buf = self._buf[2:]
                    elif self._buf.startswith("\n"):
                        self._buf = self._buf[1:]
                    self._active_spec = earliest_spec
                    self._seen_any_reasoning = True
                    continue

                # Hold back only a partial prefix of any open_tag
                hold = self._partial_suffix_len(self._buf, [t.open_tag for t in self.tags])
                safe_len = len(self._buf) - hold
                if safe_len <= 0:
                    break
                emit = self._buf[:safe_len]
                self._buf = self._buf[safe_len:]
                if self._strip_leading_newlines_after_close:
                    emit = emit.lstrip("\r\n")
                    if emit:
                        self._strip_leading_newlines_after_close = False
                if emit:
                    events.append(("content", emit))
                break
            else:
                close_tag = self._active_spec.close_tag
                c_idx = self._buf.find(close_tag)
                if c_idx != -1:
                    r_seg = self._buf[:c_idx]
                    if r_seg:
                        events.append(("reasoning", r_seg))
                    self._buf = self._buf[c_idx + len(close_tag) :]
                    self._active_spec = None
                    self._strip_leading_newlines_after_close = True
                    continue

                hold = self._partial_suffix_len(self._buf, [close_tag])
                safe_len = len(self._buf) - hold
                if safe_len <= 0:
                    break
                emit = self._buf[:safe_len]
                self._buf = self._buf[safe_len:]
                if emit:
                    events.append(("reasoning", emit))
                break

        return events

    def flush(self) -> list[tuple[str, str]]:
        """Flush any remaining buffered characters at end-of-stream."""
        if not self._buf:
            return []
        rem = self._buf
        self._buf = ""
        if self._active_spec is not None:
            return [("reasoning", rem)]
        if self._strip_leading_newlines_after_close:
            rem = rem.lstrip("\r\n")
            self._strip_leading_newlines_after_close = False
        return [("content", rem)] if rem else []
