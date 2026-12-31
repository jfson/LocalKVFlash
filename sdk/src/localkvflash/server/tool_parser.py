"""OpenAI tool-calling & stop-sequence utilities for local MLX & GGUF models.

Supports tool-call extraction across all major open-source model families used
with Claude Code, Cursor, Codex, Cline, Continue, and OpenAI SDKs:
  1. Qwen2.5 / Qwen3 / Qwen3.5 / Qwen4 / Hermes / GLM / MiniMax:
     ``<tool_call>{"name": ..., "arguments": ...}</tool_call>``
     and XML variant ``<tool_call><function=name><parameter=k>v</parameter></function></tool_call>``
  2. Llama 3.1 / 3.2 / 3.3: ``<|python_tag|>{"name": ..., "parameters": ...}``
  3. Mistral / Mixtral: ``[TOOL_CALLS] [{"name": ..., "arguments": ...}]``
  4. Gemma 4: ``<|call:func_name{...}|>``
  5. DeepSeek V3 / R1 / V3.2 / V4:
     ``<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>name\n```json\n{...}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>``
  6. GPT-OSS / OpenAI Harmony & Muse channels:
     ``<|channel|>commentary to=functions.name <|constrain|>json<|message|>{...}<|call|>``
  7. Fenced/raw JSON matching an explicitly supplied tool name.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Optional, Sequence


# ---------------------------------------------------------------------------
# Stop Sequence Helpers (Non-Streaming & Streaming Suffix-Buffered)
# ---------------------------------------------------------------------------

def normalize_stop_sequences(stop: str | Sequence[str] | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    out: list[str] = []
    for s in stop:
        if isinstance(s, str) and s:
            out.append(s)
    return out


def apply_stop_sequences(text: str, stops: Sequence[str]) -> tuple[str, bool]:
    """Truncate ``text`` at the earliest occurrence of any stop sequence."""
    if not stops or not text:
        return text, False
    earliest: int | None = None
    for s in stops:
        idx = text.find(s)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is None:
        return text, False
    return text[:earliest], True


class StopSequenceFilter:
    """Streaming stop-sequence filter holding at most ``max(len(s)) - 1`` trailing chars."""

    def __init__(self, stops: Sequence[str]) -> None:
        self.stops = [s for s in stops if s]
        self._max_tail = (max(len(s) for s in self.stops) - 1) if self.stops else 0
        self._buf = ""
        self.stopped = False

    def push(self, chunk: str) -> tuple[str, bool]:
        """Feed next text delta and return ``(safe_text_to_emit, hit_stop)``."""
        if self.stopped or not chunk:
            return "", self.stopped
        if not self.stops:
            return chunk, False

        self._buf += chunk
        earliest: int | None = None
        for s in self.stops:
            idx = self._buf.find(s)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx

        if earliest is not None:
            emit = self._buf[:earliest]
            self._buf = ""
            self.stopped = True
            return emit, True

        if self._max_tail <= 0:
            emit = self._buf
            self._buf = ""
            return emit, False

        if len(self._buf) > self._max_tail:
            cut = len(self._buf) - self._max_tail
            emit = self._buf[:cut]
            self._buf = self._buf[cut:]
            return emit, False
        return "", False

    def flush(self) -> str:
        """Emit any remaining buffered tail at end-of-stream (when no stop matched)."""
        if self.stopped or not self._buf:
            return ""
        rem = self._buf
        self._buf = ""
        return rem


# ---------------------------------------------------------------------------
# Tool Prompt Conditioning (OpenAI tools + tool_choice)
# ---------------------------------------------------------------------------

def prepare_tools_for_prompt(
    messages: list[dict[str, Any]],
    tools: Optional[Sequence[dict[str, Any]]],
    tool_choice: Optional[Any],
) -> tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]], set[str]]:
    """Resolve OpenAI ``tools`` and ``tool_choice`` into effective prompt inputs.

    Returns ``(effective_messages, effective_tools, allowed_tool_names)``.
    """
    if not tools:
        return list(messages), None, set()

    if isinstance(tool_choice, str) and tool_choice.strip().lower() == "none":
        return list(messages), None, set()

    eff_tools = [dict(t) for t in tools if isinstance(t, dict)]
    forced_name: Optional[str] = None
    require_any = False

    if isinstance(tool_choice, str) and tool_choice.strip().lower() == "required":
        require_any = True
    elif isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            forced_name = str(fn["name"])
            narrowed = [
                t
                for t in eff_tools
                if isinstance(t.get("function"), dict) and t["function"].get("name") == forced_name
            ]
            if narrowed:
                eff_tools = narrowed

    allowed_names: set[str] = set()
    for t in eff_tools:
        fn = t.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            allowed_names.add(str(fn["name"]))
        elif t.get("name"):
            allowed_names.add(str(t["name"]))

    eff_msgs = [dict(m) for m in messages]
    if forced_name:
        directive = (
            f"You MUST invoke the tool `{forced_name}` now using a valid "
            f"<tool_call>{{\"name\": \"{forced_name}\", \"arguments\": {{...}}}}</tool_call> block."
        )
        eff_msgs = _append_system_directive(eff_msgs, directive)
    elif require_any and allowed_names:
        directive = (
            "You MUST call one of the provided tools now using a valid "
            "<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> block."
        )
        eff_msgs = _append_system_directive(eff_msgs, directive)

    return eff_msgs, (eff_tools or None), allowed_names


def _append_system_directive(messages: list[dict[str, Any]], directive: str) -> list[dict[str, Any]]:
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        prev = str(out[0].get("content") or "")
        out[0]["content"] = f"{prev}\n\n{directive}".strip()
    else:
        out.insert(0, {"role": "system", "content": directive})
    return out


def normalize_messages_for_chat_template(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize OpenAI-format messages so HuggingFace/Qwen4/Llama/Gemma Jinja2 templates never fail.

    Specifically, OpenAI clients pass ``assistant.tool_calls[].function.arguments`` as a JSON
    string (e.g. ``'{"path": "a.py"}'``), whereas Qwen4 / Transformers Jinja2 templates assert
    ``arguments is mapping`` and raise ``TemplateError: Unexpected argument types. Expected dict.``
    unless ``arguments`` is decoded into a Python ``dict``.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        entry = dict(m)
        tcs = entry.get("tool_calls")
        if isinstance(tcs, list):
            norm_tcs: list[dict[str, Any]] = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                tc_copy = dict(tc)
                fn = tc_copy.get("function")
                if isinstance(fn, dict):
                    fn_copy = dict(fn)
                    args = fn_copy.get("arguments")
                    if isinstance(args, str):
                        raw = args.strip()
                        if not raw:
                            fn_copy["arguments"] = {}
                        else:
                            try:
                                parsed = json.loads(raw)
                                fn_copy["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                fn_copy["arguments"] = {"raw": args}
                    elif args is None:
                        fn_copy["arguments"] = {}
                    tc_copy["function"] = fn_copy
                elif isinstance(tc_copy.get("arguments"), str):
                    raw = tc_copy["arguments"].strip()
                    if not raw:
                        tc_copy["arguments"] = {}
                    else:
                        try:
                            parsed = json.loads(raw)
                            tc_copy["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except Exception:
                            tc_copy["arguments"] = {"raw": tc_copy["arguments"]}
                norm_tcs.append(tc_copy)
            entry["tool_calls"] = norm_tcs
        out.append(entry)
    return out


def inject_tools_fallback_prompt(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Inject OpenAI tool JSON schemas into system prompt when a chat_template lacks ``tools=``."""
    schemas = json.dumps(list(tools), ensure_ascii=False)
    instruction = (
        "# Tools\n"
        "You may call one or more functions to assist with the user query.\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{schemas}\n</tools>\n"
        "For each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> XML tags:\n"
        "<tool_call>\n{\"name\": \"<function-name>\", \"arguments\": <args-json-object>}\n</tool_call>"
    )
    return _append_system_directive(list(messages), instruction)


# ---------------------------------------------------------------------------
# Multi-Family Structured Tool-Call Extraction
# ---------------------------------------------------------------------------

_TAG_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_XML_FUNC_RE = re.compile(r"<function=([^\s>]+)>\s*(.*?)\s*</function>", re.DOTALL | re.IGNORECASE)
_XML_PARAM_RE = re.compile(r"<parameter=([^\s>]+)>\s*(.*?)\s*</parameter>", re.DOTALL | re.IGNORECASE)
_PYTHON_TAG_RE = re.compile(r"<\|python_tag\|>\s*(\{.*\})", re.DOTALL)
_MISTRAL_CALLS_RE = re.compile(r"\[TOOL_CALLS\]\s*(\[.*\])", re.DOTALL)
_GEMMA_CALL_RE = re.compile(r"<\|call:([A-Za-z0-9_.-]+)(\{.*?\})\|>", re.DOTALL)
_DEEPSEEK_WRAPPER_RE = re.compile(
    r"<[|｜]tool[_▁]calls[_▁]begin[|｜]>(.*?)(?:<[|｜]tool[_▁]calls[_▁]end[|｜]>|$)",
    re.DOTALL,
)
_DEEPSEEK_CALL_STD_RE = re.compile(
    r"<[|｜]tool[_▁]call[_▁]begin[|｜]>\s*function\s*<[|｜]tool[_▁]sep[|｜]>\s*"
    r"([A-Za-z0-9_.:/-]+)\s*(?:```(?:json)?\s*)?(\{.*?\})(?:\s*```)?\s*"
    r"<[|｜]tool[_▁]call[_▁]end[|｜]>",
    re.DOTALL,
)
_DEEPSEEK_CALL_COMPACT_RE = re.compile(
    r"<[|｜]tool[_▁]call[_▁]begin[|｜]>\s*([A-Za-z0-9_.:/-]+)\s*<[|｜]tool[_▁]sep[|｜]>\s*"
    r"(?:```(?:json)?\s*)?(\{.*?\})(?:\s*```)?\s*<[|｜]tool[_▁]call[_▁]end[|｜]>",
    re.DOTALL,
)
_HARMONY_TOOL_CALL_RE = re.compile(
    r"(?:<\|start\|>assistant\s*)?(?:<\|channel\|>[A-Za-z0-9_-]+\s+)?"
    r"to=(?:functions|tools)\.([A-Za-z0-9_.:/-]+)"
    r"(?:\s*<\|constrain\|>[A-Za-z0-9_-]+)?\s*<\|message\|>\s*"
    r"(\{.*?\})\s*(?:<\|call\|>|<\|end\|>|<\|eom\|>|$)",
    re.DOTALL,
)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL | re.IGNORECASE)


def _make_openai_call(name: str, arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, str):
        # Validate JSON string if possible, otherwise keep as-is
        try:
            parsed = json.loads(arguments)
            arg_str = json.dumps(parsed, ensure_ascii=False)
        except Exception:
            arg_str = arguments
    else:
        arg_str = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": str(name).strip(),
            "arguments": arg_str,
        },
    }


def _try_parse_call_object(obj: Any, allowed: Optional[set[str]]) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        out: list[dict[str, Any]] = []
        for item in obj:
            out.extend(_try_parse_call_object(item, allowed))
        return out
    if not isinstance(obj, dict):
        return []
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return []
    if allowed and name.strip() not in allowed:
        return []
    args = obj.get("arguments")
    if args is None and "parameters" in obj:
        args = obj.get("parameters")
    if args is None:
        args = {}
    return [_make_openai_call(name, args)]


def _parse_xml_function_call(inner: str, allowed: Optional[set[str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for fm in _XML_FUNC_RE.finditer(inner):
        fname = fm.group(1).strip()
        if allowed and fname not in allowed:
            continue
        body = fm.group(2)
        params: dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(body):
            pk = pm.group(1).strip()
            pv_raw = pm.group(2).strip()
            try:
                params[pk] = json.loads(pv_raw)
            except Exception:
                params[pk] = pv_raw
        out.append(_make_openai_call(fname, params))
    return out


def extract_tool_calls(
    text: str,
    allowed_tool_names: Optional[set[str]] = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Parse structured tool calls from model output.

    Returns ``(clean_remaining_text, openai_tool_calls)``.
    If no valid tool calls are found, returns ``(text, [])``.
    """
    if not text:
        return text, []

    calls: list[dict[str, Any]] = []
    spans_to_strip: list[tuple[int, int]] = []

    # 1. Qwen / Hermes / GLM / MiniMax <tool_call>...</tool_call> (JSON or XML function syntax)
    for m in _TAG_TOOL_CALL_RE.finditer(text):
        inner = m.group(1).strip()
        parsed_here: list[dict[str, Any]] = []
        if inner.startswith("{") or inner.startswith("["):
            try:
                parsed_here = _try_parse_call_object(json.loads(inner), allowed_tool_names)
            except Exception:
                parsed_here = []
        if not parsed_here and "<function=" in inner:
            parsed_here = _parse_xml_function_call(inner, allowed_tool_names)
        if parsed_here:
            calls.extend(parsed_here)
            spans_to_strip.append((m.start(), m.end()))

    # 2. Mistral [TOOL_CALLS] [...]
    if not calls:
        mm = _MISTRAL_CALLS_RE.search(text)
        if mm:
            try:
                parsed_here = _try_parse_call_object(json.loads(mm.group(1)), allowed_tool_names)
                if parsed_here:
                    calls.extend(parsed_here)
                    spans_to_strip.append((mm.start(), mm.end()))
            except Exception:
                pass

    # 3. Llama 3.1/3.2/3.3 <|python_tag|>{...}
    if not calls:
        lm = _PYTHON_TAG_RE.search(text)
        if lm:
            try:
                parsed_here = _try_parse_call_object(json.loads(lm.group(1)), allowed_tool_names)
                if parsed_here:
                    calls.extend(parsed_here)
                    spans_to_strip.append((lm.start(), lm.end()))
            except Exception:
                pass

    # 4. Gemma 4 <|call:func{...}|> (supports both JSON and Gemma <|\"|> quote syntax)
    if not calls:
        for gm in _GEMMA_CALL_RE.finditer(text):
            fname = gm.group(1).strip()
            if allowed_tool_names and fname not in allowed_tool_names:
                continue
            raw_obj = gm.group(2)
            try:
                args = json.loads(raw_obj)
            except Exception:
                normalized = raw_obj.replace('<|"|>', '"')
                normalized = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', normalized)
                try:
                    args = json.loads(normalized)
                except Exception:
                    args = raw_obj
            calls.append(_make_openai_call(fname, args))
            spans_to_strip.append((gm.start(), gm.end()))

    # 5. DeepSeek V3 / R1 / V3.2 / V4 native <｜tool▁call▁begin｜>...<｜tool▁call▁end｜>
    if not calls:
        def _parse_ds_block(block_text: str) -> list[dict[str, Any]]:
            found: list[dict[str, Any]] = []
            for dm in _DEEPSEEK_CALL_STD_RE.finditer(block_text):
                fname = dm.group(1).strip()
                if allowed_tool_names and fname not in allowed_tool_names:
                    continue
                found.append(_make_openai_call(fname, dm.group(2)))
            if not found:
                for dm in _DEEPSEEK_CALL_COMPACT_RE.finditer(block_text):
                    fname = dm.group(1).strip()
                    if fname.lower() == "function":
                        continue
                    if allowed_tool_names and fname not in allowed_tool_names:
                        continue
                    found.append(_make_openai_call(fname, dm.group(2)))
            return found

        wrapper_matches = list(_DEEPSEEK_WRAPPER_RE.finditer(text))
        if wrapper_matches:
            for wm in wrapper_matches:
                parsed_here = _parse_ds_block(wm.group(1))
                if parsed_here:
                    calls.extend(parsed_here)
                    spans_to_strip.append((wm.start(), wm.end()))
        else:
            for pat, skip_fn in ((_DEEPSEEK_CALL_STD_RE, False), (_DEEPSEEK_CALL_COMPACT_RE, True)):
                if calls:
                    break
                for dm in pat.finditer(text):
                    fname = dm.group(1).strip()
                    if skip_fn and fname.lower() == "function":
                        continue
                    if allowed_tool_names and fname not in allowed_tool_names:
                        continue
                    calls.append(_make_openai_call(fname, dm.group(2)))
                    spans_to_strip.append((dm.start(), dm.end()))

    # 6. GPT-OSS / OpenAI Harmony & Muse `to=functions.name<|message|>{...}<|call|>`
    if not calls:
        for hm in _HARMONY_TOOL_CALL_RE.finditer(text):
            fname = hm.group(1).strip()
            if allowed_tool_names and fname not in allowed_tool_names:
                continue
            calls.append(_make_openai_call(fname, hm.group(2)))
            spans_to_strip.append((hm.start(), hm.end()))

    # 7. Fenced or raw JSON ONLY when allowed_tool_names is explicitly known
    if not calls and allowed_tool_names:
        for fm in _FENCED_JSON_RE.finditer(text):
            try:
                parsed_here = _try_parse_call_object(json.loads(fm.group(1)), allowed_tool_names)
                if parsed_here:
                    calls.extend(parsed_here)
                    spans_to_strip.append((fm.start(), fm.end()))
            except Exception:
                pass
        if not calls:
            stripped = text.strip()
            if (stripped.startswith("{") and stripped.endswith("}")) or (
                stripped.startswith("[") and stripped.endswith("]")
            ):
                try:
                    parsed_here = _try_parse_call_object(json.loads(stripped), allowed_tool_names)
                    if parsed_here:
                        return "", parsed_here
                except Exception:
                    pass

    if not calls:
        return text, []

    # Strip matched tool-call spans from visible assistant text
    parts: list[str] = []
    last = 0
    for s, e in sorted(spans_to_strip):
        if s > last:
            parts.append(text[last:s])
        last = max(last, e)
    if last < len(text):
        parts.append(text[last:])
    remaining = "".join(parts).strip()
    return remaining, calls
