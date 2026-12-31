"""Multi-Agent protocol adapters & KV prefix-boundary helpers for LocalKVFlash (P1).

Provides first-class wire compatibility and high KV-cache hit rates for:
  - WorkBuddy  (OpenAI Chat Completions, 30K+ tools + <system-reminder> context)
  - Cursor     (OpenAI Chat Completions + FIM /v1/completions, developer role, prompt_cache_key)
  - Codex CLI  (OpenAI Responses API /v1/responses + legacy /v1/chat/completions)
  - Claude Code (Anthropic Messages API /v1/messages + /v1/messages/count_tokens, cache_control)
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from typing import Any, Callable, Optional, Sequence

# Volatile XML/timestamp blocks injected by Coding Agents (WorkBuddy / Cursor / Claude Code)
# Stripped ONLY when computing deterministic session_id anchors — NEVER from the actual prompt!
_VOLATILE_BLOCK_RE = re.compile(
    r"<(?:current_time|timestamp|current_date|date_time)\b[^>]*>.*?</(?:current_time|timestamp|current_date|date_time)>"
    r"|<system-reminder\b[^>]*data-role=[\"']additional-data[\"'][^>]*>.*?</system-reminder>",
    re.DOTALL | re.IGNORECASE,
)

# Static context prefix tag markers commonly placed by Agents as leading user messages
_STATIC_USER_CONTEXT_PREFIXES = (
    '<system-reminder data-role="user-context">',
    "<system-reminder data-role='user-context'>",
    "<user_info>",
    "<environment_context>",
    "<workspace_context>",
)


def strip_volatile_for_hash(text: str) -> str:
    """Strip dynamic timestamp/additional-data tags for stable session fingerprinting."""
    if not text:
        return ""
    cleaned = _VOLATILE_BLOCK_RE.sub("", text)
    return cleaned.strip()


def flatten_content_blocks(content: Any) -> str:
    """Flatten string or OpenAI/Anthropic/Responses multipart content blocks into text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                btype = str(item.get("type") or "").lower()
                if btype in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text", "")))
                elif btype == "thinking":
                    t = str(item.get("thinking", "") or item.get("text", ""))
                    if t:
                        parts.append(f"<think>\n{t}\n</think>")
                elif btype == "tool_result":
                    parts.append(flatten_content_blocks(item.get("content")))
                elif "text" in item and isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(p for p in parts if p)
    return str(content)


def normalize_role_for_template(role: str) -> str:
    """Normalize Agent roles (e.g. OpenAI 'developer' -> 'system') for open-source templates."""
    r = str(role or "user").strip().lower()
    if r == "developer":
        return "system"
    return r


def derive_agent_session_id(
    messages: Sequence[dict[str, Any]],
    *,
    explicit_session_id: Optional[str] = None,
    prompt_cache_key: Optional[str] = None,
    header_session_id: Optional[str] = None,
) -> str:
    """Resolve explicit session key or stable content-anchored session_id across turns.

    Ignores volatile ``<current_time>`` / ``additional-data`` reminders so multi-turn
    WorkBuddy / Cursor / Claude Code / Codex conversations stay pinned to one stable
    Hot-RAM session instead of minting a brand new session on every turn.
    """
    for candidate in (explicit_session_id, prompt_cache_key, header_session_id):
        if candidate and str(candidate).strip():
            return str(candidate).strip()

    anchor: list[str] = []
    for m in messages:
        role = normalize_role_for_template(m.get("role", ""))
        raw_content = str(m.get("content") or "")
        stable = strip_volatile_for_hash(raw_content)
        if role == "system" and not anchor:
            anchor.append(f"sys:{stable[:512]}")
        elif role == "user":
            if stable:
                anchor.append(f"usr:{stable[:512]}")
                break
            elif raw_content:
                anchor.append(f"usr:{raw_content[:256]}")
                break
    if not anchor:
        return f"api-{uuid.uuid4().hex[:10]}"
    digest = hashlib.sha256("\n".join(anchor).encode("utf-8")).hexdigest()[:12]
    return f"auto-{digest}"


def compute_prefix_boundaries(
    encode_fn: Callable[..., list[int]],
    messages: Sequence[dict[str, Any]],
    prompt_tokens: Sequence[int],
    tools: Optional[Sequence[dict[str, Any]]] = None,
    explicit_msg_indices: Optional[Sequence[int]] = None,
) -> list[int]:
    """Compute sorted exact token boundaries for multi-level semantic KV checkpointing.

    Captures up to 3 high-value stable boundaries inside ``prompt_tokens``:
      1. Leading ``system`` / ``developer`` messages (+ ``tools`` schemas)
      2. Explicit ``cache_control`` breakpoints (Claude Code) OR static leading
         context messages (e.g. WorkBuddy ``<system-reminder data-role="user-context">``)
      3. Multi-turn history boundary before the final user/tool turn (so regeneration
         or volatile trailing reminders reuse 100% of prior history!)
    """
    n_msgs = len(messages)
    if n_msgs < 2 or len(prompt_tokens) < 256:
        return []

    candidate_msg_cuts: list[int] = []

    # 1. Leading system/developer messages
    sys_end = 0
    while sys_end < n_msgs and normalize_role_for_template(messages[sys_end].get("role", "")) == "system":
        sys_end += 1
    if 0 < sys_end < n_msgs:
        candidate_msg_cuts.append(sys_end)

    # 2. Static leading user context message (WorkBuddy user-context / environment block)
    if sys_end < n_msgs - 1:
        first_non_sys = messages[sys_end]
        if first_non_sys.get("role") == "user":
            head = str(first_non_sys.get("content") or "").lstrip()
            if any(head.startswith(p) for p in _STATIC_USER_CONTEXT_PREFIXES) and len(head) >= 512:
                candidate_msg_cuts.append(sys_end + 1)

    # 3. Explicit cache_control breakpoints (e.g. Claude Code ephemeral markers)
    if explicit_msg_indices:
        for idx in explicit_msg_indices:
            cut = int(idx) + 1
            if 0 < cut < n_msgs and cut not in candidate_msg_cuts:
                candidate_msg_cuts.append(cut)

    # 4. Prior conversation boundary before the final message (for multi-turn Agent loops)
    if n_msgs >= 3 and (n_msgs - 1) not in candidate_msg_cuts:
        candidate_msg_cuts.append(n_msgs - 1)

    # Verify each candidate message slice matches an exact token prefix of `prompt_tokens`
    boundaries: list[int] = []
    limit = len(prompt_tokens) - 1
    for cut in sorted(set(candidate_msg_cuts)):
        sub = list(messages[:cut])
        try:
            sub_tokens = encode_fn(sub, add_generation_prompt=False, tools=tools)
        except Exception:
            continue
        lcp = 0
        max_cmp = min(len(sub_tokens), limit)
        while lcp < max_cmp and int(sub_tokens[lcp]) == int(prompt_tokens[lcp]):
            lcp += 1
        if lcp >= 128:
            # Avoid redundant boundaries within 256 tokens of each other
            if not boundaries or (lcp - boundaries[-1]) >= 256:
                boundaries.append(lcp)

    return boundaries


# ---------------------------------------------------------------------------
# OpenAI Responses API (/v1/responses) Adapter — Codex CLI
# ---------------------------------------------------------------------------


def _normalize_responses_tools(raw_tools: Optional[Sequence[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    """Convert Responses API flat function tools to standard Chat Completions tool schema."""
    if not raw_tools:
        return None
    out: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        ttype = str(t.get("type") or "function")
        if ttype != "function":
            # Built-in server tools like web_search_preview are skipped cleanly
            continue
        if isinstance(t.get("function"), dict):
            out.append(dict(t))
        elif t.get("name"):
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(t["name"]),
                        "description": str(t.get("description") or ""),
                        "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                    },
                }
            )
    return out or None


def _normalize_responses_tool_choice(tool_choice: Any) -> Any:
    if tool_choice is None or isinstance(tool_choice, str):
        return tool_choice
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function" and tool_choice.get("name") and "function" not in tool_choice:
            return {"type": "function", "function": {"name": str(tool_choice["name"])}}
    return tool_choice


def parse_responses_request(body: dict[str, Any]) -> dict[str, Any]:
    """Translate an OpenAI Responses API payload (Codex CLI) into internal chat fields."""
    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "message").lower()
            if itype == "function_call":
                call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                args = item.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {"name": str(item.get("name") or ""), "arguments": args},
                            }
                        ],
                    }
                )
            elif itype == "function_call_output":
                call_id = str(item.get("call_id") or "")
                output_val = item.get("output")
                out_str = (
                    output_val
                    if isinstance(output_val, str)
                    else json.dumps(output_val, ensure_ascii=False)
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": out_str,
                    }
                )
            elif itype == "reasoning":
                # Reasoning summary item from prior turn; skip or ignore cleanly
                continue
            else:
                role = normalize_role_for_template(str(item.get("role") or "user"))
                text = flatten_content_blocks(item.get("content"))
                messages.append({"role": role, "content": text})

    if not messages:
        messages.append({"role": "user", "content": ""})

    tools = _normalize_responses_tools(body.get("tools"))
    tool_choice = _normalize_responses_tool_choice(body.get("tool_choice"))
    max_tokens = int(body.get("max_output_tokens") or body.get("max_tokens") or 2048)
    max_tokens = max(1, min(32768, max_tokens))
    temperature = float(body["temperature"]) if body.get("temperature") is not None else None
    top_p = float(body["top_p"]) if body.get("top_p") is not None else None
    top_k = int(body["top_k"]) if body.get("top_k") is not None else None
    stream = bool(body.get("stream", False))
    prompt_cache_key = body.get("prompt_cache_key") or body.get("previous_response_id") or body.get("session_id")

    reasoning_obj = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
    reasoning_effort = body.get("reasoning_effort") or reasoning_obj.get("effort")

    return {
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": stream,
        "prompt_cache_key": str(prompt_cache_key) if prompt_cache_key else None,
        "stops": body.get("stop"),
        "chat_template_kwargs": body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else None,
        "enable_thinking": body.get("enable_thinking"),
        "reasoning_effort": str(reasoning_effort) if reasoning_effort is not None else None,
    }


def build_responses_object(
    *,
    response_id: str,
    created: int,
    model: str,
    text: str,
    tool_calls: Sequence[dict[str, Any]],
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    status: str = "completed",
    reasoning_text: str = "",
    lkvf_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Construct a standard OpenAI Responses API response object."""
    output_items: list[dict[str, Any]] = []
    if reasoning_text:
        output_items.append(
            {
                "id": f"rs_{uuid.uuid4().hex[:12]}",
                "type": "reasoning",
                "status": status,
                "summary": [{"type": "summary_text", "text": reasoning_text}],
            }
        )
    if text or not tool_calls:
        output_items.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                        "annotations": [],
                    }
                ],
            }
        )
    for tc in tool_calls:
        fn = tc.get("function") or {}
        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
        output_items.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:12]}",
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": str(fn.get("name") or ""),
                "arguments": str(fn.get("arguments") or "{}"),
            }
        )

    obj: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": created,
        "status": status,
        "model": model,
        "output": output_items,
        "output_text": text,
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": input_tokens + output_tokens,
        },
    }
    if lkvf_meta is not None:
        obj["lkvf"] = lkvf_meta
    return obj


def format_sse_event(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------------------
# Anthropic Messages API (/v1/messages) Adapter — Claude Code
# ---------------------------------------------------------------------------


def _normalize_anthropic_tools(raw_tools: Optional[Sequence[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    """Convert Anthropic ``tools`` (with ``input_schema``) into OpenAI function tool schema."""
    if not raw_tools:
        return None
    out: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": str(t["name"]),
                    "description": str(t.get("description") or ""),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    return out or None


def _normalize_anthropic_tool_choice(tool_choice: Any) -> Any:
    if not isinstance(tool_choice, dict):
        return None
    ctype = str(tool_choice.get("type") or "auto").lower()
    if ctype == "none":
        return "none"
    if ctype == "any":
        return "required"
    if ctype == "tool" and tool_choice.get("name"):
        return {"type": "function", "function": {"name": str(tool_choice["name"])}}
    return "auto"


def parse_anthropic_request(body: dict[str, Any]) -> dict[str, Any]:
    """Translate an Anthropic ``/v1/messages`` payload (Claude Code) into internal chat fields."""
    messages: list[dict[str, Any]] = []
    cache_breakpoint_indices: list[int] = []

    raw_system = body.get("system")
    if isinstance(raw_system, str) and raw_system:
        messages.append({"role": "system", "content": raw_system})
    elif isinstance(raw_system, list):
        sys_parts: list[str] = []
        has_cache_ctrl = False
        for blk in raw_system:
            if isinstance(blk, str):
                sys_parts.append(blk)
            elif isinstance(blk, dict):
                if blk.get("cache_control"):
                    has_cache_ctrl = True
                if blk.get("type") == "text" or "text" in blk:
                    sys_parts.append(str(blk.get("text", "")))
        if sys_parts:
            messages.append({"role": "system", "content": "\n\n".join(p for p in sys_parts if p)})
            if has_cache_ctrl:
                cache_breakpoint_indices.append(len(messages) - 1)

    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").lower()
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": flatten_content_blocks(content)})
            continue

        # Multipart Anthropic content blocks: may contain text, tool_use (assistant), tool_result (user)
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        has_cache_ctrl = False

        for blk in content:
            if isinstance(blk, str):
                text_parts.append(blk)
                continue
            if not isinstance(blk, dict):
                continue
            if blk.get("cache_control"):
                has_cache_ctrl = True
            btype = str(blk.get("type") or "").lower()
            if btype == "text":
                text_parts.append(str(blk.get("text", "")))
            elif btype == "tool_use":
                tid = str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:12]}")
                tname = str(blk.get("name") or "")
                tinput = blk.get("input")
                arg_str = (
                    tinput
                    if isinstance(tinput, str)
                    else json.dumps(tinput if tinput is not None else {}, ensure_ascii=False)
                )
                tool_calls.append(
                    {
                        "id": tid,
                        "type": "function",
                        "function": {"name": tname, "arguments": arg_str},
                    }
                )
            elif btype == "tool_result":
                tid = str(blk.get("tool_use_id") or "")
                res_txt = flatten_content_blocks(blk.get("content"))
                if blk.get("is_error"):
                    res_txt = f"[ERROR] {res_txt}"
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": tid,
                        "content": res_txt,
                    }
                )
            elif btype == "thinking":
                # Keep prior thinking concise/ignored to match standard chat templates
                continue

        if role == "assistant":
            joined = "\n".join(p for p in text_parts if p)
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": joined if (joined or not tool_calls) else None,
            }
            if tool_calls:
                entry["tool_calls"] = tool_calls
            messages.append(entry)
            if has_cache_ctrl:
                cache_breakpoint_indices.append(len(messages) - 1)
        else:
            # User turn may carry tool_result blocks followed by user text
            for tr in tool_results:
                messages.append(tr)
            joined = "\n".join(p for p in text_parts if p)
            if joined or not tool_results:
                messages.append({"role": role, "content": joined})
            if has_cache_ctrl and messages:
                cache_breakpoint_indices.append(len(messages) - 1)

    if not messages:
        messages.append({"role": "user", "content": ""})

    tools = _normalize_anthropic_tools(body.get("tools"))
    tool_choice = _normalize_anthropic_tool_choice(body.get("tool_choice"))
    max_tokens = int(body.get("max_tokens") or 1024)
    max_tokens = max(1, min(32768, max_tokens))
    temperature = float(body["temperature"]) if body.get("temperature") is not None else None
    top_p = float(body["top_p"]) if body.get("top_p") is not None else None
    top_k = int(body["top_k"]) if body.get("top_k") is not None else None
    stream = bool(body.get("stream", False))
    stops = body.get("stop_sequences")
    meta = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
    session_hint = meta.get("session_id") or meta.get("user_id")

    return {
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": stream,
        "stops": stops,
        "cache_breakpoint_indices": cache_breakpoint_indices,
        "session_hint": str(session_hint) if session_hint else None,
        "thinking": body.get("thinking") if isinstance(body.get("thinking"), dict) else None,
        "chat_template_kwargs": body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else None,
        "enable_thinking": body.get("enable_thinking"),
    }


def openai_tool_calls_to_anthropic_blocks(tool_calls: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert extracted OpenAI tool calls into Anthropic ``tool_use`` content blocks."""
    blocks: list[dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed_input = json.loads(raw_args)
                if not isinstance(parsed_input, dict):
                    parsed_input = {"value": parsed_input}
            except Exception:
                parsed_input = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed_input = raw_args
        else:
            parsed_input = {}
        raw_id = str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}")
        anth_id = raw_id if raw_id.startswith("toolu_") else f"toolu_{raw_id.removeprefix('call_')}"
        blocks.append(
            {
                "type": "tool_use",
                "id": anth_id,
                "name": str(fn.get("name") or ""),
                "input": parsed_input,
            }
        )
    return blocks


def build_anthropic_message(
    *,
    msg_id: str,
    model: str,
    text: str,
    tool_calls: Sequence[dict[str, Any]],
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    prefill_tokens: int = 0,
    hit_stop_sequence: bool = False,
    hit_max_tokens: bool = False,
    reasoning_text: str = "",
    lkvf_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Construct a standard Anthropic ``/v1/messages`` JSON response."""
    content_blocks: list[dict[str, Any]] = []
    if reasoning_text:
        content_blocks.append({"type": "thinking", "thinking": reasoning_text})
    if text or not tool_calls:
        content_blocks.append({"type": "text", "text": text})
    content_blocks.extend(openai_tool_calls_to_anthropic_blocks(tool_calls))

    if tool_calls:
        stop_reason = "tool_use"
    elif hit_stop_sequence:
        stop_reason = "stop_sequence"
    elif hit_max_tokens:
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"

    body: dict[str, Any] = {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": max(0, input_tokens - cached_tokens),
            "cache_creation_input_tokens": prefill_tokens,
            "cache_read_input_tokens": cached_tokens,
            "output_tokens": output_tokens,
        },
    }
    if lkvf_meta is not None:
        body["lkvf"] = lkvf_meta
    return body


# ---------------------------------------------------------------------------
# Google Gemini Native REST API (/v1beta/models/*) Adapter — Gemini CLI & GenAI SDK
# ---------------------------------------------------------------------------


def _normalize_gemini_schema(schema: Any) -> Any:
    """Recursively normalize Gemini protobuf-style uppercase JSON Schema types to standard lowercase."""
    if isinstance(schema, list):
        return [_normalize_gemini_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            out[k] = v.lower()
        else:
            out[k] = _normalize_gemini_schema(v)
    return out


def _normalize_gemini_tools(raw_tools: Optional[Sequence[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    """Convert Gemini ``tools[].functionDeclarations`` into OpenAI function tool schema."""
    if not raw_tools:
        return None
    out: list[dict[str, Any]] = []
    for tool_group in raw_tools:
        if not isinstance(tool_group, dict):
            continue
        decls = (
            tool_group.get("functionDeclarations")
            or tool_group.get("function_declarations")
            or []
        )
        if not isinstance(decls, list):
            continue
        for decl in decls:
            if not isinstance(decl, dict) or not decl.get("name"):
                continue
            raw_params = (
                decl.get("parametersJsonSchema")
                or decl.get("parameters_json_schema")
                or decl.get("parameters")
                or {"type": "object", "properties": {}}
            )
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(decl["name"]),
                        "description": str(decl.get("description") or ""),
                        "parameters": _normalize_gemini_schema(raw_params),
                    },
                }
            )
    return out or None


def _normalize_gemini_tool_choice(tool_config: Any) -> Any:
    if not isinstance(tool_config, dict):
        return None
    fc = (
        tool_config.get("functionCallingConfig")
        or tool_config.get("function_calling_config")
        or {}
    )
    if not isinstance(fc, dict):
        return None
    mode = str(fc.get("mode") or "AUTO").upper()
    allowed = fc.get("allowedFunctionNames") or fc.get("allowed_function_names") or []
    if mode == "NONE":
        return "none"
    if mode == "ANY":
        if isinstance(allowed, list) and len(allowed) == 1 and allowed[0]:
            return {"type": "function", "function": {"name": str(allowed[0])}}
        return "required"
    return "auto"


def _extract_gemini_parts_text(parts: Any) -> str:
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for p in parts:
        if isinstance(p, str):
            texts.append(p)
        elif isinstance(p, dict) and "text" in p and not p.get("thought"):
            texts.append(str(p.get("text") or ""))
    return "\n".join(t for t in texts if t)


def parse_gemini_request(body: dict[str, Any]) -> dict[str, Any]:
    """Translate a Gemini ``:generateContent`` / ``:streamGenerateContent`` payload into internal chat fields."""
    messages: list[dict[str, Any]] = []

    sys_inst = body.get("systemInstruction") or body.get("system_instruction")
    if isinstance(sys_inst, str) and sys_inst.strip():
        messages.append({"role": "system", "content": sys_inst})
    elif isinstance(sys_inst, dict):
        sys_text = _extract_gemini_parts_text(sys_inst.get("parts"))
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for item in body.get("contents") or []:
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue
        raw_role = str(item.get("role") or "user").strip().lower()
        role = "assistant" if raw_role == "model" else ("tool" if raw_role == "function" else raw_role)
        parts = item.get("parts") or []
        if not isinstance(parts, list):
            messages.append({"role": role, "content": str(parts)})
            continue

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []

        for p in parts:
            if isinstance(p, str):
                text_parts.append(p)
                continue
            if not isinstance(p, dict):
                continue
            if "text" in p and not p.get("thought"):
                text_parts.append(str(p.get("text") or ""))
            fc = p.get("functionCall") or p.get("function_call")
            if isinstance(fc, dict) and fc.get("name"):
                cid = str(fc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                args = fc.get("args")
                arg_str = (
                    args
                    if isinstance(args, str)
                    else json.dumps(args if args is not None else {}, ensure_ascii=False)
                )
                tool_calls.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": str(fc["name"]), "arguments": arg_str},
                    }
                )
            fr = p.get("functionResponse") or p.get("function_response")
            if isinstance(fr, dict) and fr.get("name"):
                cid = str(fr.get("id") or f"call_{fr['name']}")
                resp_obj = fr.get("response")
                resp_str = (
                    resp_obj
                    if isinstance(resp_obj, str)
                    else json.dumps(resp_obj if resp_obj is not None else {}, ensure_ascii=False)
                )
                tool_results.append(
                    {
                        "role": "tool",
                        "name": str(fr["name"]),
                        "tool_call_id": cid,
                        "content": resp_str,
                    }
                )

        if role == "assistant":
            joined = "\n".join(t for t in text_parts if t)
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": joined if (joined or not tool_calls) else None,
            }
            if tool_calls:
                entry["tool_calls"] = tool_calls
            messages.append(entry)
        else:
            for tr in tool_results:
                messages.append(tr)
            joined = "\n".join(t for t in text_parts if t)
            if joined or not tool_results:
                messages.append({"role": "user", "content": joined})

    if not messages:
        messages.append({"role": "user", "content": ""})

    gen_cfg = body.get("generationConfig") or body.get("generation_config") or {}
    if not isinstance(gen_cfg, dict):
        gen_cfg = {}

    raw_max = gen_cfg.get("maxOutputTokens") or gen_cfg.get("max_output_tokens") or 2048
    max_tokens = max(1, min(32768, int(raw_max)))
    temperature = float(gen_cfg["temperature"]) if gen_cfg.get("temperature") is not None else None
    top_p_raw = gen_cfg.get("topP") if gen_cfg.get("topP") is not None else gen_cfg.get("top_p")
    top_p = float(top_p_raw) if top_p_raw is not None else None
    top_k_raw = gen_cfg.get("topK") if gen_cfg.get("topK") is not None else gen_cfg.get("top_k")
    top_k = int(top_k_raw) if top_k_raw is not None else None
    stops = gen_cfg.get("stopSequences") or gen_cfg.get("stop_sequences")
    tools = _normalize_gemini_tools(body.get("tools"))
    tool_choice = _normalize_gemini_tool_choice(body.get("toolConfig") or body.get("tool_config"))
    session_hint = body.get("cachedContent") or body.get("cached_content") or body.get("session_id")
    thinking_cfg = gen_cfg.get("thinkingConfig") or gen_cfg.get("thinking_config")
    enable_thinking: Optional[bool] = body.get("enable_thinking")
    if enable_thinking is None and isinstance(thinking_cfg, dict):
        budget = thinking_cfg.get("thinkingBudget")
        if budget is None:
            budget = thinking_cfg.get("thinking_budget")
        if budget is not None:
            try:
                enable_thinking = int(budget) > 0
            except (TypeError, ValueError):
                pass
        elif "includeThoughts" in thinking_cfg or "include_thoughts" in thinking_cfg:
            inc = thinking_cfg.get("includeThoughts", thinking_cfg.get("include_thoughts"))
            if isinstance(inc, bool):
                enable_thinking = inc

    return {
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stops": stops,
        "session_hint": str(session_hint) if session_hint else None,
        "chat_template_kwargs": body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else None,
        "enable_thinking": enable_thinking,
    }


def openai_tool_calls_to_gemini_parts(tool_calls: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert extracted OpenAI tool calls into Gemini ``functionCall`` parts."""
    parts: list[dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    parsed_args = {"value": parsed_args}
            except Exception:
                parsed_args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {}
        parts.append(
            {
                "functionCall": {
                    "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                    "name": str(fn.get("name") or ""),
                    "args": parsed_args,
                }
            }
        )
    return parts


def build_gemini_response(
    *,
    response_id: str,
    model: str,
    text: str = "",
    reasoning_text: str = "",
    tool_calls: Sequence[dict[str, Any]] = (),
    prompt_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    cached_tokens: int = 0,
    finish_reason: Optional[str] = None,
    lkvf_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Construct a standard Google Gemini ``GenerateContentResponse`` JSON object."""
    parts: list[dict[str, Any]] = []
    if reasoning_text:
        parts.append({"text": reasoning_text, "thought": True})
    if text:
        parts.append({"text": text})
    if tool_calls:
        parts.extend(openai_tool_calls_to_gemini_parts(tool_calls))
    if not parts:
        parts.append({"text": ""})

    candidate: dict[str, Any] = {
        "content": {
            "role": "model",
            "parts": parts,
        },
        "index": 0,
    }
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason

    resp: dict[str, Any] = {
        "candidates": [candidate],
        "modelVersion": model,
        "responseId": response_id,
    }
    if prompt_tokens is not None and output_tokens is not None:
        usage: dict[str, Any] = {
            "promptTokenCount": int(prompt_tokens),
            "candidatesTokenCount": int(output_tokens),
            "totalTokenCount": int(prompt_tokens) + int(output_tokens),
        }
        if cached_tokens > 0:
            usage["cachedContentTokenCount"] = int(cached_tokens)
        resp["usageMetadata"] = usage
    if lkvf_meta is not None:
        resp["lkvf"] = lkvf_meta
    return resp
