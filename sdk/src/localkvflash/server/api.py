"""Local OpenAI-compatible & Ollama-compatible HTTP API, /lkvf/* endpoints, and built-in WebUI.

Zero-config integration features:
- Full CORS support for browser-based LM clients (Chatbox Web, LobeChat, Open WebUI, etc.)
- Automatic deterministic `session_id` derivation from opening prompt prefix when external
  clients (Cursor, Cherry Studio, Cline, Continue, LangChain) do not send `session_id`
- Tolerates placeholder `Bearer xxx` headers when `server.api_key` is empty
- Lightweight Ollama compatibility (`/api/tags`, `/api/chat`, `/api/generate`, `/api/version`)
- Optional `--no-ui` headless mode
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import psutil
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from localkvflash import __version__
from localkvflash.backends.base import CacheBackend, GenerationMetrics
from localkvflash.bench.report import compute_unlocked_ram_tiers
from localkvflash.config import LFConfig, save_config, set_config_key
from localkvflash.core.hardware import list_candidate_disks, probe_disk
from localkvflash.core.model_compat import TOP10_MODEL_FAMILIES
from localkvflash.runtime import RuntimeController

def _resolve_webui_html_path() -> Path:
    env_override = os.environ.get("LKVF_WEBUI_HTML")
    if env_override:
        p = Path(env_override).expanduser()
        if p.exists():
            return p
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "webui" / "index.html",             # Bundled inside installed wheel
        here.parents[4] / "app" / "webui" / "index.html", # Monorepo sibling app/webui/
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


_WEBUI_HTML_PATH = _resolve_webui_html_path()


class ChatMessage(BaseModel):
    role: str
    content: Any  # str or OpenAI content parts list


class ChatCompletionRequest(BaseModel):
    model: str = "local"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=512, ge=1, le=32768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    stream: bool = False
    session_id: Optional[str] = None


class OllamaChatRequest(BaseModel):
    model: str = "local"
    messages: list[ChatMessage]
    stream: bool = True
    options: Optional[dict[str, Any]] = None


class OllamaGenerateRequest(BaseModel):
    model: str = "local"
    prompt: str
    stream: bool = True
    options: Optional[dict[str, Any]] = None


class QuotaUpdateRequest(BaseModel):
    quota: str


class LifecycleUpdateRequest(BaseModel):
    lifecycle: str  # ephemeral | pin_only | persistent


class ConfigPatchRequest(BaseModel):
    values: dict[str, Any]


class ModelLoadRequest(BaseModel):
    model_path: str
    draft_path: Optional[str] = "auto"


class ModelImportRequest(BaseModel):
    path: str


class AcceleratorToggleRequest(BaseModel):
    enabled: bool


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _normalize_messages(messages: Sequence[ChatMessage]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": _flatten_content(m.content)} for m in messages]


def _derive_title(messages: Sequence[dict[str, str]]) -> str:
    for m in messages:
        if m.get("role") == "user" and m.get("content", "").strip():
            return m["content"].strip().splitlines()[0][:48]
    return ""


def derive_auto_session_id(
    messages: Sequence[dict[str, str]],
    explicit_session_id: Optional[str] = None,
    header_session_id: Optional[str] = None,
) -> str:
    """Resolve explicit session ID or deterministically fingerprint the opening turn.

    Allows third-party OpenAI/Ollama clients (which never send `session_id`) to keep
    multi-turn conversations grouped into one stable session with 100% RAM/SSD cache reuse.
    """
    if explicit_session_id and explicit_session_id.strip():
        return explicit_session_id.strip()
    if header_session_id and header_session_id.strip():
        return header_session_id.strip()

    anchor: list[str] = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        if role == "system" and not anchor:
            anchor.append(f"sys:{content[:512]}")
        elif role == "user":
            anchor.append(f"usr:{content[:512]}")
            break
    if not anchor:
        return f"api-{uuid.uuid4().hex[:10]}"
    digest = hashlib.sha256("\n".join(anchor).encode("utf-8")).hexdigest()[:12]
    return f"auto-{digest}"


def create_app(
    backend: CacheBackend | RuntimeController | None,
    config: LFConfig,
    model_name: str = "",
    enable_webui: bool = True,
) -> FastAPI:
    rt = (
        backend
        if isinstance(backend, RuntimeController)
        else RuntimeController(config=config, backend=backend, model_name=model_name)
    )
    app = FastAPI(title="LocalKVFlash Local Engine", version=__version__)
    app.state.runtime = rt
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _require_ready() -> CacheBackend:
        if rt.is_paused:
            raise HTTPException(status_code=503, detail="LocalKVFlash is paused. Click Resume to continue.")
        if not rt.is_model_loaded or rt.backend is None:
            raise HTTPException(
                status_code=503,
                detail="No model loaded. Load or import a model in LocalKVFlash first.",
            )
        return rt.backend

    def _compute_system_prefix_boundary(
        be: CacheBackend,
        msg_dicts: list[dict[str, str]],
        prompt_tokens: Sequence[int],
    ) -> int:
        """Return exact token boundary of leading system/developer prompt (for Agent cross-session sharing)."""
        sys_msgs: list[dict[str, str]] = []
        for m in msg_dicts:
            if m.get("role") in ("system", "developer"):
                sys_msgs.append(m)
            else:
                break
        if not sys_msgs or len(sys_msgs) >= len(msg_dicts):
            return 0
        try:
            sys_tokens = be.encode_messages(sys_msgs, add_generation_prompt=False)
        except Exception:
            return 0
        # Verify exact prefix match (some chat templates merge system into first user turn)
        lcp = 0
        limit = min(len(sys_tokens), len(prompt_tokens) - 1)
        while lcp < limit and int(sys_tokens[lcp]) == int(prompt_tokens[lcp]):
            lcp += 1
        return lcp if lcp >= 128 else 0

    def _stream_with_cancel(be: CacheBackend, **kwargs: Any):
        cancel_ev = rt.begin_generation()
        # Pass optional kwargs only if backend supports them (keeps stub test backends compatible)
        import inspect

        sig = inspect.signature(be.stream_generate)
        if "cancel_event" in sig.parameters:
            kwargs["cancel_event"] = cancel_ev
        if "prefix_boundary_tokens" not in sig.parameters:
            kwargs.pop("prefix_boundary_tokens", None)
        try:
            yield from be.stream_generate(**kwargs)
        finally:
            cancel_ev.set()
            rt.end_generation(cancel_ev)

    def _generate_with_opts(be: CacheBackend, **kwargs: Any):
        import inspect

        sig = inspect.signature(be.generate)
        if "prefix_boundary_tokens" not in sig.parameters:
            kwargs.pop("prefix_boundary_tokens", None)
        return be.generate(**kwargs)

    live_telemetry: dict[str, Any] = {
        "last_decode_tps": 0.0,
        "peak_decode_tps": 0.0,
        "last_ssd_read_gbps": 0.0,
        "peak_ssd_read_gbps": 0.0,
        "last_ttft_seconds": 0.0,
        "total_requests": 0,
    }
    recent_events: deque[dict[str, Any]] = deque(maxlen=60)

    def _record_metrics(m: GenerationMetrics, endpoint: str = "/v1/chat/completions") -> None:
        live_telemetry["total_requests"] += 1
        live_telemetry["last_ttft_seconds"] = round(m.ttft_seconds, 4)
        if m.decode_tps > 0:
            live_telemetry["last_decode_tps"] = round(m.decode_tps, 2)
            live_telemetry["peak_decode_tps"] = round(
                max(live_telemetry["peak_decode_tps"], m.decode_tps), 2
            )
        if m.bytes_read > 0 and m.restore_io_seconds > 0:
            gbps = (m.bytes_read / (1024**3)) / m.restore_io_seconds
            live_telemetry["last_ssd_read_gbps"] = round(gbps, 2)
            live_telemetry["peak_ssd_read_gbps"] = round(
                max(live_telemetry["peak_ssd_read_gbps"], gbps), 2
            )
        recent_events.appendleft(
            {
                "ts": datetime.now().strftime("%H:%M:%S"),
                "endpoint": endpoint,
                "slot_id": m.session_id,
                "source": m.restore_source.upper(),
                "matched_tokens": m.matched_tokens,
                "total_tokens": m.total_prompt_tokens + m.decode_tokens,
                "ttft_s": round(m.ttft_seconds, 3),
                "decode_tps": round(m.decode_tps, 1),
                "accelerator": m.accelerator_mode or rt.accelerator_info().get("mode", "none"),
                "avg_tokens_per_step": round(m.avg_tokens_per_step, 2),
                "tokens_per_cycle": round(m.tokens_per_cycle, 2),
                "accept_rate": round(m.accept_rate, 3),
                "draft_precision": m.draft_precision or rt.accelerator_info().get("draft_precision", ""),
                "circuit_breaks": m.circuit_breaks,
            }
        )

    def _verify_auth(authorization: Optional[str] = Header(default=None)) -> None:
        if not config.server.api_key:
            return
        expected = f"Bearer {config.server.api_key}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")

    @app.get("/", response_class=HTMLResponse)
    def webui_index() -> HTMLResponse:
        html_path = _resolve_webui_html_path()
        if enable_webui and html_path.exists():
            return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
        return HTMLResponse(
            f"<h1>LocalKVFlash v{__version__} API Running</h1>"
            f"<p>OpenAI Base URL: <code>/v1</code> | Ollama URL: <code>/api</code> | Model: <code>{rt.model_name or 'none'}</code></p>"
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "state": rt.state,
            "paused": rt.is_paused,
            "model_loaded": rt.is_model_loaded,
            "version": __version__,
            "model": rt.model_name,
            "backend": rt.backend.name if rt.backend is not None else "none",
            "accelerator": rt.accelerator_info(),
            "architecture": rt.backend.architecture_info() if rt.is_model_loaded and rt.backend else {},
        }

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        if rt.is_paused or not rt.is_model_loaded:
            raise HTTPException(
                status_code=503,
                detail=f"Not ready (state={rt.state})",
            )
        return {"ready": True, "state": rt.state, "model": rt.model_name}

    # -------------------- OpenAI-Compatible API --------------------
    @app.get("/v1/models", dependencies=[Depends(_verify_auth)])
    def list_models() -> dict[str, Any]:
        data = []
        if rt.is_model_loaded:
            data.append(
                {
                    "id": rt.model_name,
                    "object": "model",
                    "owned_by": "localkvflash",
                }
            )
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions", dependencies=[Depends(_verify_auth)])
    def chat_completions(
        req: ChatCompletionRequest,
        x_session_id: Optional[str] = Header(default=None),
    ) -> Any:
        be = _require_ready()
        active_model = rt.model_name
        msg_dicts = _normalize_messages(req.messages)
        session_id = derive_auto_session_id(
            msg_dicts, explicit_session_id=req.session_id, header_session_id=x_session_id
        )
        title = _derive_title(msg_dicts)
        prompt_tokens = be.encode_messages(msg_dicts, add_generation_prompt=True)
        sys_prefix_boundary = _compute_system_prefix_boundary(be, msg_dicts, prompt_tokens)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        active_accel = str(rt.accelerator_info().get("mode", "none"))

        if req.stream:

            def _event_stream():
                reply_chunks: list[str] = []
                for chunk, metrics in _stream_with_cancel(
                    be,
                    session_id=session_id,
                    prompt_tokens=prompt_tokens,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    persist_after_turn=True,
                    title=title,
                    prefix_boundary_tokens=sys_prefix_boundary,
                ):
                    if chunk:
                        reply_chunks.append(chunk)
                        payload = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": active_model,
                            "choices": [
                                {"index": 0, "delta": {"content": chunk}, "finish_reason": None}
                            ],
                        }
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    if metrics is not None:
                        _record_metrics(metrics)
                        full_history = list(msg_dicts) + [
                            {"role": "assistant", "content": "".join(reply_chunks)}
                        ]
                        rt.scheduler.index.replace_messages(session_id, full_history)
                        final_payload = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": active_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "lkvf": {
                                "session_id": metrics.session_id,
                                "restore_source": metrics.restore_source,
                                "matched_tokens": metrics.matched_tokens,
                                "prefill_tokens": metrics.prefill_tokens,
                                "ttft_seconds": round(metrics.ttft_seconds, 4),
                                "decode_tps": round(metrics.decode_tps, 2),
                                "accelerator": metrics.accelerator_mode or active_accel,
                                "avg_tokens_per_step": round(metrics.avg_tokens_per_step, 2),
                                "tokens_per_cycle": round(metrics.tokens_per_cycle, 2),
                                "accept_rate": round(metrics.accept_rate, 3),
                                "draft_precision": metrics.draft_precision or str(rt.accelerator_info().get("draft_precision", "")),
                                "circuit_breaks": metrics.circuit_breaks,
                                **({"stage_ms": metrics.stage_ms} if metrics.stage_ms else {}),
                            },
                        }
                        yield f"data: {json.dumps(final_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _event_stream(),
                media_type="text/event-stream",
                headers={"X-LKVF-Accelerator": active_accel},
            )

        result = _generate_with_opts(
            be,
            session_id=session_id,
            prompt_tokens=prompt_tokens,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            persist_after_turn=True,
            title=title,
            prefix_boundary_tokens=sys_prefix_boundary,
        )
        full_history = list(msg_dicts) + [{"role": "assistant", "content": result.text}]
        rt.scheduler.index.replace_messages(session_id, full_history)
        m = result.metrics
        _record_metrics(m)
        accel_mode = m.accelerator_mode or active_accel
        body = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": active_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": m.total_prompt_tokens,
                "completion_tokens": m.decode_tokens,
                "total_tokens": m.total_prompt_tokens + m.decode_tokens,
            },
            "lkvf": {
                "session_id": m.session_id,
                "restore_source": m.restore_source,
                "matched_tokens": m.matched_tokens,
                "prefill_tokens": m.prefill_tokens,
                "ttft_seconds": round(m.ttft_seconds, 4),
                "decode_tps": round(m.decode_tps, 2),
                "bytes_read": m.bytes_read,
                "accelerator": accel_mode,
                "avg_tokens_per_step": round(m.avg_tokens_per_step, 2),
                "tokens_per_cycle": round(m.tokens_per_cycle, 2),
                "accept_rate": round(m.accept_rate, 3),
                "draft_precision": m.draft_precision or str(rt.accelerator_info().get("draft_precision", "")),
                "circuit_breaks": m.circuit_breaks,
                **({"stage_ms": m.stage_ms} if m.stage_ms else {}),
            },
        }
        draft_prec = m.draft_precision or str(rt.accelerator_info().get("draft_precision", ""))
        return JSONResponse(
            content=body,
            headers={
                "X-LKVF-Accelerator": accel_mode,
                "X-LKVF-Accept-Len": f"{m.avg_tokens_per_step:.2f}",
                "X-LKVF-Tokens-Per-Cycle": f"{m.tokens_per_cycle:.2f}",
                "X-LKVF-Accept-Rate": f"{m.accept_rate:.3f}",
                "X-LKVF-Draft-Precision": draft_prec or "none",
                "X-LKVF-Restore-Source": m.restore_source,
                "X-LKVF-Matched-Tokens": str(m.matched_tokens),
                "X-LKVF-Decode-TPS": f"{m.decode_tps:.2f}",
            },
        )

    # -------------------- Lightweight Ollama-Compatible API --------------------
    @app.get("/api/version")
    def ollama_version() -> dict[str, str]:
        return {"version": f"localkvflash-{__version__}"}

    @app.get("/api/tags", dependencies=[Depends(_verify_auth)])
    def ollama_tags() -> dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        if not rt.is_model_loaded or rt.backend is None:
            return {"models": []}
        be = rt.backend
        active_model = rt.model_name
        return {
            "models": [
                {
                    "name": active_model,
                    "model": active_model,
                    "modified_at": now_iso,
                    "size": be.active_memory_bytes(),
                    "digest": be.model_fingerprint()[:16],
                    "details": {
                        "family": be.architecture_info().get("family", "open"),
                        "format": be.name,
                    },
                }
            ]
        }

    @app.post("/api/chat", dependencies=[Depends(_verify_auth)])
    def ollama_chat(
        req: OllamaChatRequest,
        x_session_id: Optional[str] = Header(default=None),
    ) -> Any:
        be = _require_ready()
        active_model = rt.model_name
        msg_dicts = _normalize_messages(req.messages)
        session_id = derive_auto_session_id(msg_dicts, header_session_id=x_session_id)
        title = _derive_title(msg_dicts)
        prompt_tokens = be.encode_messages(msg_dicts, add_generation_prompt=True)
        opts = req.options or {}
        max_tokens = int(opts.get("num_predict", 512))
        temperature = float(opts.get("temperature", 0.0))
        top_p = float(opts.get("top_p", 0.95))

        if req.stream:

            def _ndjson():
                reply_chunks: list[str] = []
                for chunk, metrics in _stream_with_cancel(
                    be,
                    session_id=session_id,
                    prompt_tokens=prompt_tokens,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    persist_after_turn=True,
                    title=title,
                ):
                    now_iso = datetime.now(timezone.utc).isoformat()
                    if chunk:
                        reply_chunks.append(chunk)
                        yield json.dumps(
                            {
                                "model": active_model,
                                "created_at": now_iso,
                                "message": {"role": "assistant", "content": chunk},
                                "done": False,
                            },
                            ensure_ascii=False,
                        ) + "\n"
                    if metrics is not None:
                        _record_metrics(metrics, endpoint="/api/chat")
                        rt.scheduler.index.replace_messages(
                            session_id,
                            list(msg_dicts) + [{"role": "assistant", "content": "".join(reply_chunks)}],
                        )
                        yield json.dumps(
                            {
                                "model": active_model,
                                "created_at": now_iso,
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                                "prompt_eval_count": metrics.total_prompt_tokens,
                                "eval_count": metrics.decode_tokens,
                            },
                            ensure_ascii=False,
                        ) + "\n"

            return StreamingResponse(_ndjson(), media_type="application/x-ndjson")

        res = be.generate(
            session_id=session_id,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            persist_after_turn=True,
            title=title,
        )
        _record_metrics(res.metrics, endpoint="/api/chat")
        rt.scheduler.index.replace_messages(
            session_id, list(msg_dicts) + [{"role": "assistant", "content": res.text}]
        )
        return {
            "model": active_model,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "message": {"role": "assistant", "content": res.text},
            "done": True,
            "prompt_eval_count": res.metrics.total_prompt_tokens,
            "eval_count": res.metrics.decode_tokens,
        }

    @app.post("/api/generate", dependencies=[Depends(_verify_auth)])
    def ollama_generate(req: OllamaGenerateRequest) -> Any:
        be = _require_ready()
        active_model = rt.model_name
        prompt_tokens = be.encode_text(req.prompt)
        session_id = derive_auto_session_id([{"role": "user", "content": req.prompt}])
        opts = req.options or {}
        max_tokens = int(opts.get("num_predict", 512))
        temperature = float(opts.get("temperature", 0.0))
        top_p = float(opts.get("top_p", 0.95))

        if req.stream:

            def _ndjson():
                for chunk, metrics in _stream_with_cancel(
                    be,
                    session_id=session_id,
                    prompt_tokens=prompt_tokens,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    persist_after_turn=True,
                ):
                    now_iso = datetime.now(timezone.utc).isoformat()
                    if chunk:
                        yield json.dumps(
                            {
                                "model": active_model,
                                "created_at": now_iso,
                                "response": chunk,
                                "done": False,
                            },
                            ensure_ascii=False,
                        ) + "\n"
                    if metrics is not None:
                        _record_metrics(metrics, endpoint="/api/generate")
                        yield json.dumps(
                            {
                                "model": active_model,
                                "created_at": now_iso,
                                "response": "",
                                "done": True,
                                "prompt_eval_count": metrics.total_prompt_tokens,
                                "eval_count": metrics.decode_tokens,
                            },
                            ensure_ascii=False,
                        ) + "\n"

            return StreamingResponse(_ndjson(), media_type="application/x-ndjson")

        res = be.generate(
            session_id=session_id,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            persist_after_turn=True,
        )
        _record_metrics(res.metrics, endpoint="/api/generate")
        return {
            "model": active_model,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "response": res.text,
            "done": True,
            "prompt_eval_count": res.metrics.total_prompt_tokens,
            "eval_count": res.metrics.decode_tokens,
        }

    # -------------------- LocalKVFlash Management & Telemetry API --------------------
    @app.get("/lkvf/status", dependencies=[Depends(_verify_auth)])
    def lkvf_status() -> dict[str, Any]:
        snap = rt.scheduler.status_snapshot()
        active_mem = rt.backend.active_memory_bytes() if (rt.is_model_loaded and rt.backend) else 0
        cold = rt.backend.cold_table_summary() if (rt.is_model_loaded and rt.backend) else {
            "count": 0, "total_bytes_offloaded": 0, "tables": []
        }
        vm = psutil.virtual_memory()
        snap["version"] = __version__
        snap["state"] = rt.state
        snap["paused"] = rt.is_paused
        snap["loading_model"] = rt._loading_model
        snap["model_loaded"] = rt.is_model_loaded
        snap["model"] = rt.model_name
        snap["accelerator_enabled"] = rt.accelerator_enabled
        snap["accelerator"] = rt.accelerator_info()
        snap["active_gpu_memory_bytes"] = active_mem
        snap["ram_system_used_bytes"] = int(vm.used)
        snap["ram_system_available_bytes"] = int(vm.available)
        snap["architecture"] = rt.backend.architecture_info() if (rt.is_model_loaded and rt.backend) else {}
        snap["cold_tables"] = cold
        snap["saved_prefill_seconds_est"] = round(snap["saved_prefill_tokens"] / 450.0, 2)
        snap["throughput"] = dict(live_telemetry)
        snap["unlocked_hardware"] = compute_unlocked_ram_tiers(
            active_ram_bytes=active_mem,
            cold_tables_offloaded_bytes=int(cold.get("total_bytes_offloaded", 0)),
        )
        return snap

    @app.get("/lkvf/models", dependencies=[Depends(_verify_auth)])
    def lkvf_list_models() -> dict[str, Any]:
        return {
            "active_model": rt.model_name,
            "active_path": rt._model_path,
            "accelerator": rt.accelerator_info(),
            **rt.scan_models(),
        }

    @app.post("/lkvf/models/scan", dependencies=[Depends(_verify_auth)])
    def lkvf_scan_models() -> dict[str, Any]:
        return {
            "active_model": rt.model_name,
            "active_path": rt._model_path,
            **rt.scan_models(),
        }

    @app.post("/lkvf/models/import", dependencies=[Depends(_verify_auth)])
    def lkvf_import_model(req: ModelImportRequest) -> dict[str, Any]:
        try:
            return rt.import_model(req.path)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/lkvf/model/load", dependencies=[Depends(_verify_auth)])
    def lkvf_load_model(req: ModelLoadRequest) -> dict[str, Any]:
        try:
            return rt.load_model(req.model_path, draft_path=req.draft_path)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/lkvf/model/eject", dependencies=[Depends(_verify_auth)])
    def lkvf_eject_model() -> dict[str, Any]:
        return rt.eject_model()

    @app.post("/lkvf/pause", dependencies=[Depends(_verify_auth)])
    def lkvf_pause() -> dict[str, Any]:
        return rt.pause()

    @app.post("/lkvf/resume", dependencies=[Depends(_verify_auth)])
    def lkvf_resume() -> dict[str, Any]:
        return rt.resume()

    @app.post("/lkvf/abort", dependencies=[Depends(_verify_auth)])
    def lkvf_abort() -> dict[str, Any]:
        return {"aborted": rt.abort_active()}

    @app.get("/lkvf/events", dependencies=[Depends(_verify_auth)])
    def lkvf_events() -> list[dict[str, Any]]:
        """Return recent anonymized proxy KV-cache events (metadata only, never prompt text)."""
        return list(recent_events)

    @app.delete("/lkvf/events", dependencies=[Depends(_verify_auth)])
    def lkvf_clear_events() -> dict[str, Any]:
        """Clear all live proxy runtime log entries."""
        cleared = len(recent_events)
        recent_events.clear()
        return {"cleared": cleared}

    @app.get("/lkvf/config", dependencies=[Depends(_verify_auth)])
    def lkvf_get_config() -> dict[str, Any]:
        return {
            "hardware": dict(config.hardware.__dict__),
            "memory": dict(config.memory.__dict__),
            "ssd": dict(config.ssd.__dict__),
            "server": dict(config.server.__dict__),
        }

    @app.post("/lkvf/config", dependencies=[Depends(_verify_auth)])
    def lkvf_patch_config(req: ConfigPatchRequest) -> dict[str, Any]:
        updated: dict[str, Any] = {}
        for dotted_key, val in req.values.items():
            raw_val = str(val)
            if dotted_key == "ssd.cache_dir":
                disk = probe_disk(Path(raw_val))
                if disk.is_hdd and config.ssd.require_ssd:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Rejected mechanical HDD '{disk.volume_name or disk.mount_point}'. Choose an SSD.",
                    )
            try:
                updated[dotted_key] = set_config_key(config, dotted_key, raw_val)
            except (KeyError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        save_config(config)
        q = rt.scheduler.resolve_quota()
        return {
            "updated": updated,
            "quota_summary": q.summary(),
            "effective_limit_bytes": q.effective_limit_bytes,
            "max_safe_limit_bytes": q.max_safe_limit_bytes,
            "config": {
                "hardware": dict(config.hardware.__dict__),
                "memory": dict(config.memory.__dict__),
                "ssd": dict(config.ssd.__dict__),
                "server": dict(config.server.__dict__),
            },
        }

    @app.get("/lkvf/models/compat", dependencies=[Depends(_verify_auth)])
    def lkvf_models_compat() -> list[dict[str, Any]]:
        return [
            {
                "family": s.family,
                "display_name": s.display_name,
                "model_types": list(s.model_types),
                "attention_pattern": s.attention_pattern,
                "expected_caches": list(s.expected_caches),
                "supports_cold_table_offload": s.supports_cold_table_offload,
                "notes": s.notes,
            }
            for s in TOP10_MODEL_FAMILIES
        ]

    @app.post("/lkvf/accelerator/toggle", dependencies=[Depends(_verify_auth)])
    def lkvf_accelerator_toggle(req: AcceleratorToggleRequest) -> dict[str, Any]:
        return rt.set_accelerator_enabled(req.enabled)

    @app.get("/lkvf/accelerators", dependencies=[Depends(_verify_auth)])
    def lkvf_accelerators() -> dict[str, Any]:
        from localkvflash.backends.accelerators.matcher import build_accelerator_plan

        scanned = rt.scan_models()
        models = scanned.get("models", [])
        plans = [
            build_accelerator_plan(m["path"], local_models=models).to_dict()
            for m in models
        ]
        return {
            "active": rt.accelerator_info(),
            "models": plans,
        }

    @app.get("/lkvf/disks", dependencies=[Depends(_verify_auth)])
    def lkvf_disks() -> list[dict[str, Any]]:
        active_mp = probe_disk(config.resolved_cache_dir()).mount_point
        out: list[dict[str, Any]] = []
        for d in list_candidate_disks():
            out.append(
                {
                    "volume_name": d.volume_name,
                    "mount_point": str(d.mount_point),
                    "location_label": d.location_label,
                    "bus_protocol": d.bus_protocol,
                    "is_ssd": d.is_ssd,
                    "is_hdd": d.is_hdd,
                    "is_internal": d.is_internal,
                    "eligible": not d.is_hdd,
                    "active": d.mount_point == active_mp,
                    "free_bytes": d.free_bytes,
                    "total_bytes": d.total_bytes,
                }
            )
        return out

    @app.get("/lkvf/sessions", dependencies=[Depends(_verify_auth)])
    def lkvf_sessions() -> list[dict[str, Any]]:
        sessions = rt.scheduler.index.list_sessions()
        return [
            {
                "session_id": s.session_id,
                "title": s.title,
                "total_tokens": s.total_tokens,
                "kv_bytes": s.kv_bytes,
                "state_bytes": s.state_bytes,
                "pinned": s.pinned,
                "location": s.location,
                "last_access_ts": s.last_access_ts,
            }
            for s in sessions
        ]

    @app.get("/lkvf/sessions/{session_id}/messages", dependencies=[Depends(_verify_auth)])
    def lkvf_session_messages(session_id: str) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "messages": rt.scheduler.index.get_messages(session_id),
        }

    @app.delete("/lkvf/sessions/{session_id}", dependencies=[Depends(_verify_auth)])
    def lkvf_delete_session(session_id: str) -> dict[str, Any]:
        rt.scheduler.evict_hot_session(session_id, persist=False)
        deleted = rt.scheduler.index.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
        return {"session_id": session_id, "deleted": True}

    @app.post("/lkvf/sessions/{session_id}/pin", dependencies=[Depends(_verify_auth)])
    def lkvf_pin(session_id: str, pinned: bool = True) -> dict[str, Any]:
        ok = rt.scheduler.index.set_session_pinned(session_id, pinned)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
        return {"session_id": session_id, "pinned": pinned}

    @app.post("/lkvf/cache/prune", dependencies=[Depends(_verify_auth)])
    def lkvf_prune(compact: bool = False) -> dict[str, Any]:
        pruned = rt.scheduler.prune_unreferenced_slabs()
        compacted_slabs = 0
        compacted_bytes = 0
        if compact:
            compacted_slabs, compacted_bytes = rt.scheduler.compact_slabs(dead_ratio_threshold=0.50)
        return {
            "pruned_bytes": pruned,
            "compacted_slabs": compacted_slabs,
            "compacted_bytes": compacted_bytes,
        }

    @app.post("/lkvf/config/quota", dependencies=[Depends(_verify_auth)])
    def lkvf_update_quota(req: QuotaUpdateRequest) -> dict[str, Any]:
        set_config_key(config, "ssd.quota", req.quota)
        save_config(config)
        q = rt.scheduler.resolve_quota()
        return {
            "quota": config.ssd.quota,
            "mode": q.mode,
            "effective_limit_bytes": q.effective_limit_bytes,
            "max_safe_limit_bytes": q.max_safe_limit_bytes,
            "summary": q.summary(),
        }

    @app.post("/lkvf/config/lifecycle", dependencies=[Depends(_verify_auth)])
    def lkvf_update_lifecycle(req: LifecycleUpdateRequest) -> dict[str, Any]:
        val = req.lifecycle.strip().lower()
        if val not in ("ephemeral", "pin_only", "persistent"):
            raise HTTPException(status_code=400, detail="lifecycle must be ephemeral | pin_only | persistent")
        set_config_key(config, "ssd.lifecycle", val)
        save_config(config)
        return {"lifecycle": config.ssd.lifecycle}

    @app.post("/lkvf/bench/quick", dependencies=[Depends(_verify_auth)])
    def lkvf_quick_bench() -> dict[str, Any]:
        """Run a lightweight (~3-10s) live health & user-impact check on the loaded model."""
        from localkvflash.bench.runner import run_live_quick_check

        be = _require_ready()
        return run_live_quick_check(backend=be, config=config)

    return app
