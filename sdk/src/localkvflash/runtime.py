"""Minimalist Runtime Controller (Layer 2) implementing the 6 core LLM primitives.

Primitives:
1. Load / Switch / Eject model (including empty-launch with zero models loaded)
2. Pause / Resume runtime (HTTP 503 on pause + immediate hot-RAM flush to SSD)
3. Cancel / Abort active generation (on client disconnect or manual abort)
4. Idle TTL (delegated to scheduler RAM reclaim + optional model idle unload)
5. Scan / Import local models + automatic DFlash2/draft pairing
6. Unified FlashKernel lifecycle & status snapshot
"""

from __future__ import annotations

import functools
import inspect
import logging
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional

from localkvflash.backends.base import CacheBackend
from localkvflash.config import LFConfig
from localkvflash.core.engine_worker import EngineExecutor
from localkvflash.core.kernel import BasePlugin, FlashKernel
from localkvflash.core.model_registry import (
    DEFAULT_REGISTRY_PATH,
    import_model_path,
    scan_registered_models,
)
from localkvflash.core.scheduler import TieredCacheScheduler

logger = logging.getLogger(__name__)


class _SchedulerPlugin(BasePlugin):
    def __init__(self, scheduler: TieredCacheScheduler) -> None:
        super().__init__(name="tiered_scheduler", kind="storage")
        self.scheduler = scheduler

    def pause(self) -> None:
        super().pause()
        self.scheduler.evict_all_hot(persist=True)

    def dispose(self) -> None:
        super().dispose()


class RuntimeController:
    """Thread-safe controller for LocalKVFlash's 6 minimalist runtime primitives."""

    def __init__(
        self,
        config: LFConfig,
        backend: Optional[CacheBackend] = None,
        model_name: str = "",
        *,
        registry_path: Path = DEFAULT_REGISTRY_PATH,
    ) -> None:
        self.config = config
        self.registry_path = registry_path
        self.kernel = FlashKernel()

        self._lock = threading.RLock()
        self._paused: bool = False
        self._accelerator_enabled: bool = True
        self._loading_model: str = ""
        self._active_cancels: set[threading.Event] = set()
        self._model_name: str = model_name
        self._model_path: Optional[str] = None
        self.executor = EngineExecutor(thread_name="lkvf-gpu-engine")

        self.backend: Optional[CacheBackend] = backend
        if backend is not None:
            self.scheduler: TieredCacheScheduler = backend.scheduler
            if getattr(backend, "model_path", None) is not None:
                self._model_path = str(backend.model_path)
            if not self._model_name and self._model_path:
                self._model_name = Path(self._model_path).name
        else:
            self.scheduler = TieredCacheScheduler(config=config, as_mlx=False)

        self.kernel.register(_SchedulerPlugin(self.scheduler), auto_start=True)
        self.kernel.start_all()

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def accelerator_enabled(self) -> bool:
        return self._accelerator_enabled

    def set_accelerator_enabled(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable the speculative acceleration engine live (default: enabled)."""
        flag = bool(enabled)
        with self._lock:
            self._accelerator_enabled = flag
            if self.backend is not None and self.is_model_loaded:
                if hasattr(self.backend, "attach_draft_model"):
                    if not flag:
                        self.executor.run_call(
                            self.backend.attach_draft_model,
                            None,
                            enable_prompt_lookup=False,
                            auto_stack=False,
                        )
                    else:
                        resolved_draft: Optional[str] = None
                        if self._model_path:
                            from localkvflash.backends.accelerators.matcher import (
                                build_accelerator_plan,
                            )

                            local_scanned = scan_registered_models(
                                registry_path=self.registry_path
                            ).get("models", [])
                            plan = build_accelerator_plan(
                                self._model_path, local_models=local_scanned
                            )
                            self._accelerator_plan = plan.to_dict()
                            if (
                                plan.selected_kind in ("dflash2", "dflash", "eagle3", "standard")
                                and plan.selected_draft_path
                            ):
                                resolved_draft = plan.selected_draft_path
                        self.executor.run_call(
                            self.backend.attach_draft_model,
                            resolved_draft,
                            enable_prompt_lookup=True,
                        )
                elif hasattr(self.backend, "accelerator_enabled") or self.backend.name == "llama_cpp":
                    setattr(self.backend, "accelerator_enabled", flag)
        return {
            "enabled": self._accelerator_enabled,
            "accelerator": self.accelerator_info(),
        }

    @property
    def is_model_loaded(self) -> bool:
        if self.backend is None:
            return False
        # Stub backends in tests may not set .model; check both
        if hasattr(self.backend, "model") and self.backend.model is None:
            return False
        return True

    @property
    def model_name(self) -> str:
        if not self.is_model_loaded:
            return ""
        return self._model_name or (Path(self._model_path).name if self._model_path else "local")

    @property
    def state(self) -> str:
        if self._paused:
            return "paused"
        if self._loading_model:
            return "loading"
        if not self.is_model_loaded:
            return "empty"
        return "running"

    def begin_generation(self) -> threading.Event:
        """Register a new per-request cancellable generation event."""
        ev = threading.Event()
        with self._lock:
            self._active_cancels.add(ev)
        return ev

    def end_generation(self, ev: threading.Event) -> None:
        with self._lock:
            self._active_cancels.discard(ev)

    def abort_active(self) -> bool:
        """Immediately abort all in-flight and queued generations."""
        with self._lock:
            if not self._active_cancels:
                return False
            for ev in list(self._active_cancels):
                ev.set()
            return True

    async def stream_generation_async(
        self,
        be: CacheBackend,
        *,
        disconnect_check: Optional[Callable[[], Any]] = None,
        keepalive_interval: Optional[float] = None,
        keepalive_sentinel: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Run ``be.stream_generate`` pinned on the single GPU worker thread."""
        cancel_ev = self.begin_generation()
        sig = inspect.signature(be.stream_generate)
        call_kwargs = dict(kwargs)
        if "cancel_event" in sig.parameters:
            call_kwargs["cancel_event"] = cancel_ev
        if "prefix_boundary_tokens" not in sig.parameters:
            call_kwargs.pop("prefix_boundary_tokens", None)
        if "prefix_boundaries" not in sig.parameters:
            call_kwargs.pop("prefix_boundaries", None)
        if "top_k" not in sig.parameters:
            call_kwargs.pop("top_k", None)
        if "min_p" not in sig.parameters:
            call_kwargs.pop("min_p", None)
        # Drop None sampling overrides for backends that expect concrete floats
        if call_kwargs.get("temperature") is None and sig.parameters.get("temperature") is not None:
            if sig.parameters["temperature"].default is not None:
                call_kwargs.pop("temperature", None)
        if call_kwargs.get("top_p") is None and sig.parameters.get("top_p") is not None:
            if sig.parameters["top_p"].default is not None:
                call_kwargs.pop("top_p", None)
        batch_req = None
        if (
            getattr(be, "name", "") == "mlx"
            and getattr(be, "model", None) is not None
            and call_kwargs.get("prompt_tokens")
        ):
            from localkvflash.core.batch_scheduler import BatchedGenerationRequest

            batch_req = BatchedGenerationRequest(
                backend=be,
                session_id=str(call_kwargs.get("session_id") or "default"),
                prompt_tokens=[int(t) for t in call_kwargs["prompt_tokens"]],
                max_tokens=int(call_kwargs.get("max_tokens", 256)),
                temperature=call_kwargs.get("temperature"),
                top_p=call_kwargs.get("top_p"),
                top_k=call_kwargs.get("top_k"),
                min_p=call_kwargs.get("min_p"),
                persist_after_turn=bool(call_kwargs.get("persist_after_turn", True)),
                title=str(call_kwargs.get("title") or ""),
                prefix_boundary_tokens=int(call_kwargs.get("prefix_boundary_tokens", 0)),
                prefix_boundaries=call_kwargs.get("prefix_boundaries"),
                cancel_event=cancel_ev,
                emit_fn=lambda _k, _p: None,
            )

        try:
            bound = functools.partial(be.stream_generate, **call_kwargs)
            async for item in self.executor.stream_async(
                bound,
                cancel_event=cancel_ev,
                disconnect_check=disconnect_check,
                keepalive_interval=keepalive_interval,
                keepalive_sentinel=keepalive_sentinel,
                batch_req=batch_req,
            ):
                yield item
        finally:
            cancel_ev.set()
            self.end_generation(cancel_ev)

    async def run_generation_async(
        self,
        be: CacheBackend,
        **kwargs: Any,
    ) -> Any:
        """Run generation pinned on the single GPU worker thread without blocking ASGI.

        For MLX backends with ``prompt_tokens``, delegates through ``stream_generation_async``
        so concurrent non-streaming requests (and mixed stream + non-stream requests)
        automatically coalesce into Adaptive Continuous Batching while keeping concurrency=1
        on the zero-overhead single-stream speculative path.
        """
        if (
            getattr(be, "name", "") == "mlx"
            and getattr(be, "model", None) is not None
            and kwargs.get("prompt_tokens")
        ):
            from localkvflash.backends.base import GenerationMetrics, GenerationResult

            chunks: list[str] = []
            last_metrics: Optional[GenerationMetrics] = None
            async for delta, metrics in self.stream_generation_async(be, **kwargs):
                if delta:
                    chunks.append(delta)
                if metrics is not None:
                    last_metrics = metrics
            if last_metrics is None:
                last_metrics = GenerationMetrics(session_id=str(kwargs.get("session_id") or "default"))
            return GenerationResult(text="".join(chunks), token_ids=[], metrics=last_metrics)

        cancel_ev = self.begin_generation()
        sig = inspect.signature(be.generate)
        call_kwargs = dict(kwargs)
        if "cancel_event" in sig.parameters:
            call_kwargs["cancel_event"] = cancel_ev
        if "prefix_boundary_tokens" not in sig.parameters:
            call_kwargs.pop("prefix_boundary_tokens", None)
        if "prefix_boundaries" not in sig.parameters:
            call_kwargs.pop("prefix_boundaries", None)
        if "top_k" not in sig.parameters:
            call_kwargs.pop("top_k", None)
        if "min_p" not in sig.parameters:
            call_kwargs.pop("min_p", None)
        if call_kwargs.get("temperature") is None and sig.parameters.get("temperature") is not None:
            if sig.parameters["temperature"].default is not None:
                call_kwargs.pop("temperature", None)
        if call_kwargs.get("top_p") is None and sig.parameters.get("top_p") is not None:
            if sig.parameters["top_p"].default is not None:
                call_kwargs.pop("top_p", None)
        try:
            bound = functools.partial(be.generate, **call_kwargs)
            return await self.executor.run_call_async(
                bound,
                cancel_event=cancel_ev,
            )
        finally:
            cancel_ev.set()
            self.end_generation(cancel_ev)

    def pause(self) -> dict[str, Any]:
        """Pause serving: reject new requests (503), abort active gen, flush hot RAM to SSD."""
        with self._lock:
            self._paused = True
            self.abort_active()
            self.executor.run_call(self.kernel.pause_all)
            if self.backend is not None:
                self.executor.run_call(self.backend.clear_device_cache)
        return self.status()

    def resume(self) -> dict[str, Any]:
        """Resume serving requests immediately."""
        with self._lock:
            self._paused = False
            self.kernel.resume_all()
        return self.status()

    def eject_model(self) -> dict[str, Any]:
        """Unload active model & draft weights to immediately return 100% model RAM."""
        with self._lock:
            self.abort_active()
            if self.backend is not None:
                if hasattr(self.backend, "unload_model"):
                    self.executor.run_call(self.backend.unload_model)
                else:
                    self.executor.run_call(self.scheduler.evict_all_hot, True)
                    self.executor.run_call(self.backend.clear_device_cache)
                    self.backend = None
            self._model_name = ""
            self._model_path = None
        return self.status()

    def load_model(
        self,
        model_path: str | Path,
        *,
        draft_path: str | None = "auto",
    ) -> dict[str, Any]:
        """Load or hot-switch the active model (and optional/auto-paired draft accelerator)."""
        target = Path(model_path).expanduser().resolve()
        if not target.exists():
            raise FileNotFoundError(f"Model path not found: {target}")

        display = target.stem if target.is_file() else target.name
        self._loading_model = display
        try:
            with self._lock:
                self.abort_active()
                # Unload previous model cleanly first so we never double-allocate RAM
                if self.is_model_loaded:
                    self.eject_model()

                is_gguf = target.is_file() and target.suffix.lower() == ".gguf"
                if is_gguf:
                    from localkvflash.backends.accelerators.matcher import build_accelerator_plan
                    from localkvflash.backends.llama_cpp_backend import LlamaCppBackend

                    self.scheduler.as_mlx = False
                    backend: CacheBackend = LlamaCppBackend(config=self.config, scheduler=self.scheduler)
                    self.executor.run_call(backend.load, str(target))
                    setattr(backend, "accelerator_enabled", self._accelerator_enabled)
                    self._accelerator_plan = build_accelerator_plan(target).to_dict()
                else:
                    from localkvflash.backends.mlx_backend import MLXBackend

                    if isinstance(self.backend, MLXBackend):
                        backend = self.backend
                    else:
                        # Switch scheduler to MLX arrays when transitioning from empty boot
                        self.scheduler.as_mlx = True
                        backend = MLXBackend(config=self.config, scheduler=self.scheduler)
                    self.executor.run_call(backend.load, str(target))

                    # Auto-stack highest-priority compatible accelerator (DFlash2 > DFlash v1 > MTP > EAGLE-3 > tiny Standard > PromptLookup+async_eval)
                    from localkvflash.backends.accelerators.matcher import build_accelerator_plan

                    local_scanned = scan_registered_models(registry_path=self.registry_path).get("models", [])
                    plan = build_accelerator_plan(target, local_models=local_scanned)
                    self._accelerator_plan = plan.to_dict()

                    resolved_draft: Optional[str] = None
                    if draft_path == "auto":
                        if self._accelerator_enabled and plan.selected_kind in ("dflash2", "dflash", "eagle3", "standard") and plan.selected_draft_path:
                            resolved_draft = plan.selected_draft_path
                    elif draft_path and draft_path.lower() not in ("none", "off", "false"):
                        resolved_draft = str(Path(draft_path).expanduser().resolve())

                    if hasattr(backend, "attach_draft_model"):
                        try:
                            if not self._accelerator_enabled or (draft_path and draft_path.lower() in ("none", "off", "false")):
                                self.executor.run_call(
                                    backend.attach_draft_model,
                                    None,
                                    enable_prompt_lookup=False,
                                    auto_stack=False,
                                )
                            elif resolved_draft:
                                self.executor.run_call(backend.attach_draft_model, resolved_draft)
                            elif plan.selected_kind == "prompt_lookup+async_eval":
                                self.executor.run_call(
                                    backend.attach_draft_model,
                                    None,
                                    enable_prompt_lookup=True,
                                    auto_stack=False,
                                )
                        except Exception as exc:
                            logger.warning("Failed to attach draft model %s: %s", resolved_draft, exc)

                self.backend = backend
                self._model_path = str(target)
                self._model_name = display
                self._paused = False
                self.kernel.resume_all()
        finally:
            self._loading_model = ""

        return self.status()

    def scan_models(self) -> dict[str, Any]:
        return scan_registered_models(registry_path=self.registry_path)

    def import_model(self, raw_path: str) -> dict[str, Any]:
        entry = import_model_path(raw_path, registry_path=self.registry_path)
        return {"imported": entry, **self.scan_models()}

    def accelerator_info(self) -> dict[str, Any]:
        base: dict[str, Any]
        if self.backend is not None and hasattr(self.backend, "accelerator_info"):
            base = dict(self.backend.accelerator_info())
        else:
            base = {"mode": "none", "draft_model": None}
        base["enabled"] = self._accelerator_enabled
        plan = getattr(self, "_accelerator_plan", None)
        if plan:
            base["recommendations"] = plan.get("recommendations", [])
            base["available_local"] = plan.get("available_local", [])
        return base

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "paused": self._paused,
            "model_loaded": self.is_model_loaded,
            "model": self.model_name,
            "model_path": self._model_path,
            "backend": self.backend.name if self.backend is not None else "none",
            "accelerator": self.accelerator_info(),
            "engine": self.executor.status(),
            "kernel": self.kernel.snapshot(),
            "timestamp": time.time(),
        }

    def close(self, run_lifecycle_cleanup: bool = True) -> None:
        with self._lock:
            self.abort_active()
            try:
                self.executor.run_call(self.kernel.dispose_all)
                if self.backend is not None and hasattr(self.backend, "close"):
                    self.executor.run_call(
                        self.backend.close,
                        run_lifecycle_cleanup=run_lifecycle_cleanup,
                    )
                else:
                    self.executor.run_call(
                        self.scheduler.close,
                        run_lifecycle_cleanup=run_lifecycle_cleanup,
                    )
            finally:
                self.executor.close()
