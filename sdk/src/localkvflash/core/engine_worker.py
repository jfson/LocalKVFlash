"""Dedicated single-thread GPU/inference engine worker for LocalKVFlash (P0).

Why this exists
---------------
Apple MLX Metal streams (e.g. ``Stream(gpu, 2)``) are bound to the OS thread that
creates and schedules ``mx.async_eval`` / ``mx.eval`` graphs. FastAPI / Starlette
executes synchronous routes and ``StreamingResponse`` synchronous generators inside
AnyIO's shared worker threadpool, which can dispatch successive ``next(gen)`` calls
to DIFFERENT OS threads whenever other endpoints (such as WebUI ``/lkvf/status``
polling or concurrent Agent requests) touch the pool. When that happens mid-stream,
MLX raises ``RuntimeError: There is no Stream(gpu, N) in current thread.``.

``EngineExecutor`` eliminates this entire class of crashes by pinning **every**
backend GPU operation (model load/unload, draft attach, prefill, speculative
decode, KV persist, Metal cache clear) onto ONE dedicated OS thread
(``lkvf-gpu-engine``) and bridging tokens back to ASGI coroutines via thread-safe
queues with immediate cancellation on client disconnect.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Iterator, Optional, TypeVar

T = TypeVar("T")

_STOP_SENTINEL = object()
_ITEM = "item"
_DONE = "done"
_ERROR = "error"


@dataclass
class _CallJob:
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    future: Future[Any]
    cancel_event: Optional[threading.Event] = None


@dataclass
class _StreamJob:
    gen_fn: Callable[..., Iterator[Any]]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    cancel_event: threading.Event
    emit_fn: Callable[[str, Any], None]


class EngineExecutor:
    """Single-thread FIFO executor pinning all MLX/GPU inference to one OS thread."""

    def __init__(self, thread_name: str = "lkvf-gpu-engine") -> None:
        self._thread_name = thread_name
        self._jobs: queue.Queue[Any] = queue.Queue()
        self._closed = False
        self._busy = False
        self._started_ts = time.time()
        self._total_jobs = 0
        self._cancelled_queued = 0
        self._lock = threading.Lock()
        self._worker_ident: Optional[int] = None
        self._ready_evt = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=thread_name,
            daemon=True,
        )
        self._thread.start()
        self._ready_evt.wait(timeout=5.0)

    @property
    def worker_thread_id(self) -> Optional[int]:
        return self._worker_ident

    @property
    def is_on_worker_thread(self) -> bool:
        return self._worker_ident is not None and threading.get_ident() == self._worker_ident

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def queue_depth(self) -> int:
        return self._jobs.qsize()

    def status(self) -> dict[str, Any]:
        return {
            "thread_name": self._thread_name,
            "thread_id": self._worker_ident,
            "alive": self.is_alive,
            "busy": self._busy,
            "queue_depth": self.queue_depth,
            "total_jobs": self._total_jobs,
            "cancelled_queued": self._cancelled_queued,
        }

    def _run_loop(self) -> None:
        self._worker_ident = threading.get_ident()
        self._ready_evt.set()
        while True:
            job = self._jobs.get()
            if job is _STOP_SENTINEL:
                self._jobs.task_done()
                return
            self._busy = True
            self._total_jobs += 1
            try:
                if isinstance(job, _CallJob):
                    self._execute_call(job)
                elif isinstance(job, _StreamJob):
                    self._execute_stream(job)
            finally:
                self._busy = False
                self._jobs.task_done()

    def _execute_call(self, job: _CallJob) -> None:
        if job.cancel_event is not None and job.cancel_event.is_set():
            self._cancelled_queued += 1
            if not job.future.done():
                job.future.set_exception(asyncio.CancelledError("Request cancelled before execution"))
            return
        try:
            res = job.fn(*job.args, **job.kwargs)
        except BaseException as exc:
            if not job.future.done():
                job.future.set_exception(exc)
        else:
            if not job.future.done():
                job.future.set_result(res)

    def _execute_stream(self, job: _StreamJob) -> None:
        if job.cancel_event.is_set():
            self._cancelled_queued += 1
            job.emit_fn(_DONE, None)
            return
        gen: Optional[Iterator[Any]] = None
        try:
            gen = job.gen_fn(*job.args, **job.kwargs)
            for item in gen:
                job.emit_fn(_ITEM, item)
                if job.cancel_event.is_set():
                    break
        except BaseException as exc:
            job.emit_fn(_ERROR, exc)
        else:
            job.emit_fn(_DONE, None)
        finally:
            if gen is not None and hasattr(gen, "close"):
                try:
                    gen.close()
                except BaseException:
                    pass

    def run_call(
        self,
        fn: Callable[..., T],
        *args: Any,
        cancel_event: Optional[threading.Event] = None,
        **kwargs: Any,
    ) -> T:
        """Execute ``fn`` synchronously on the pinned GPU thread (re-entrant safe)."""
        if self._closed or not self._thread.is_alive() or self.is_on_worker_thread:
            return fn(*args, **kwargs)
        fut: Future[T] = Future()
        self._jobs.put(_CallJob(fn=fn, args=args, kwargs=kwargs, future=fut, cancel_event=cancel_event))
        return fut.result()

    async def run_call_async(
        self,
        fn: Callable[..., T],
        *args: Any,
        cancel_event: Optional[threading.Event] = None,
        **kwargs: Any,
    ) -> T:
        """Execute ``fn`` on the pinned GPU thread without blocking the asyncio event loop."""
        if self._closed or not self._thread.is_alive():
            return fn(*args, **kwargs)
        loop = asyncio.get_running_loop()
        cfut: Future[T] = Future()
        afut = asyncio.wrap_future(cfut, loop=loop)
        self._jobs.put(_CallJob(fn=fn, args=args, kwargs=kwargs, future=cfut, cancel_event=cancel_event))
        try:
            return await afut
        except asyncio.CancelledError:
            if cancel_event is not None:
                cancel_event.set()
            raise

    def stream_sync(
        self,
        gen_fn: Callable[..., Iterator[T]],
        *args: Any,
        cancel_event: Optional[threading.Event] = None,
        **kwargs: Any,
    ) -> Iterator[T]:
        """Iterate a generator pinned to the GPU thread from synchronous caller code."""
        ev = cancel_event or threading.Event()
        if self._closed or not self._thread.is_alive() or self.is_on_worker_thread:
            yield from gen_fn(*args, **kwargs)
            return

        out_q: queue.Queue[tuple[str, Any]] = queue.Queue()

        def _emit(kind: str, payload: Any) -> None:
            out_q.put((kind, payload))

        self._jobs.put(_StreamJob(gen_fn=gen_fn, args=args, kwargs=kwargs, cancel_event=ev, emit_fn=_emit))
        try:
            while True:
                kind, payload = out_q.get()
                if kind == _ITEM:
                    yield payload
                elif kind == _DONE:
                    return
                elif kind == _ERROR:
                    raise payload
        except BaseException:
            ev.set()
            raise
        finally:
            ev.set()

    async def stream_async(
        self,
        gen_fn: Callable[..., Iterator[T]],
        *args: Any,
        cancel_event: Optional[threading.Event] = None,
        disconnect_check: Optional[Callable[[], Any]] = None,
        keepalive_interval: Optional[float] = None,
        keepalive_sentinel: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Async generator streaming items produced on the pinned GPU thread.

        - If ``disconnect_check`` (e.g. ``request.is_disconnected``) returns True while
          waiting for the next chunk/prefill, ``cancel_event`` is set immediately so
          long prefills abort cleanly instead of wedging the GPU.
        - If ``keepalive_interval`` (seconds) is set, yields ``keepalive_sentinel``
          periodically while waiting for prefill or queued GPU work so SSE clients
          (WorkBuddy / Cursor / Codex / Claude Code / Gemini CLI) never hit idle read
          timeouts during long 32K–64K prefills.
        """
        ev = cancel_event or threading.Event()
        if self._closed or not self._thread.is_alive():
            for item in gen_fn(*args, **kwargs):
                yield item
            return

        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _emit(kind: str, payload: Any) -> None:
            try:
                loop.call_soon_threadsafe(out_q.put_nowait, (kind, payload))
            except RuntimeError:
                # Event loop already closed
                ev.set()

        self._jobs.put(_StreamJob(gen_fn=gen_fn, args=args, kwargs=kwargs, cancel_event=ev, emit_fn=_emit))
        use_keepalive = (
            keepalive_interval is not None
            and keepalive_interval > 0
            and keepalive_sentinel is not None
        )
        poll_timeout = (
            min(0.5, float(keepalive_interval))
            if use_keepalive
            else 0.5
        )
        last_activity = time.monotonic()
        try:
            while True:
                if disconnect_check is not None or use_keepalive:
                    try:
                        kind, payload = await asyncio.wait_for(out_q.get(), timeout=poll_timeout)
                    except asyncio.TimeoutError:
                        if disconnect_check is not None:
                            try:
                                if await disconnect_check():
                                    ev.set()
                                    return
                            except Exception:
                                pass
                        if use_keepalive and (time.monotonic() - last_activity) >= float(keepalive_interval):
                            last_activity = time.monotonic()
                            yield keepalive_sentinel
                        continue
                else:
                    kind, payload = await out_q.get()

                last_activity = time.monotonic()
                if kind == _ITEM:
                    yield payload
                elif kind == _DONE:
                    return
                elif kind == _ERROR:
                    raise payload
        except BaseException:
            ev.set()
            raise
        finally:
            ev.set()

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._jobs.put(_STOP_SENTINEL)
        if self._thread.is_alive() and not self.is_on_worker_thread:
            self._thread.join(timeout=timeout)
