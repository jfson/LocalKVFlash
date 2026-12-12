"""FlashKernel: DeepSeek Harness / Cordis-inspired plugin microkernel.

Provides a lightweight composable plugin registry with a unified lifecycle
(start / pause / resume / dispose) so storage, index, codecs, cold-table
offloaders, backends, and open-source accelerators can be swapped cleanly
without coupling.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class KernelPlugin(Protocol):
    name: str
    kind: str  # storage | index | codec | cold_table | eviction | backend | accelerator | gateway

    def start(self, kernel: "FlashKernel") -> None: ...

    def pause(self) -> None: ...

    def resume(self) -> None: ...

    def dispose(self) -> None: ...

    def status(self) -> dict[str, Any]: ...


@dataclass
class BasePlugin:
    """Convenience base class for LocalKVFlash plugins."""

    name: str
    kind: str
    _state: str = field(default="registered", init=False)

    def start(self, kernel: "FlashKernel") -> None:
        self._state = "running"

    def pause(self) -> None:
        if self._state == "running":
            self._state = "paused"

    def resume(self) -> None:
        if self._state == "paused":
            self._state = "running"

    def dispose(self) -> None:
        self._state = "disposed"

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "state": self._state}


class FlashKernel:
    """Composable microkernel coordinating all LocalKVFlash SDK & App plugins."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: dict[str, Any] = {}
        self._order: list[str] = []
        self._state: str = "init"

    @property
    def state(self) -> str:
        return self._state

    def register(self, plugin: Any, *, auto_start: bool = False) -> Any:
        key = f"{plugin.kind}:{plugin.name}"
        with self._lock:
            if key in self._plugins:
                old = self._plugins[key]
                try:
                    old.dispose()
                except Exception:
                    logger.debug("Error disposing replaced plugin %s", key, exc_info=True)
            else:
                self._order.append(key)
            self._plugins[key] = plugin
            if auto_start or self._state == "running":
                plugin.start(self)
            return plugin

    def unregister(self, kind: str, name: str) -> bool:
        key = f"{kind}:{name}"
        with self._lock:
            plugin = self._plugins.pop(key, None)
            if plugin is None:
                return False
            if key in self._order:
                self._order.remove(key)
            try:
                plugin.dispose()
            except Exception:
                logger.debug("Error disposing plugin %s", key, exc_info=True)
            return True

    def get(self, kind: str, name: str | None = None) -> Any | None:
        with self._lock:
            if name is not None:
                return self._plugins.get(f"{kind}:{name}")
            prefix = f"{kind}:"
            for key in self._order:
                if key.startswith(prefix):
                    return self._plugins[key]
            return None

    def list_plugins(self, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for key in self._order:
                p = self._plugins[key]
                if kind is not None and p.kind != kind:
                    continue
                try:
                    out.append(p.status())
                except Exception:
                    out.append({"name": p.name, "kind": p.kind, "state": "unknown"})
            return out

    def start_all(self) -> None:
        with self._lock:
            for key in list(self._order):
                p = self._plugins[key]
                p.start(self)
            self._state = "running"

    def pause_all(self) -> None:
        with self._lock:
            for key in reversed(list(self._order)):
                p = self._plugins[key]
                try:
                    p.pause()
                except Exception:
                    logger.debug("Error pausing plugin %s", key, exc_info=True)
            self._state = "paused"

    def resume_all(self) -> None:
        with self._lock:
            for key in list(self._order):
                p = self._plugins[key]
                try:
                    p.resume()
                except Exception:
                    logger.debug("Error resuming plugin %s", key, exc_info=True)
            self._state = "running"

    def dispose_all(self) -> None:
        with self._lock:
            for key in reversed(list(self._order)):
                p = self._plugins[key]
                try:
                    p.dispose()
                except Exception:
                    logger.debug("Error disposing plugin %s", key, exc_info=True)
            self._state = "disposed"

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "plugins": self.list_plugins(),
        }
