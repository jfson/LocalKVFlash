"""Public Layer-1 SDK Facade for LocalKVFlash (`localkvflash-sdk`).

3-line drop-in memory extension for any open-source inference engine
(`mlx-lm`, `llama.cpp`, vLLM-MLX, AI Agents, or custom runtimes) without
interfering with host speculative decoding, batching, or attention kernels.

Example
-------
>>> from localkvflash import FlashKVPool, offload_cold_tables
>>> pool = FlashKVPool(ssd_quota="50%", lifecycle="ephemeral")
>>> handle = pool.restore(session_id="chat-1", model_fp=fp, token_ids=tokens, make_cache=model.make_cache)
>>> pool.persist(session_id="chat-1", model_fp=fp, token_ids=full_tokens, prompt_cache=handle.prompt_cache)
>>> pool.close()  # 0 B SSD left in ephemeral mode
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from localkvflash.config import LFConfig, load_config, resolve_ssd_quota
from localkvflash.core.cold_table_store import (
    ColdTableHandle,
    detect_offloadable_cold_tables,
    install_cold_table_offloading,
)
from localkvflash.core.fingerprint import compute_model_fingerprint
from localkvflash.core.hardware import probe_hardware
from localkvflash.core.kernel import FlashKernel
from localkvflash.core.scheduler import RestoreResult, TieredCacheScheduler


class FlashKVPool:
    """High-level public SDK interface for tiered RAM + 4 KiB NVMe SSD KV/State caching."""

    def __init__(
        self,
        *,
        cache_dir: str | Path | None = None,
        ssd_quota: str = "auto",
        max_quota_ratio: float = 0.50,
        lifecycle: str = "pin_only",
        kv_quantization: str = "auto",
        as_mlx: bool = True,
        on_ram_evict: Optional[Callable[[], None]] = None,
        config: Optional[LFConfig] = None,
    ) -> None:
        self.config = config or load_config()
        if cache_dir is not None:
            self.config.ssd.cache_dir = str(Path(cache_dir).expanduser())
        if ssd_quota != "auto":
            self.config.ssd.quota = ssd_quota
        self.config.ssd.max_quota_ratio = float(max_quota_ratio)
        self.config.ssd.lifecycle = lifecycle
        self.config.ssd.kv_quantization = kv_quantization

        self.kernel = FlashKernel()
        self.scheduler = TieredCacheScheduler(
            config=self.config,
            on_ram_evict=on_ram_evict,
            as_mlx=as_mlx,
        )

    def restore(
        self,
        *,
        session_id: str,
        model_fp: str,
        token_ids: Sequence[int],
        make_cache: Callable[[], list[Any]],
    ) -> RestoreResult:
        """Restore the longest matching prefix KV/State from hot RAM or NVMe SSD."""
        return self.scheduler.restore_prefix(
            session_id=session_id,
            model_fp=model_fp,
            token_ids=list(token_ids),
            make_empty_cache_fn=make_cache,
        )

    def persist(
        self,
        *,
        session_id: str,
        model_fp: str,
        token_ids: Sequence[int],
        prompt_cache: list[Any],
        pinned: bool = False,
        title: str = "",
        async_write: bool = False,
    ) -> int:
        """Register in hot RAM and persist KV/State blocks to 4 KiB page-aligned SSD slabs."""
        self.scheduler.register_hot_session(
            session_id=session_id,
            model_fp=model_fp,
            token_ids=list(token_ids),
            prompt_cache=prompt_cache,
            pinned=pinned,
            title=title,
        )
        if async_write:
            self.scheduler.persist_session_async(session_id)
            return 0
        return self.scheduler.persist_session(session_id)

    def pin(self, session_id: str, pinned: bool = True) -> bool:
        return self.scheduler.index.set_session_pinned(session_id, pinned)

    def evict(self, session_id: str, persist: bool = True) -> None:
        self.scheduler.evict_hot_session(session_id, persist=persist)

    def flush_ram(self) -> None:
        """Flush all hot RAM sessions to SSD and free host/GPU RAM immediately."""
        self.scheduler.evict_all_hot(persist=True)

    def compact(self, dead_ratio_threshold: float = 0.25) -> tuple[int, int]:
        return self.scheduler.compact_slabs(dead_ratio_threshold=dead_ratio_threshold)

    def status(self) -> dict[str, Any]:
        return self.scheduler.status_snapshot()

    def close(self, *, run_lifecycle_cleanup: bool = True) -> None:
        self.scheduler.close(run_lifecycle_cleanup=run_lifecycle_cleanup)

    def __enter__(self) -> "FlashKVPool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(run_lifecycle_cleanup=True)


def offload_cold_tables(
    model: Any,
    model_path: str | Path,
    *,
    cache_rows: int = 8192,
) -> list[ColdTableHandle]:
    """Detect and offload giant cold sparse lookup tables (e.g. N-gram / PLE) directly to SSD."""
    p = Path(model_path).expanduser().resolve()
    specs = detect_offloadable_cold_tables(p)
    if not specs:
        return []
    return install_cold_table_offloading(model, specs, cache_rows=cache_rows)


__all__ = [
    "ColdTableHandle",
    "FlashKVPool",
    "FlashKernel",
    "LFConfig",
    "RestoreResult",
    "compute_model_fingerprint",
    "offload_cold_tables",
    "probe_hardware",
    "resolve_ssd_quota",
]
