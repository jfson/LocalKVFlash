"""Zero-intrusion `llama-cpp-python` (GGUF) adapter for LocalKVFlash SDK."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from localkvflash.backends.llama_cpp_backend import LlamaCppBackend
from localkvflash.config import LFConfig


def create_llama_cpp_session(
    gguf_path: str | Path,
    *,
    ssd_quota: str = "auto",
    lifecycle: str = "pin_only",
    n_ctx: int = 8192,
    n_gpu_layers: int = -1,
    cache_dir: Optional[str | Path] = None,
) -> LlamaCppBackend:
    """Load any GGUF model with automatic 4 KiB NVMe SSD KV-State persistence."""
    cfg = LFConfig()
    cfg.ssd.quota = ssd_quota
    cfg.ssd.lifecycle = lifecycle
    if cache_dir is not None:
        cfg.ssd.cache_dir = str(Path(cache_dir).expanduser())
    backend = LlamaCppBackend(config=cfg, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers)
    backend.load(str(Path(gguf_path).expanduser().resolve()))
    return backend
