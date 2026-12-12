"""LocalKVFlash: Break your personal computer's RAM ceiling for local open-source LLMs.

Layer 1 (SDK) exports: ``FlashKVPool``, ``FlashKernel``, ``offload_cold_tables``,
``probe_hardware``, ``resolve_ssd_quota``.
"""

from __future__ import annotations

from typing import Any

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "FlashKVPool",
    "FlashKernel",
    "offload_cold_tables",
    "probe_hardware",
    "resolve_ssd_quota",
]


def __getattr__(name: str) -> Any:
    if name in ("FlashKVPool", "FlashKernel", "offload_cold_tables", "probe_hardware", "resolve_ssd_quota"):
        from localkvflash import sdk

        return getattr(sdk, name)
    raise AttributeError(f"module 'localkvflash' has no attribute {name!r}")
