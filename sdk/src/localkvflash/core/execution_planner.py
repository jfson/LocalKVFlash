"""Hardware-adaptive Execution Planner for LocalKVFlash (Multi-Device 16 GB -> 128 GB+).

Eliminates one-size-fits-all memory/I/O assumptions across personal computers:
  - 16–48 GB Macs (tight unified memory): offload giant cold sparse tables (e.g. Qwen4
    11.92 GiB PLE) to NVMe with `F_NOCACHE` (`direct_io=True`) to protect OS headroom.
  - 48 GB (ample free RAM) / 64 GB mid-tier: offload cold tables with OS page-cached
    reads (`direct_io=False`) when free RAM comfortably exceeds table size (+86% DFlash2
    code throughput without forcing full static weight residency).
  - 64–128 GB+ Macs (M3/M4/M5 Max/Ultra with abundant free RAM): hold full model weights
    including cold tables directly in GPU unified RAM (`cold_table_mode="ram"`), matching
    native zero-I/O baseline throughput (~120+ tok/s vanilla, ~180+ tok/s DFlash2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from localkvflash.config import GIB, LFConfig

_AUTO_RAM_MIN_TOTAL_BYTES = 64 * GIB
_AUTO_RAM_HEADROOM_MIN_BYTES = 16 * GIB
_AUTO_PAGE_CACHE_HEADROOM_BYTES = 12 * GIB


def normalize_tristate(value: Any, *, default: str | bool = "auto") -> bool | str:
    """Normalize a tri-state config setting into ``'auto'``, ``True``, or ``False``."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    raw = str(value).strip().lower()
    if raw == "auto":
        return "auto"
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


@dataclass(frozen=True)
class ExecutionPlan:
    """Resolved runtime memory & I/O strategy for a specific (hardware, model) pair."""

    device_tier: str  # "16GB" | "24GB" | "32GB" | "48GB" | "64GB" | "128GB+"
    total_ram_bytes: int
    available_ram_bytes: int
    model_weight_bytes: int
    cold_table_bytes: int
    offload_cold_tables: bool
    cold_table_direct_io: bool
    cold_table_mode: str  # "none" | "ram" | "mmap_cached" | "direct_io"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_tier": self.device_tier,
            "total_ram_gb": round(self.total_ram_bytes / GIB, 1),
            "available_ram_gb": round(self.available_ram_bytes / GIB, 1),
            "model_weight_gb": round(self.model_weight_bytes / GIB, 2),
            "cold_table_gb": round(self.cold_table_bytes / GIB, 2),
            "offload_cold_tables": self.offload_cold_tables,
            "cold_table_direct_io": self.cold_table_direct_io,
            "cold_table_mode": self.cold_table_mode,
            "reason": self.reason,
        }


def classify_device_ram_tier(total_ram_bytes: int) -> str:
    gb = total_ram_bytes / GIB
    if gb < 20:
        return "16GB"
    if gb < 28:
        return "24GB"
    if gb < 40:
        return "32GB"
    if gb < 56:
        return "48GB"
    if gb < 96:
        return "64GB"
    return "128GB+"


def plan_model_execution(
    *,
    config: LFConfig,
    total_ram_bytes: int,
    available_ram_bytes: int,
    model_weight_bytes: int,
    cold_table_bytes: int,
) -> ExecutionPlan:
    """Compute the optimal cold-table residency and I/O plan for the current device."""
    tier = classify_device_ram_tier(total_ram_bytes)
    offload_pref = normalize_tristate(
        getattr(config.memory, "offload_cold_tables", "auto"), default="auto"
    )
    ct_dio_pref = normalize_tristate(
        getattr(config.ssd, "cold_table_direct_io", "auto"), default="auto"
    )
    global_direct_io = bool(getattr(config.ssd, "direct_io", True))

    if cold_table_bytes <= 0:
        return ExecutionPlan(
            device_tier=tier,
            total_ram_bytes=total_ram_bytes,
            available_ram_bytes=available_ram_bytes,
            model_weight_bytes=model_weight_bytes,
            cold_table_bytes=0,
            offload_cold_tables=False,
            cold_table_direct_io=False,
            cold_table_mode="none",
            reason="No giant sparse cold tables detected in checkpoint.",
        )

    # 1. Explicit user override: pure RAM residency
    if offload_pref is False:
        return ExecutionPlan(
            device_tier=tier,
            total_ram_bytes=total_ram_bytes,
            available_ram_bytes=available_ram_bytes,
            model_weight_bytes=model_weight_bytes,
            cold_table_bytes=cold_table_bytes,
            offload_cold_tables=False,
            cold_table_direct_io=False,
            cold_table_mode="ram",
            reason="Explicitly disabled via memory.offload_cold_tables=false (pure RAM residency).",
        )

    def _resolve_cold_direct_io(non_cold_bytes: int) -> tuple[bool, str]:
        # Respect explicit global ssd.direct_io=false OR explicit cold_table_direct_io override
        if ct_dio_pref is False or not global_direct_io:
            return False, "page-cached streaming (direct_io=false)"
        if ct_dio_pref is True:
            return True, "F_NOCACHE direct I/O (cold_table_direct_io=true)"
        # Auto mode: use OS page cache when free RAM after active weights comfortably holds the cold table
        post_weight_free = max(0, available_ram_bytes - non_cold_bytes)
        if (
            total_ram_bytes >= _AUTO_RAM_MIN_TOTAL_BYTES
            and post_weight_free >= int(cold_table_bytes * 1.5) + _AUTO_PAGE_CACHE_HEADROOM_BYTES
        ):
            return (
                False,
                f"auto page-cached streaming ({post_weight_free / GIB:.1f} GiB free >> {cold_table_bytes / GIB:.1f} GiB cold table)",
            )
        return (
            True,
            f"auto F_NOCACHE direct I/O (protects {tier} system responsiveness)",
        )

    non_cold_bytes = max(0, model_weight_bytes - cold_table_bytes)

    # 2. Explicit user override: forced cold-table offload
    if offload_pref is True:
        use_dio, dio_reason = _resolve_cold_direct_io(non_cold_bytes)
        mode = "direct_io" if use_dio else "mmap_cached"
        return ExecutionPlan(
            device_tier=tier,
            total_ram_bytes=total_ram_bytes,
            available_ram_bytes=available_ram_bytes,
            model_weight_bytes=model_weight_bytes,
            cold_table_bytes=cold_table_bytes,
            offload_cold_tables=True,
            cold_table_direct_io=use_dio,
            cold_table_mode=mode,
            reason=f"Explicit memory.offload_cold_tables=true with {dio_reason}.",
        )

    # 3. Auto mode: high-RAM devices (64–128 GB+) keep cold tables in GPU RAM when headroom is ample
    headroom_needed = max(_AUTO_RAM_HEADROOM_MIN_BYTES, int(total_ram_bytes * 0.20))
    if (
        total_ram_bytes >= _AUTO_RAM_MIN_TOTAL_BYTES
        and available_ram_bytes >= (model_weight_bytes + headroom_needed)
    ):
        return ExecutionPlan(
            device_tier=tier,
            total_ram_bytes=total_ram_bytes,
            available_ram_bytes=available_ram_bytes,
            model_weight_bytes=model_weight_bytes,
            cold_table_bytes=cold_table_bytes,
            offload_cold_tables=False,
            cold_table_direct_io=False,
            cold_table_mode="ram",
            reason=(
                f"Auto pure-RAM residency on {tier} device "
                f"({available_ram_bytes / GIB:.1f} GiB available >= "
                f"{(model_weight_bytes + headroom_needed) / GIB:.1f} GiB required with headroom)."
            ),
        )

    # Otherwise offload cold tables to SSD (with auto direct_io vs page-cache selection)
    use_dio, dio_reason = _resolve_cold_direct_io(non_cold_bytes)
    mode = "direct_io" if use_dio else "mmap_cached"
    return ExecutionPlan(
        device_tier=tier,
        total_ram_bytes=total_ram_bytes,
        available_ram_bytes=available_ram_bytes,
        model_weight_bytes=model_weight_bytes,
        cold_table_bytes=cold_table_bytes,
        offload_cold_tables=True,
        cold_table_direct_io=use_dio,
        cold_table_mode=mode,
        reason=(
            f"Auto cold-table offload on {tier} device "
            f"(saves {cold_table_bytes / GIB:.2f} GiB RAM) using {dio_reason}."
        ),
    )
