"""Configuration management and elastic SSD quota planner for LocalKVFlash."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import tomlkit

from localkvflash.core.hardware import DiskInfo, format_bytes, probe_disk

GIB = 1024**3
MIB = 1024**2

DEFAULT_CONFIG_PATH = Path("~/.localkvflash/config.toml")
DEFAULT_CACHE_DIR = Path("~/.localkvflash/cache")

SYSTEM_RESERVE_BYTES = 20 * GIB
EXTERNAL_RESERVE_BYTES = 4 * GIB
HARD_DISABLE_THRESHOLD_BYTES = 4 * GIB
DEFAULT_MIN_QUOTA_FLOOR_BYTES = 12 * GIB

_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z%]*)\s*$")


def parse_size_spec(spec: str | int | float, reference_bytes: int = 0) -> int:
    """Parse a human size string ('12GB', '200GiB', '512MB', '20%', '0') into bytes."""
    if isinstance(spec, (int, float)):
        return max(0, int(spec))
    raw = str(spec).strip()
    if raw == "0":
        return 0
    m = _SIZE_RE.match(raw)
    if not m:
        raise ValueError(f"Invalid size specification: {spec!r}")
    num = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "%":
        if reference_bytes <= 0:
            raise ValueError(f"Percentage size {spec!r} requires a positive reference size")
        return max(0, int(reference_bytes * (num / 100.0)))
    multipliers = {
        "": 1,
        "b": 1,
        "k": 1024,
        "kb": 1024,
        "kib": 1024,
        "m": 1024**2,
        "mb": 1024**2,
        "mib": 1024**2,
        "g": 1024**3,
        "gb": 1024**3,
        "gib": 1024**3,
        "t": 1024**4,
        "tb": 1024**4,
        "tib": 1024**4,
    }
    if unit not in multipliers:
        raise ValueError(f"Unsupported size unit {unit!r} in {spec!r}")
    return max(0, int(num * multipliers[unit]))


@dataclass
class HardwareConfig:
    backend: str = "auto"  # auto | mlx | llama_cpp
    profile: str = "auto"  # auto | path to YAML profile
    preset: str = "balanced"  # balanced | low-memory | max-fidelity


@dataclass
class MemoryConfig:
    hot_cache_max_ratio: float = 0.15
    prefer_native_kv_quant: bool = True
    keep_indexer_in_ram: bool = True
    evict_on_pressure: bool = True
    offload_cold_tables: bool | str = "auto"  # auto (RAM on 64-128GB+, offload on 16-48GB) | true | false
    cold_table_cache_rows: int = 262144  # ~20 MiB compact hot-row LRU cache in RAM
    idle_ram_reclaim_seconds: int = 600  # Automatically release Hot RAM pool after N idle seconds (0=disable)


@dataclass
class SSDConfig:
    cache_dir: str = "~/.localkvflash/cache"
    require_ssd: bool = True            # Reject mechanical HDDs by default (SSD only)
    quota: str = "auto"  # auto (16/24/32/48GB by free space) | "100GB" | "50%" | "0"
    min_quota_floor: str = "12GB"
    auto_base_ratio: float = 0.10
    auto_max_ratio: float = 0.20
    max_quota_ratio: float = 0.50       # Default safety ceiling: at most 50% of usable free disk space
    reserve_free: str = "auto"  # auto (20GB sys / 4GB external) | explicit e.g. "20GB"
    pin_max_ratio: float = 0.80
    lifecycle: str = "pin_only"         # ephemeral (0-footprint exit) | pin_only | persistent
    kv_quantization: str = "auto"  # auto | native_q8 | int8 | none
    block_tokens: int = 256
    state_checkpoint_policy: str = "semantic"  # semantic | periodic
    state_guard_interval: int = 4096
    slab_size_mb: int = 256
    direct_io: bool = True
    cold_table_direct_io: bool | str = "auto"  # auto (page-cache on 64GB+ ample free RAM, F_NOCACHE on 16-48GB) | true | false
    io_workers: int = 4


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8100
    api_key: str = ""
    cors_origins: list[str] = field(default_factory=list)


@dataclass
class LFConfig:
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    ssd: SSDConfig = field(default_factory=SSDConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    def resolved_cache_dir(self) -> Path:
        return Path(self.ssd.cache_dir).expanduser().resolve()

    def effective_kv_quantization(self) -> str:
        """Resolve effective KV quantization mode from preset and explicit override."""
        if self.ssd.kv_quantization != "auto":
            return self.ssd.kv_quantization
        if self.hardware.preset == "max-fidelity":
            return "none"
        if self.memory.prefer_native_kv_quant:
            return "native_q8"
        return "int8"

    def effective_hot_cache_ratio(self) -> float:
        if self.hardware.preset == "low-memory":
            return min(self.memory.hot_cache_max_ratio, 0.08)
        return self.memory.hot_cache_max_ratio


@dataclass(frozen=True)
class QuotaResolution:
    """Resolved runtime SSD budget taking disk free space and safety floor into account."""

    mode: str  # auto | user | disabled
    disk_free_bytes: int
    reserve_bytes: int
    usable_free_bytes: int
    configured_quota_bytes: Optional[int]  # None when auto
    soft_base_bytes: int  # Auto starting quota (or user quota)
    effective_limit_bytes: int  # Hard runtime ceiling (never breaches reserve)
    pin_limit_bytes: int  # Max bytes pinned sessions may hold
    constrained_by_disk: bool
    warnings: tuple[str, ...] = ()
    max_safe_limit_bytes: int = 0  # Ceiling enforced by max_quota_ratio (default 50% of usable free)

    def summary(self) -> str:
        if self.mode == "blocked_hdd":
            return "BLOCKED: target disk is a mechanical HDD (LocalKVFlash requires an internal or external SSD)"
        if self.mode == "disabled" or self.effective_limit_bytes == 0:
            return "SSD cache disabled (quota=0 or insufficient free disk space)"
        if self.mode == "auto":
            return (
                f"auto (base={format_bytes(self.soft_base_bytes)}, "
                f"elastic_cap={format_bytes(self.effective_limit_bytes)}, "
                f"disk_free={format_bytes(self.disk_free_bytes)}, "
                f"reserve={format_bytes(self.reserve_bytes)})"
            )
        extra = " [constrained by disk reserve]" if self.constrained_by_disk else ""
        return (
            f"user={format_bytes(self.configured_quota_bytes or 0)} -> "
            f"effective={format_bytes(self.effective_limit_bytes)}{extra} "
            f"(disk_free={format_bytes(self.disk_free_bytes)}, "
            f"reserve={format_bytes(self.reserve_bytes)})"
        )


def resolve_ssd_quota(
    cfg: SSDConfig,
    disk: Optional[DiskInfo] = None,
    current_used_bytes: int = 0,
) -> QuotaResolution:
    """Compute effective SSD quota based on free disk space tiers.

    Rules:
    - Reserve safety floor: system volume 20 GiB, external volume 4 GiB (or user override).
    - UsableFree = max(0, DiskFree + current_used_bytes - Reserve) so existing cache
      already on disk isn't double-subtracted against itself when re-evaluating budget.
    - Explicit user quota (e.g. '100GB', '200GB', '35%') is always honored up to UsableFree
      without being capped by auto_max_ratio.
    - Auto mode: floor = min_quota_floor (default 12 GiB), base = max(floor, UsableFree * 10%),
      elastic cap = max(floor, UsableFree * 20%) clamped to UsableFree. If UsableFree < floor,
      gracefully degrades to UsableFree * 50% (and disables below 4 GiB).
    """
    if disk is None:
        disk = probe_disk(Path(cfg.cache_dir))

    warnings: list[str] = []

    # 0. SSD-only hardware media guard: reject mechanical HDDs by default
    if disk.is_hdd:
        msg = (
            f"Target volume '{disk.volume_name or disk.mount_point}' ({disk.bus_protocol or 'HDD'}) "
            "is a mechanical hard drive (HDD). Random/large KV restore throughput on HDD is too slow "
            "for sub-second TTFT. Please select an internal or external SSD via `lkvf disks` and "
            "`lkvf config set ssd.cache_dir <ssd_path>`."
        )
        if cfg.require_ssd:
            return QuotaResolution(
                mode="blocked_hdd",
                disk_free_bytes=disk.free_bytes,
                reserve_bytes=0,
                usable_free_bytes=0,
                configured_quota_bytes=0,
                soft_base_bytes=0,
                effective_limit_bytes=0,
                pin_limit_bytes=0,
                constrained_by_disk=True,
                warnings=(msg,),
            )
        warnings.append(f"[PERFORMANCE WARNING] {msg}")
    elif disk.is_internal is False and disk.bus_protocol.upper() == "USB":
        warnings.append(
            f"External SSD '{disk.volume_name or disk.mount_point}' is connected over USB; "
            "ensure USB 3.2 Gen2 (10Gbps+) or Thunderbolt/NVMe enclosure for <1s TTFT."
        )

    # 1. Safety reserve floor
    if str(cfg.reserve_free).strip().lower() == "auto":
        reserve_bytes = SYSTEM_RESERVE_BYTES if disk.is_system_volume else EXTERNAL_RESERVE_BYTES
    else:
        reserve_bytes = parse_size_spec(cfg.reserve_free, reference_bytes=disk.total_bytes)
        if disk.is_system_volume and reserve_bytes < 10 * GIB:
            warnings.append(
                f"System volume reserve ({format_bytes(reserve_bytes)}) is below recommended 10 GiB."
            )

    # Space available to the cache pool while keeping `reserve_bytes` free on disk
    effective_free_for_pool = disk.free_bytes + max(0, current_used_bytes)
    usable_free = max(0, effective_free_for_pool - reserve_bytes)

    quota_str = str(cfg.quota).strip().lower()
    if quota_str in ("0", "off", "none", "disabled"):
        return QuotaResolution(
            mode="disabled",
            disk_free_bytes=disk.free_bytes,
            reserve_bytes=reserve_bytes,
            usable_free_bytes=usable_free,
            configured_quota_bytes=0,
            soft_base_bytes=0,
            effective_limit_bytes=0,
            pin_limit_bytes=0,
            constrained_by_disk=False,
            warnings=tuple(warnings),
        )

    min_floor = parse_size_spec(cfg.min_quota_floor, reference_bytes=disk.total_bytes)
    pin_ratio = min(max(cfg.pin_max_ratio, 0.0), 0.95)
    max_safe_ratio = min(max(cfg.max_quota_ratio, 0.05), 0.95)
    # 50% of free disk space, never encroaching on OS reserve_bytes
    max_safe_limit = min(usable_free, int(effective_free_for_pool * max_safe_ratio))

    # 2. Smart tiered auto default based on available free SSD space:
    #    > 80 GiB -> 48 GiB | > 60 GiB -> 32 GiB | > 50 GiB -> 24 GiB | otherwise -> 16 GiB
    if quota_str == "auto":
        if usable_free < HARD_DISABLE_THRESHOLD_BYTES:
            warnings.append(
                f"Usable disk space above reserve is only {format_bytes(usable_free)} (< 4 GiB); "
                "pausing new SSD writes."
            )
            return QuotaResolution(
                mode="auto",
                disk_free_bytes=disk.free_bytes,
                reserve_bytes=reserve_bytes,
                usable_free_bytes=usable_free,
                configured_quota_bytes=None,
                soft_base_bytes=0,
                effective_limit_bytes=0,
                pin_limit_bytes=0,
                constrained_by_disk=True,
                warnings=tuple(warnings),
                max_safe_limit_bytes=max_safe_limit,
            )

        if usable_free < min_floor:
            degraded = min(max_safe_limit, int(usable_free * 0.50))
            warnings.append(
                f"Usable disk space ({format_bytes(usable_free)}) is below {format_bytes(min_floor)} "
                f"floor; degrading auto quota to {format_bytes(degraded)}."
            )
            return QuotaResolution(
                mode="auto",
                disk_free_bytes=disk.free_bytes,
                reserve_bytes=reserve_bytes,
                usable_free_bytes=usable_free,
                configured_quota_bytes=None,
                soft_base_bytes=degraded,
                effective_limit_bytes=degraded,
                pin_limit_bytes=int(degraded * pin_ratio),
                constrained_by_disk=True,
                warnings=tuple(warnings),
                max_safe_limit_bytes=max_safe_limit,
            )

        if effective_free_for_pool > 80 * GIB:
            tiered_target = 48 * GIB
        elif effective_free_for_pool > 60 * GIB:
            tiered_target = 32 * GIB
        elif effective_free_for_pool > 50 * GIB:
            tiered_target = 24 * GIB
        else:
            tiered_target = 16 * GIB

        auto_cap = min(tiered_target, usable_free)
        auto_base = min(auto_cap, min_floor)
        return QuotaResolution(
            mode="auto",
            disk_free_bytes=disk.free_bytes,
            reserve_bytes=reserve_bytes,
            usable_free_bytes=usable_free,
            configured_quota_bytes=None,
            soft_base_bytes=auto_base,
            effective_limit_bytes=auto_cap,
            pin_limit_bytes=int(auto_cap * pin_ratio),
            constrained_by_disk=(auto_cap < tiered_target),
            warnings=tuple(warnings),
            max_safe_limit_bytes=max_safe_limit,
        )

    # 3. User-specified quota (explicit size or percentage of free disk space), clamped to max_safe_limit (default 50%)
    user_quota = parse_size_spec(cfg.quota, reference_bytes=effective_free_for_pool)
    if 0 < user_quota < HARD_DISABLE_THRESHOLD_BYTES:
        warnings.append(
            f"Configured SSD quota ({format_bytes(user_quota)}) is very small (< 4 GiB); "
            "long sessions may evict frequently."
        )
    constrained = user_quota > max_safe_limit
    if constrained:
        warnings.append(
            f"Configured SSD quota ({format_bytes(user_quota)}) exceeds the {int(max_safe_ratio * 100)}% "
            f"usable-free safety ceiling ({format_bytes(max_safe_limit)} of {format_bytes(usable_free)}); "
            f"clamping to {format_bytes(max_safe_limit)}. "
            "(Adjust `ssd.max_quota_ratio` to raise this ceiling explicitly.)"
        )
    effective_limit = min(user_quota, max_safe_limit)
    return QuotaResolution(
        mode="user",
        disk_free_bytes=disk.free_bytes,
        reserve_bytes=reserve_bytes,
        usable_free_bytes=usable_free,
        configured_quota_bytes=user_quota,
        soft_base_bytes=effective_limit,
        effective_limit_bytes=effective_limit,
        pin_limit_bytes=int(effective_limit * pin_ratio),
        constrained_by_disk=constrained,
        warnings=tuple(warnings),
        max_safe_limit_bytes=max_safe_limit,
    )


def _apply_section(dc: Any, data: dict[str, Any]) -> None:
    for k, v in data.items():
        if hasattr(dc, k):
            setattr(dc, k, v)


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> LFConfig:
    """Load configuration from TOML file (returning defaults if absent)."""
    cfg = LFConfig()
    resolved = path.expanduser()
    if not resolved.exists():
        return cfg
    doc = tomlkit.parse(resolved.read_text(encoding="utf-8"))
    if isinstance(doc.get("hardware"), dict):
        _apply_section(cfg.hardware, dict(doc["hardware"]))
    if isinstance(doc.get("memory"), dict):
        _apply_section(cfg.memory, dict(doc["memory"]))
    if isinstance(doc.get("ssd"), dict):
        _apply_section(cfg.ssd, dict(doc["ssd"]))
    if isinstance(doc.get("server"), dict):
        _apply_section(cfg.server, dict(doc["server"]))
    return cfg


def save_config(cfg: LFConfig, path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Persist configuration to TOML file."""
    resolved = path.expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    doc = tomlkit.document()

    for section_name, section_obj in (
        ("hardware", cfg.hardware),
        ("memory", cfg.memory),
        ("ssd", cfg.ssd),
        ("server", cfg.server),
    ):
        tbl = tomlkit.table()
        for k, v in section_obj.__dict__.items():
            tbl[k] = v
        doc[section_name] = tbl

    resolved.write_text(tomlkit.dumps(doc), encoding="utf-8")
    return resolved


def set_config_key(cfg: LFConfig, dotted_key: str, raw_value: str) -> Any:
    """Update a dotted config key like 'ssd.quota' or 'server.port' with type coercion."""
    if "." not in dotted_key:
        raise ValueError(f"Config key must be '<section>.<field>', got: {dotted_key!r}")
    section_name, field_name = dotted_key.split(".", 1)
    section = getattr(cfg, section_name, None)
    if section is None or not hasattr(section, field_name):
        raise KeyError(f"Unknown config key: {dotted_key!r}")

    current = getattr(section, field_name)
    if dotted_key in ("memory.offload_cold_tables", "ssd.cold_table_direct_io"):
        low = str(raw_value).strip().lower()
        if low == "auto":
            val: Any = "auto"
        else:
            val = low in ("1", "true", "yes", "on")
    elif isinstance(current, bool):
        val = str(raw_value).strip().lower() in ("1", "true", "yes", "on")
    elif isinstance(current, int):
        val = int(raw_value)
    elif isinstance(current, float):
        val = float(raw_value)
    elif isinstance(current, list):
        val = [item.strip() for item in str(raw_value).split(",") if item.strip()]
    else:
        val = str(raw_value)

    setattr(section, field_name, val)
    return val
