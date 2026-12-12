"""Cross-platform hardware profiler and macOS memory-pressure monitor."""

from __future__ import annotations

import ctypes
import os
import platform
import plistlib
import shutil
import subprocess
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Optional

import psutil


class MemoryPressureLevel(IntEnum):
    """Normalized system memory pressure levels (aligned with macOS kern.memorystatus_vm_pressure_level)."""

    NORMAL = 1
    WARN = 2
    CRITICAL = 4


@dataclass(frozen=True)
class DiskInfo:
    path: Path
    mount_point: Path
    total_bytes: int
    used_bytes: int
    free_bytes: int
    is_system_volume: bool
    media_type: str = "unknown"  # "ssd" | "hdd" | "unknown"
    is_internal: Optional[bool] = None
    bus_protocol: str = ""
    volume_name: str = ""

    @property
    def is_ssd(self) -> bool:
        return self.media_type == "ssd"

    @property
    def is_hdd(self) -> bool:
        return self.media_type == "hdd"

    @property
    def location_label(self) -> str:
        loc = "Internal" if self.is_internal is True else ("External" if self.is_internal is False else "Unknown")
        media = self.media_type.upper()
        return f"{loc} {media}"


@dataclass(frozen=True)
class HardwareProfile:
    os_name: str
    arch: str
    is_apple_silicon: bool
    cpu_count: int
    total_ram_bytes: int
    available_ram_bytes: int
    recommended_gpu_working_set_bytes: Optional[int]
    disk: DiskInfo
    pressure: MemoryPressureLevel


def find_mount_point(path: Path) -> Path:
    """Resolve the nearest existing parent and walk up to its mount point."""
    cur = path.expanduser().resolve(strict=False)
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    while not os.path.ismount(cur) and cur != cur.parent:
        cur = cur.parent
    return cur


def is_system_volume(mount_point: Path) -> bool:
    """Heuristically detect whether the mount point is the OS system volume."""
    sys_name = platform.system().lower()
    mp_str = str(mount_point)
    if sys_name == "darwin":
        # External/secondary disks on macOS mount under /Volumes/<Name>
        if mp_str == "/" or mp_str.startswith("/System"):
            return True
        if mp_str.startswith("/Volumes/"):
            return False
        return True
    if sys_name == "windows":
        sys_drive = os.environ.get("SystemDrive", "C:").upper()
        return mp_str.upper().startswith(sys_drive)
    # Linux
    return mp_str in ("/", "/home", "/var", "/usr")


def _detect_disk_media(mount_point: Path) -> tuple[str, Optional[bool], str, str]:
    """Detect (media_type ['ssd'|'hdd'|'unknown'], is_internal, bus_protocol, volume_name)."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            raw = subprocess.check_output(
                ["diskutil", "info", "-plist", str(mount_point)],
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            info = plistlib.loads(raw)
            solid_state = info.get("SolidState")
            if solid_state is True:
                media = "ssd"
            elif solid_state is False:
                media = "hdd"
            else:
                # Apple Fabric / NVMe / PCI-Express virtual APFS containers are SSD
                proto = str(info.get("BusProtocol", ""))
                media = "ssd" if proto in ("Apple Fabric", "PCI-Express", "NVMe") else "unknown"
            is_internal = info.get("Internal") if isinstance(info.get("Internal"), bool) else None
            bus = str(info.get("BusProtocol", ""))
            vol_name = str(info.get("VolumeName", mount_point.name or "/"))
            return media, is_internal, bus, vol_name
        except Exception:
            return "unknown", None, "", mount_point.name or "/"

    if sys_name == "Linux":
        try:
            mp_str = str(mount_point)
            dev_name = ""
            for part in psutil.disk_partitions(all=False):
                if part.mountpoint == mp_str:
                    dev_name = Path(part.device).name
                    break
            # Strip partition suffix (e.g. nvme0n1p2 -> nvme0n1, sda1 -> sda)
            base_dev = dev_name
            if "nvme" in dev_name and "p" in dev_name:
                base_dev = dev_name.rsplit("p", 1)[0]
            else:
                base_dev = dev_name.rstrip("0123456789")
            rot_path = Path(f"/sys/block/{base_dev}/queue/rotational")
            if rot_path.exists():
                rot = rot_path.read_text().strip()
                # Cloud / VM virtual SCSI disks (Azure, KVM, VMware, WSL) often report rotational=1
                # even when backed by NVMe/Premium SSDs — detect virtual vendors and avoid false HDD blocks.
                vendor = ""
                model = ""
                for attr_name in ("vendor", "model"):
                    ap = Path(f"/sys/block/{base_dev}/device/{attr_name}")
                    if ap.exists():
                        val = ap.read_text(errors="ignore").strip().lower()
                        if attr_name == "vendor":
                            vendor = val
                        else:
                            model = val
                is_virtual = any(
                    k in f"{vendor} {model} {base_dev}"
                    for k in ("msft", "virtual", "qemu", "vmware", "vbox", "xen", "virtio", "vda", "xvda")
                )
                if rot == "0":
                    media = "ssd"
                elif is_virtual:
                    media = "unknown"
                else:
                    media = "hdd"
                rem_path = Path(f"/sys/block/{base_dev}/removable")
                is_int = (rem_path.read_text().strip() == "0") if rem_path.exists() else None
                bus = "NVMe" if base_dev.startswith("nvme") else "SATA/Block"
                return media, is_int, bus, mount_point.name or "/"
        except Exception:
            pass
        return "unknown", None, "", mount_point.name or "/"

    if sys_name == "Windows":
        try:
            drive_letter = str(mount_point).rstrip("\\/").rstrip(":")
            if len(drive_letter) == 1 and drive_letter.isalpha():
                ps_cmd = (
                    f"$p = Get-Partition -DriveLetter '{drive_letter}' -ErrorAction SilentlyContinue; "
                    "if ($p) { "
                    "$d = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq $p.DiskNumber }; "
                    "$v = Get-Volume -DriveLetter $p.DriveLetter -ErrorAction SilentlyContinue; "
                    "[PSCustomObject]@{ MediaType=$d.MediaType; BusType=$d.BusType; "
                    "Label=$v.FileSystemLabel } | ConvertTo-Json -Compress }"
                )
                raw = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    stderr=subprocess.DEVNULL,
                    timeout=4.0,
                )
                if raw.strip():
                    import json

                    info = json.loads(raw.decode("utf-8", errors="ignore"))
                    mt = str(info.get("MediaType", "")).upper()
                    bus = str(info.get("BusType", ""))
                    label = str(info.get("Label") or f"{drive_letter}:")
                    if "SSD" in mt or "NVME" in bus.upper():
                        media = "ssd"
                    elif "HDD" in mt:
                        media = "hdd"
                    else:
                        media = "unknown"
                    is_int = bus.upper() not in ("USB", "SD", "MMC") if bus else None
                    return media, is_int, bus, label
        except Exception:
            pass
        return "unknown", None, "", str(mount_point)

    return "unknown", None, "", str(mount_point)


def probe_disk(path: Path) -> DiskInfo:
    """Probe disk capacity, free space, and SSD/HDD media type for `path`."""
    resolved = path.expanduser()
    probe_target = resolved
    while not probe_target.exists() and probe_target != probe_target.parent:
        probe_target = probe_target.parent
    usage = shutil.disk_usage(probe_target)
    mp = find_mount_point(probe_target)
    media_type, is_internal, bus_protocol, volume_name = _detect_disk_media(mp)
    return DiskInfo(
        path=resolved,
        mount_point=mp,
        total_bytes=usage.total,
        used_bytes=usage.used,
        free_bytes=usage.free,
        is_system_volume=is_system_volume(mp),
        media_type=media_type,
        is_internal=is_internal,
        bus_protocol=bus_protocol,
        volume_name=volume_name,
    )


def list_candidate_disks() -> list[DiskInfo]:
    """List mounted writable disks (internal & external) suitable for inspection/selection."""
    seen_mounts: set[str] = set()
    candidates: list[DiskInfo] = []
    sys_name = platform.system()

    for part in psutil.disk_partitions(all=False):
        mp = part.mountpoint
        if mp in seen_mounts:
            continue
        if sys_name == "Darwin":
            # On macOS APFS SSV, `/` is sealed read-only while user data is firmlinked via Data volume.
            # Keep `/` and writable `/Volumes/*`, skip internal `/System/Volumes/*` and read-only DMGs.
            if mp.startswith("/System/Volumes"):
                continue
            if mp != "/" and "ro" in part.opts.split(","):
                continue
        seen_mounts.add(mp)
        try:
            info = probe_disk(Path(mp))
        except OSError:
            continue
        # Skip tiny virtual volumes (< 2 GiB) such as installer DMGs
        if info.total_bytes < 2 * 1024**3:
            continue
        candidates.append(info)

    # Sort: Internal SSD first, then External SSD, then unknown, then HDD
    def _sort_key(d: DiskInfo) -> tuple[int, int]:
        media_rank = 0 if d.is_ssd else (1 if d.media_type == "unknown" else 2)
        loc_rank = 0 if d.is_internal is True else 1
        return (media_rank, loc_rank)

    candidates.sort(key=_sort_key)
    return candidates


def get_memory_pressure() -> MemoryPressureLevel:
    """Read system memory pressure with zero subprocess overhead on macOS."""
    if platform.system() == "Darwin":
        try:
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            val = ctypes.c_int(0)
            size = ctypes.c_size_t(ctypes.sizeof(val))
            ret = libc.sysctlbyname(
                b"kern.memorystatus_vm_pressure_level",
                ctypes.byref(val),
                ctypes.byref(size),
                None,
                0,
            )
            if ret == 0:
                if val.value >= 4:
                    return MemoryPressureLevel.CRITICAL
                if val.value >= 2:
                    return MemoryPressureLevel.WARN
                return MemoryPressureLevel.NORMAL
        except Exception:
            pass

    # Cross-platform fallback via psutil available memory percentage
    vm = psutil.virtual_memory()
    if vm.percent >= 92.0:
        return MemoryPressureLevel.CRITICAL
    if vm.percent >= 82.0:
        return MemoryPressureLevel.WARN
    return MemoryPressureLevel.NORMAL


def get_macos_file_cache_bytes() -> Optional[int]:
    """Read macOS 'File-backed pages' from vm_stat for F_NOCACHE leakage verification."""
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=2.0)
        page_size = 16384
        file_pages = None
        for line in out.splitlines():
            if "page size of" in line:
                parts = line.split("page size of", 1)[1].strip().split()
                page_size = int(parts[0])
            elif line.startswith("File-backed pages:"):
                raw = line.split(":", 1)[1].strip().rstrip(".")
                file_pages = int(raw)
        if file_pages is not None:
            return file_pages * page_size
    except Exception:
        return None
    return None


def get_swap_used_bytes() -> int:
    try:
        return int(psutil.swap_memory().used)
    except Exception:
        return 0


def _probe_mlx_working_set() -> Optional[int]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    try:
        import mlx.core as mx

        info = mx.device_info()
        val = info.get("max_recommended_working_set_size")
        return int(val) if val else None
    except Exception:
        return None


def probe_hardware(cache_dir: Path) -> HardwareProfile:
    """Collect a unified hardware profile for the current host and cache directory."""
    sys_name = platform.system()
    arch = platform.machine()
    vm = psutil.virtual_memory()
    return HardwareProfile(
        os_name=sys_name,
        arch=arch,
        is_apple_silicon=(sys_name == "Darwin" and arch == "arm64"),
        cpu_count=os.cpu_count() or 4,
        total_ram_bytes=int(vm.total),
        available_ram_bytes=int(vm.available),
        recommended_gpu_working_set_bytes=_probe_mlx_working_set(),
        disk=probe_disk(cache_dir),
        pressure=get_memory_pressure(),
    )


def format_bytes(num_bytes: int | float) -> str:
    """Format bytes in human-readable binary units (KiB/MiB/GiB/TiB)."""
    val = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            return f"{int(val)} B" if unit == "B" else f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TiB"
