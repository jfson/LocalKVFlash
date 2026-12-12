"""Tests for elastic SSD quota planner and TOML configuration management."""

from pathlib import Path

from localkvflash.config import (
    GIB,
    LFConfig,
    SSDConfig,
    load_config,
    parse_size_spec,
    resolve_ssd_quota,
    save_config,
    set_config_key,
)
from localkvflash.core.hardware import DiskInfo


def _fake_disk(
    total_gb: int,
    free_gb: int,
    is_system: bool = True,
    media_type: str = "ssd",
    bus_protocol: str = "Apple Fabric",
) -> DiskInfo:
    return DiskInfo(
        path=Path("/tmp/lkvf-test"),
        mount_point=Path("/" if is_system else "/Volumes/ExtNVMe"),
        total_bytes=total_gb * GIB,
        used_bytes=(total_gb - free_gb) * GIB,
        free_bytes=free_gb * GIB,
        is_system_volume=is_system,
        media_type=media_type,
        is_internal=is_system,
        bus_protocol=bus_protocol,
        volume_name="Macintosh HD" if is_system else "ExtNVMe",
    )


def test_default_tiered_auto_quota_policy():
    cfg = LFConfig()
    assert cfg.ssd.quota == "auto"
    # <= 50 GiB free -> 16 GiB
    assert resolve_ssd_quota(cfg.ssd, disk=_fake_disk(256, 45, is_system=True)).effective_limit_bytes == 16 * GIB
    # > 50 GiB free -> 24 GiB
    assert resolve_ssd_quota(cfg.ssd, disk=_fake_disk(256, 55, is_system=True)).effective_limit_bytes == 24 * GIB
    # > 60 GiB free -> 32 GiB
    assert resolve_ssd_quota(cfg.ssd, disk=_fake_disk(512, 70, is_system=True)).effective_limit_bytes == 32 * GIB
    # > 80 GiB free -> 48 GiB
    assert resolve_ssd_quota(cfg.ssd, disk=_fake_disk(512, 104, is_system=True)).effective_limit_bytes == 48 * GIB


def test_parse_size_spec():
    assert parse_size_spec("12GB") == 12 * GIB
    assert parse_size_spec("200GiB") == 200 * GIB
    assert parse_size_spec("0") == 0
    assert parse_size_spec("20%", reference_bytes=100 * GIB) == 20 * GIB


def test_auto_quota_12gb_floor_and_reserve_on_system_disk():
    # System disk: 120 GiB free (> 80 GiB) -> 20 GiB reserve -> 100 GiB usable -> tiered auto = 48 GiB
    cfg = SSDConfig(quota="auto", min_quota_floor="12GB")
    res = resolve_ssd_quota(cfg, disk=_fake_disk(512, 120, is_system=True))
    assert res.mode == "auto"
    assert res.reserve_bytes == 20 * GIB
    assert res.usable_free_bytes == 100 * GIB
    assert res.effective_limit_bytes == 48 * GIB


def test_auto_quota_tiers_on_large_disk():
    # System disk: 520 GiB free (> 80 GiB) -> default tiered auto = 48 GiB (clean default; user can drag up to 50% = 260 GiB)
    cfg = SSDConfig(quota="auto")
    res = resolve_ssd_quota(cfg, disk=_fake_disk(1024, 520, is_system=True))
    assert res.effective_limit_bytes == 48 * GIB
    assert res.max_safe_limit_bytes == 260 * GIB


def test_user_quota_overrides_default_up_to_50pct():
    # User explicitly asks for 200 GiB on a disk with 520 GiB free (50% cap = 260 GiB) -> gets full 200 GiB!
    cfg = SSDConfig(quota="200GB")
    res = resolve_ssd_quota(cfg, disk=_fake_disk(1024, 520, is_system=True))
    assert res.mode == "user"
    assert res.effective_limit_bytes == 200 * GIB
    assert not res.constrained_by_disk


def test_user_quota_dynamically_converges_to_disk_safety_floor():
    # User configured 200 GiB, disk has 120 GiB free -> 50% of 120 GiB = 60 GiB (<= 100 GiB usable)
    cfg = SSDConfig(quota="200GB")
    res = resolve_ssd_quota(cfg, disk=_fake_disk(512, 120, is_system=True))
    assert res.effective_limit_bytes == 60 * GIB
    assert res.max_safe_limit_bytes == 60 * GIB
    assert res.constrained_by_disk
    assert len(res.warnings) >= 1


def test_external_drive_uses_4gb_reserve():
    # External SSD with 504 GiB free -> 500 GiB usable -> 50% ceiling = 250 GiB >= 200 GiB requested
    cfg = SSDConfig(quota="200GB")
    res = resolve_ssd_quota(cfg, disk=_fake_disk(2048, 504, is_system=False))
    assert res.reserve_bytes == 4 * GIB
    assert res.usable_free_bytes == 500 * GIB
    assert res.effective_limit_bytes == 200 * GIB
    assert not res.constrained_by_disk


def test_tight_disk_degrades_and_disables_safely():
    cfg = SSDConfig(quota="auto")
    # 28 GiB free -> 8 GiB usable (< 12 GiB floor, >= 4 GiB) -> degrades to 4 GiB (50%)
    res_tight = resolve_ssd_quota(cfg, disk=_fake_disk(512, 28, is_system=True))
    assert res_tight.effective_limit_bytes == 4 * GIB

    # 22 GiB free -> 2 GiB usable (< 4 GiB threshold) -> pauses writes (0)
    res_full = resolve_ssd_quota(cfg, disk=_fake_disk(512, 22, is_system=True))
    assert res_full.effective_limit_bytes == 0


def test_mechanical_hdd_blocked_by_default():
    cfg = SSDConfig(quota="200GB", require_ssd=True)
    hdd = _fake_disk(4000, 2000, is_system=False, media_type="hdd", bus_protocol="SATA")
    res = resolve_ssd_quota(cfg, disk=hdd)
    assert res.mode == "blocked_hdd"
    assert res.effective_limit_bytes == 0
    assert any("mechanical hard drive" in w for w in res.warnings)


def test_config_roundtrip_and_dotted_set(tmp_path: Path):
    cfg_path = tmp_path / "config.toml"
    cfg = LFConfig()
    set_config_key(cfg, "ssd.quota", "200GB")
    set_config_key(cfg, "ssd.auto_max_ratio", "0.30")
    set_config_key(cfg, "server.port", "8123")
    save_config(cfg, cfg_path)

    loaded = load_config(cfg_path)
    assert loaded.ssd.quota == "200GB"
    assert loaded.ssd.auto_max_ratio == 0.30
    assert loaded.server.port == 8123
    assert loaded.server.host == "127.0.0.1"
