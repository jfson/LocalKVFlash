"""Declarative YAML Model Profile loader (built-in + external ~/.localkvflash/profiles/).

Allows users and the open-source community to tune or add support for newly released models
with a small YAML file — without modifying Python code or waiting for a new release.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

USER_PROFILES_DIR = Path("~/.localkvflash/profiles")
_PKG_PROFILES_DIR = Path(__file__).resolve().parents[1] / "profiles"
_REPO_PROFILES_DIR = Path(__file__).resolve().parents[3] / "profiles"
BUILTIN_PROFILES_DIR = _REPO_PROFILES_DIR if _REPO_PROFILES_DIR.exists() else _PKG_PROFILES_DIR


@dataclass(frozen=True)
class ModelProfile:
    name: str
    description: str = ""
    model_types: tuple[str, ...] = ()
    mlx_remapping: dict[str, str] = field(default_factory=dict)
    block_tokens: Optional[int] = None
    state_checkpoint_policy: Optional[str] = None
    state_guard_interval: Optional[int] = None
    quantize_kv: Optional[bool] = None
    quantize_cache_list_sub_indices: tuple[int, ...] = (0,)
    keep_indexer_in_ram: bool = True
    offload_cold_tables: Optional[bool] = None
    source_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "model_types": list(self.model_types),
            "mlx_remapping": dict(self.mlx_remapping),
            "block_tokens": self.block_tokens,
            "state_checkpoint_policy": self.state_checkpoint_policy,
            "state_guard_interval": self.state_guard_interval,
            "quantize_kv": self.quantize_kv,
            "quantize_cache_list_sub_indices": list(self.quantize_cache_list_sub_indices),
            "keep_indexer_in_ram": self.keep_indexer_in_ram,
            "offload_cold_tables": self.offload_cold_tables,
            "source_path": self.source_path,
        }


def parse_profile_file(path: Path) -> ModelProfile:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    match_blk = raw.get("match") or {}
    policy = raw.get("cache_policy") or {}

    mtypes = match_blk.get("model_types") or raw.get("model_types") or []
    sub_indices = policy.get("quantize_cache_list_sub_indices", [0])
    return ModelProfile(
        name=str(raw.get("name") or path.stem),
        description=str(raw.get("description") or ""),
        model_types=tuple(str(x).lower().strip() for x in mtypes),
        mlx_remapping={
            str(k): str(v) for k, v in (raw.get("mlx_remapping") or {}).items()
        },
        block_tokens=int(policy["block_tokens"]) if "block_tokens" in policy else None,
        state_checkpoint_policy=(
            str(policy["state_checkpoint_policy"]) if "state_checkpoint_policy" in policy else None
        ),
        state_guard_interval=(
            int(policy["state_guard_interval"]) if "state_guard_interval" in policy else None
        ),
        quantize_kv=bool(policy["quantize_kv"]) if "quantize_kv" in policy else None,
        quantize_cache_list_sub_indices=tuple(int(i) for i in sub_indices),
        keep_indexer_in_ram=bool(policy.get("keep_indexer_in_ram", True)),
        offload_cold_tables=(
            bool(policy["offload_cold_tables"]) if "offload_cold_tables" in policy else None
        ),
        source_path=str(path),
    )


def load_all_profiles(
    extra_dirs: Sequence[Path] = (),
    user_dir: Optional[Path] = None,
) -> list[ModelProfile]:
    """Load built-in profiles first, then external user profiles (user profiles take precedence)."""
    dirs: list[Path] = []
    if BUILTIN_PROFILES_DIR.exists():
        dirs.append(BUILTIN_PROFILES_DIR)
    for d in extra_dirs:
        p = Path(d).expanduser()
        if p.exists():
            dirs.append(p)
    u_dir = (user_dir or USER_PROFILES_DIR).expanduser()
    if u_dir.exists():
        dirs.append(u_dir)

    by_name: dict[str, ModelProfile] = {}
    for d in dirs:
        for fp in sorted(list(d.glob("*.yaml")) + list(d.glob("*.yml"))):
            try:
                prof = parse_profile_file(fp)
                by_name[prof.name] = prof
            except Exception:
                continue
    return list(by_name.values())


def collect_mlx_remappings(
    extra_dirs: Sequence[Path] = (),
    user_dir: Optional[Path] = None,
) -> dict[str, str]:
    """Gather all `mlx_remapping` entries declared across built-in and external profiles."""
    merged: dict[str, str] = {}
    for prof in load_all_profiles(extra_dirs=extra_dirs, user_dir=user_dir):
        merged.update(prof.mlx_remapping)
    return merged


def match_profile(
    model_type: str,
    explicit_profile: str = "auto",
    extra_dirs: Sequence[Path] = (),
    user_dir: Optional[Path] = None,
) -> Optional[ModelProfile]:
    """Resolve an explicit YAML profile path/name or auto-match by `model_type`."""
    exp = (explicit_profile or "auto").strip()
    if exp and exp.lower() != "auto":
        p = Path(exp).expanduser()
        if p.exists() and p.is_file():
            return parse_profile_file(p)
        for prof in load_all_profiles(extra_dirs=extra_dirs, user_dir=user_dir):
            if prof.name.lower() == exp.lower():
                return prof
        return None

    mt = (model_type or "").lower().strip()
    if not mt:
        return None
    # User profiles appear later in load_all_profiles -> iterate in reverse so user overrides win
    profiles = load_all_profiles(extra_dirs=extra_dirs, user_dir=user_dir)
    for prof in reversed(profiles):
        if mt in prof.model_types:
            return prof
    return None
