"""Persistent local model & draft-model registry (~/.localkvflash/models.json).

Supports 1-click scanning of LM Studio / HuggingFace / ~/models directories,
manual import of arbitrary MLX folders or .gguf files, and automatic pairing
of open-source DFlash2 / speculative draft models.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from localkvflash.core.model_discovery import DiscoveredModel, discover_local_models

DEFAULT_REGISTRY_PATH = Path.home() / ".localkvflash" / "models.json"


@dataclass
class DraftModelEntry:
    name: str
    path: str
    kind: str  # "dflash2" | "standard"
    size_bytes: int
    vocab_size: int = 0
    block_size: int = 8
    base_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dir_size_bytes(p: Path) -> int:
    if p.is_file():
        try:
            return p.stat().st_size
        except OSError:
            return 0
    total = 0
    try:
        for child in p.rglob("*"):
            if child.is_file():
                try:
                    total += child.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _is_dflash2_config(cfg: dict[str, Any]) -> bool:
    archs = cfg.get("architectures") or []
    return (
        "DFlash2DraftModel" in archs
        or "DFlashDraftModel" in archs
        or "dflash_config" in cfg
    )


def _is_special_draft_config(cfg: dict[str, Any]) -> bool:
    from localkvflash.backends.accelerators.matcher import is_dflash_config, is_eagle3_config

    return is_dflash_config(cfg)[0] or is_eagle3_config(cfg)


def discover_draft_models(extra_dirs: Optional[list[Path]] = None) -> list[DraftModelEntry]:
    """Scan standard cache directories for open-source DFlash2 / DFlash v1 / EAGLE-3 draft models."""
    from localkvflash.backends.accelerators.matcher import is_dflash_config, is_eagle3_config

    roots: list[Path] = []
    if extra_dirs:
        roots.extend(extra_dirs)
    env_dirs = os.environ.get("LKVF_MODEL_DIRS", "")
    for raw in env_dirs.split(os.pathsep):
        if raw.strip():
            roots.append(Path(raw.strip()).expanduser())
    roots.extend(
        [
            Path.home() / ".cache" / "huggingface" / "hub",
            Path.home() / ".lmstudio" / "models",
            Path.home() / "models",
            Path.cwd() / "models",
        ]
    )

    found: list[DraftModelEntry] = []
    seen: set[str] = set()

    for root in roots:
        if not root.exists():
            continue
        try:
            for cfg_path in root.rglob("config.json"):
                parent = cfg_path.parent
                key = str(parent.resolve())
                if key in seen:
                    continue
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                is_df, df_kind = is_dflash_config(cfg)
                is_eg = is_eagle3_config(cfg)
                if not is_df and not is_eg:
                    continue
                if not any(parent.glob("*.safetensors")):
                    continue
                seen.add(key)
                # Derive friendly name from HF hub folder if snapshot hash
                name = parent.name
                if parent.parent.name == "snapshots" and parent.parent.parent.name.startswith("models--"):
                    name = parent.parent.parent.name[len("models--") :].replace("--", "/")
                dc = cfg.get("dflash_config") or {}
                found.append(
                    DraftModelEntry(
                        name=name,
                        path=key,
                        kind=df_kind if is_df else "eagle3",
                        size_bytes=_dir_size_bytes(parent),
                        vocab_size=int(cfg.get("draft_vocab_size") or cfg.get("vocab_size") or 0),
                        block_size=int(dc.get("block_size", cfg.get("block_size", 8))),
                        base_hint=name.lower(),
                    )
                )
        except OSError:
            continue

    found.sort(key=lambda d: d.name.lower())
    return found


def find_matching_draft(
    target_model_path: str | Path,
    drafts: Optional[list[DraftModelEntry]] = None,
) -> Optional[DraftModelEntry]:
    """Find the highest-priority compatible local DFlash2 / DFlash v1 / EAGLE-3 draft model."""
    target = Path(target_model_path).expanduser().resolve()
    cfg_file = target / "config.json"
    if not cfg_file.is_file():
        return None
    try:
        tcfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    tc = tcfg.get("text_config", tcfg)
    t_vocab = int(tc.get("vocab_size") or 0)
    t_hidden = int(tc.get("hidden_size") or 0)
    t_layers = int(tc.get("num_hidden_layers") or 0)
    t_name = target.name.lower()

    candidates = drafts if drafts is not None else discover_draft_models()
    priority = {"dflash2": 0, "dflash": 1, "eagle3": 2, "standard": 3}
    matched: list[DraftModelEntry] = []
    for d in candidates:
        if d.kind not in ("dflash2", "dflash", "eagle3"):
            continue
        if t_vocab and d.vocab_size and d.vocab_size != t_vocab:
            continue
        try:
            dcfg = json.loads((Path(d.path) / "config.json").read_text(encoding="utf-8"))
            if t_hidden and int(dcfg.get("hidden_size", 0)) and int(dcfg.get("hidden_size", 0)) != t_hidden:
                continue
            tids = (
                (dcfg.get("dflash_config") or {}).get("target_layer_ids")
                or dcfg.get("eagle_aux_hidden_state_layer_ids")
                or []
            )
            if tids and t_layers and max(int(x) for x in tids) >= t_layers:
                continue
        except Exception:
            continue
        for family_key in (
            "qwen4",
            "qwen3.8",
            "qwen3.6",
            "qwen3.5",
            "qwen3",
            "llama",
            "gemma",
            "deepseek",
            "minimax",
            "kimi",
            "glm",
            "muse",
        ):
            if family_key in t_name and family_key in d.base_hint:
                matched.append(d)
                break
    if not matched:
        return None
    matched.sort(key=lambda x: priority.get(x.kind, 99))
    return matched[0]


def _load_registry_data(registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    if not registry_path.is_file():
        return {"imported": []}
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("imported"), list):
            return data
    except Exception:
        pass
    return {"imported": []}


def _save_registry_data(data: dict[str, Any], registry_path: Path = DEFAULT_REGISTRY_PATH) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def import_model_path(
    raw_path: str | Path,
    *,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    """Validate and register a local MLX model directory or .gguf file."""
    p = Path(raw_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")

    fmt = "mlx"
    model_type = "unknown"
    if p.is_file():
        if p.suffix.lower() != ".gguf":
            raise ValueError("Only MLX model directories or .gguf files can be imported.")
        fmt = "gguf"
        model_type = "gguf"
    else:
        cfg_file = p / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                if _is_special_draft_config(cfg):
                    raise ValueError("This is a speculative draft model (DFlash/EAGLE-3); select it as an accelerator draft.")
                model_type = str(cfg.get("model_type") or cfg.get("text_config", {}).get("model_type") or "unknown")
            except ValueError:
                raise
            except Exception:
                pass
        elif any(p.glob("*.gguf")):
            ggufs = sorted(p.glob("*.gguf"))
            p = ggufs[0].resolve()
            fmt = "gguf"
            model_type = "gguf"
        else:
            raise ValueError("Directory must contain config.json (MLX) or a .gguf file.")

    entry = {
        "name": p.stem if p.is_file() else p.name,
        "path": str(p),
        "format": fmt,
        "model_type": model_type,
        "source": "imported",
        "size_bytes": _dir_size_bytes(p),
    }

    data = _load_registry_data(registry_path)
    imported = [item for item in data.get("imported", []) if item.get("path") != entry["path"]]
    imported.append(entry)
    data["imported"] = imported
    _save_registry_data(data, registry_path)
    return entry


def scan_registered_models(
    *,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    extra_dirs: Optional[list[Path]] = None,
) -> dict[str, Any]:
    """Scan local drives + persisted manual imports + auto-paired draft models."""
    discovered: list[DiscoveredModel] = discover_local_models(extra_roots=extra_dirs or ())
    drafts = discover_draft_models(extra_dirs=extra_dirs)

    models_by_path: dict[str, dict[str, Any]] = {}
    for m in discovered:
        # Exclude DFlash/EAGLE-3 draft directories from primary model list
        if m.fmt == "mlx" and (m.path / "config.json").is_file():
            try:
                if _is_special_draft_config(json.loads((m.path / "config.json").read_text(encoding="utf-8"))):
                    continue
            except Exception:
                pass
        key = str(m.path.resolve())
        paired = find_matching_draft(m.path, drafts)
        from localkvflash.backends.accelerators.matcher import (
            detect_builtin_mtp,
            recommend_open_source_drafts,
        )

        recs = [
            r.to_dict()
            for r in recommend_open_source_drafts(m.name)
            if not (paired and paired.name.lower() == r.repo_id.lower())
        ]
        models_by_path[key] = {
            "name": m.name,
            "path": key,
            "format": m.fmt,
            "model_type": m.model_type,
            "source": m.source,
            "size_bytes": m.size_bytes,
            "paired_draft": paired.to_dict() if paired else None,
            "has_builtin_mtp": detect_builtin_mtp(m.path) if m.fmt == "mlx" else False,
            "recommended_accelerators": recs,
        }

    # Merge persisted manual imports (skip any deleted paths)
    reg = _load_registry_data(registry_path)
    for item in reg.get("imported", []):
        p = Path(item.get("path", ""))
        if not p.exists():
            continue
        key = str(p.resolve())
        if key not in models_by_path:
            paired = find_matching_draft(p, drafts)
            models_by_path[key] = {
                **item,
                "path": key,
                "size_bytes": _dir_size_bytes(p),
                "paired_draft": paired.to_dict() if paired else None,
            }

    models = sorted(models_by_path.values(), key=lambda x: x["name"].lower())
    return {
        "models": models,
        "draft_models": [d.to_dict() for d in drafts],
    }


def pick_best_default_model(
    *,
    ram_total_bytes: Optional[int] = None,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    extra_dirs: Optional[list[Path]] = None,
) -> Optional[dict[str, Any]]:
    """Select the optimal default local model (prefers DFlash2-paired MLX fitting in RAM, else first)."""
    import psutil

    total_ram = ram_total_bytes or int(psutil.virtual_memory().total)
    # Allow models up to ~75% of RAM (cold-table offloading trims resident RAM further)
    ram_ceiling = int(total_ram * 0.80)
    scanned = scan_registered_models(registry_path=registry_path, extra_dirs=extra_dirs)
    models = scanned.get("models") or []
    if not models:
        return None

    def _score(m: dict[str, Any]) -> tuple[int, int, int, int]:
        fits = 1 if (m.get("size_bytes") or 0) <= ram_ceiling else 0
        has_draft = 1 if m.get("paired_draft") else 0
        is_mlx = 1 if m.get("format") == "mlx" else 0
        # Among models that fit, prefer DFlash2-paired MLX, then larger higher-capability model
        size_score = int(m.get("size_bytes") or 0) if fits else -int(m.get("size_bytes") or 0)
        return (fits, has_draft, is_mlx, size_score)

    return max(models, key=_score)
