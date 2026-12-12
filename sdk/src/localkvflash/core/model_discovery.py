"""Automatic local LLM discovery across LM Studio, HuggingFace cache, Ollama, and custom folders."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence


@dataclass(frozen=True)
class DiscoveredModel:
    name: str
    path: Path
    fmt: str  # "mlx" | "gguf"
    model_type: str
    size_bytes: int
    source: str

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "path": str(self.path),
            "format": self.fmt,
            "model_type": self.model_type,
            "size_bytes": self.size_bytes,
            "source": self.source,
        }


def default_model_search_roots() -> list[tuple[str, Path]]:
    roots: list[tuple[str, Path]] = [
        ("LM Studio", Path("~/.lmstudio/models")),
        ("HuggingFace", Path("~/.cache/huggingface/hub")),
        ("Local ~/models", Path("~/models")),
        ("Workspace ./models", Path("./models")),
    ]
    env_dirs = os.environ.get("LKVF_MODEL_DIRS", "").strip()
    if env_dirs:
        for raw in env_dirs.split(os.pathsep):
            if raw.strip():
                roots.append(("LKVF_MODEL_DIRS", Path(raw.strip())))
    return [(label, p.expanduser()) for label, p in roots]


def _dir_weights_size(model_dir: Path) -> int:
    total = 0
    for f in model_dir.glob("*.safetensors"):
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total


def _read_model_type(cfg_path: Path) -> str:
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return str(data.get("model_type", "unknown"))
    except Exception:
        return "unknown"


def discover_local_models(
    extra_roots: Sequence[Path] = (),
    max_depth: int = 4,
) -> list[DiscoveredModel]:
    """Scan local directories for runnable MLX model directories and GGUF weight files."""
    roots = default_model_search_roots() + [("Custom", Path(p).expanduser()) for p in extra_roots]
    found: dict[Path, DiscoveredModel] = {}

    for label, root in roots:
        if not root.exists() or not root.is_dir():
            continue

        # Walk bounded depth to avoid slow deep recursion
        stack: list[tuple[Path, int]] = [(root, 0)]
        while stack:
            cur, depth = stack.pop()
            if depth > max_depth:
                continue

            cfg_file = cur / "config.json"
            if cfg_file.is_file() and any(cur.glob("*.safetensors")):
                resolved = cur.resolve()
                if resolved not in found:
                    sz = _dir_weights_size(resolved)
                    # HuggingFace snapshot dir: use parent repo name when dir is a hash
                    name = resolved.name
                    if resolved.parent.name == "snapshots" and resolved.parent.parent.name.startswith("models--"):
                        name = resolved.parent.parent.name.replace("models--", "").replace("--", "/")
                    found[resolved] = DiscoveredModel(
                        name=name,
                        path=resolved,
                        fmt="mlx",
                        model_type=_read_model_type(cfg_file),
                        size_bytes=sz,
                        source=label,
                    )
                continue

            try:
                entries = list(cur.iterdir())
            except OSError:
                continue

            for entry in entries:
                if entry.name.startswith("."):
                    continue
                if entry.is_file() and entry.suffix.lower() == ".gguf":
                    resolved = entry.resolve()
                    if resolved not in found:
                        try:
                            sz = resolved.stat().st_size
                        except OSError:
                            sz = 0
                        found[resolved] = DiscoveredModel(
                            name=resolved.stem,
                            path=resolved,
                            fmt="gguf",
                            model_type="gguf",
                            size_bytes=sz,
                            source=label,
                        )
                elif entry.is_dir() and depth < max_depth:
                    stack.append((entry, depth + 1))

    return sorted(found.values(), key=lambda m: (m.fmt != "mlx", -m.size_bytes, m.name.lower()))


def resolve_model_query(
    query: str,
    extra_roots: Sequence[Path] = (),
) -> Optional[Path]:
    """Resolve an exact path or a fuzzy model name (e.g. 'qwen4', 'gemma4') to a local model path."""
    p = Path(query).expanduser()
    if p.exists():
        return p.resolve()

    q_low = query.lower().strip()
    models = discover_local_models(extra_roots=extra_roots)
    # Exact stem/name match first
    for m in models:
        if m.name.lower() == q_low:
            return m.path
    # Substring match across name, model_type, or path
    for m in models:
        if q_low in m.name.lower() or q_low in m.model_type.lower() or q_low in str(m.path).lower():
            return m.path
    return None
