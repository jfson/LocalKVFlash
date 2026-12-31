"""Automatic Accelerator Matcher, Open-Source Draft Manifest & Active-Param Guard.

Automatically inspects ANY target model (MLX or GGUF) and assembles the optimal,
strictly positive, fail-safe accelerator stack without user configuration:

Priority Cascade (auto-selected per target model):
  1. ``dflash2``  — Local DFlash 2 block-diffusion draft (``DFlash2DraftModel``)
  2. ``dflash``   — Local DFlash v1 block-diffusion draft (``DFlashDraftModel``)
  3. ``mtp``      — Built-in Multi-Token Prediction head inside target weights (0 download)
  4. ``eagle3``   — Local EAGLE-3 multi-layer feature draft head
  5. ``standard`` — Local same-family tiny autoregressive draft (strictly guarded by
                    ``draft_active_params <= 0.25 * target_active_params`` to prevent
                    negative slowdown on MoE targets!)
  6. ``prompt_lookup+async_eval`` — Always-on zero-VRAM adaptive N-gram Prompt Lookup
                    + ``mx.async_eval`` (100% of models including future releases)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from localkvflash.backends.accelerators.engine import detect_draft_precision


@dataclass
class AcceleratorRecommendation:
    """Open-source accelerator available to download for a local target model."""

    kind: str  # "dflash2" | "dflash" | "eagle3"
    repo_id: str
    approx_size_mb: int
    expected_speedup: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AcceleratorMatchPlan:
    """Full automatic acceleration plan computed for a target model."""

    target_path: str
    target_format: str  # "mlx" | "gguf"
    selected_kind: str  # "dflash2" | "dflash" | "mtp" | "eagle3" | "standard" | "prompt_lookup+async_eval" | "prompt_lookup"
    selected_draft_path: Optional[str] = None
    selected_draft_name: Optional[str] = None
    selected_draft_precision: str = ""
    precision_warning: str = ""
    available_local: list[dict[str, Any]] = field(default_factory=list)
    recommendations: list[dict[str, Any]] = field(default_factory=list)
    has_builtin_mtp: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AccelProfileStore:
    """Persistent empirical hardware benchmark cache (``~/.localkvflash/accel_profile.json``).

    Stores real measured ``tok/s``, ``tokens_per_cycle``, ``accept_rate``, and
    ``draft_precision`` winners per ``(target_model_path)`` so empirical results
    from ``lkvf accel bench`` automatically override static heuristic rankings.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path).expanduser() if path is not None else (Path.home() / ".localkvflash" / "accel_profile.json")

    def load_all(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def get(self, target_path: str | Path) -> dict[str, Any] | None:
        key = str(Path(target_path).expanduser().resolve())
        entry = self.load_all().get(key)
        return entry if isinstance(entry, dict) else None

    def save_winner(self, target_path: str | Path, record: dict[str, Any]) -> None:
        key = str(Path(target_path).expanduser().resolve())
        data = self.load_all()
        data[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Curated Open-Source Draft Manifest (Apache-2.0 / MIT community weights)
# Users can also extend via ~/.localkvflash/draft_manifest.json
# ---------------------------------------------------------------------------

OPEN_SOURCE_DRAFT_MANIFEST: list[dict[str, Any]] = [
    {
        "match_patterns": [r"qwen4[-_]?35b[-_]?a3b"],
        "kind": "dflash2",
        "repo_id": "incoai/Qwen4-35B-A3B-DFlash2",
        "approx_size_mb": 790,
        "expected_speedup": "1.8x–2.6x",
        "notes": "Official DFlash 2 block-diffusion drafter for Qwen4-35B-A3B",
    },
    {
        "match_patterns": [r"qwen3\.8[-_]?27b"],
        "kind": "dflash2",
        "repo_id": "z-lab/Qwen3.8-27B-DFlash2",
        "approx_size_mb": 950,
        "expected_speedup": "2.2x–3.5x",
        "notes": "Official DFlash 2 block-diffusion drafter for Qwen3.8-27B",
    },
    {
        "match_patterns": [r"gemma[-_]?4[-_]?26b[-_]?a4b"],
        "kind": "dflash",
        "repo_id": "z-lab/gemma-4-26B-A4B-it-DFlash",
        "approx_size_mb": 650,
        "expected_speedup": "2.0x–3.0x",
        "notes": "Official z-lab DFlash drafter for Gemma-4-26B-A4B-it",
    },
    {
        "match_patterns": [r"gemma[-_]?4[-_]?31b"],
        "kind": "dflash",
        "repo_id": "z-lab/gemma-4-31B-it-DFlash",
        "approx_size_mb": 850,
        "expected_speedup": "2.0x–3.2x",
        "notes": "Official z-lab DFlash drafter for Gemma-4-31B-it",
    },
    {
        "match_patterns": [r"gemma[-_]?4[-_]?12b"],
        "kind": "dflash",
        "repo_id": "z-lab/gemma4-12B-it-DFlash",
        "approx_size_mb": 520,
        "expected_speedup": "1.8x–2.8x",
        "notes": "Official z-lab DFlash drafter for Gemma-4-12B-it",
    },
    {
        "match_patterns": [r"qwen3[-_]?coder[-_]?30b", r"qwen3[-_]?30b[-_]?a3b"],
        "kind": "dflash",
        "repo_id": "z-lab/Qwen3-Coder-30B-A3B-DFlash",
        "approx_size_mb": 720,
        "expected_speedup": "2.0x–3.2x",
        "notes": "Official z-lab DFlash drafter for Qwen3-30B-A3B / Coder",
    },
    {
        "match_patterns": [r"qwen3\.5[-_]?35b[-_]?a3b"],
        "kind": "dflash",
        "repo_id": "z-lab/Qwen3.5-35B-A3B-DFlash",
        "approx_size_mb": 750,
        "expected_speedup": "2.0x–3.3x",
        "notes": "Official z-lab DFlash drafter for Qwen3.5-35B-A3B",
    },
    {
        "match_patterns": [r"qwen3\.5[-_]?27b"],
        "kind": "dflash",
        "repo_id": "z-lab/Qwen3.5-27B-DFlash",
        "approx_size_mb": 800,
        "expected_speedup": "2.0x–3.2x",
        "notes": "Official z-lab DFlash drafter for Qwen3.5-27B",
    },
    {
        "match_patterns": [r"qwen3\.5[-_]?9b"],
        "kind": "dflash",
        "repo_id": "z-lab/Qwen3.5-9B-DFlash",
        "approx_size_mb": 450,
        "expected_speedup": "1.8x–2.6x",
        "notes": "Official z-lab DFlash drafter for Qwen3.5-9B",
    },
    {
        "match_patterns": [r"qwen3\.5[-_]?4b"],
        "kind": "dflash",
        "repo_id": "z-lab/Qwen3.5-4B-DFlash",
        "approx_size_mb": 350,
        "expected_speedup": "1.6x–2.3x",
        "notes": "Official z-lab DFlash drafter for Qwen3.5-4B",
    },
    {
        "match_patterns": [r"qwen3\.6[-_]?35b"],
        "kind": "dflash",
        "repo_id": "z-lab/Qwen3.6-35B-A3B-DFlash",
        "approx_size_mb": 780,
        "expected_speedup": "2.0x–3.3x",
        "notes": "Official z-lab DFlash drafter for Qwen3.6-35B-A3B",
    },
    {
        "match_patterns": [r"qwen3\.6[-_]?27b"],
        "kind": "dflash",
        "repo_id": "z-lab/Qwen3.6-27B-DFlash",
        "approx_size_mb": 820,
        "expected_speedup": "2.0x–3.2x",
        "notes": "Official z-lab DFlash drafter for Qwen3.6-27B",
    },
    {
        "match_patterns": [r"llama[-_]?3\.1[-_]?8b"],
        "kind": "eagle3",
        "repo_id": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
        "approx_size_mb": 380,
        "expected_speedup": "2.0x–3.0x",
        "notes": "Community EAGLE-3 speculative head for Llama-3.1-8B-Instruct",
    },
    {
        "match_patterns": [r"minimax[-_]?m2\.7"],
        "kind": "dflash",
        "repo_id": "z-lab/MiniMax-M2.7-DFlash",
        "approx_size_mb": 900,
        "expected_speedup": "2.0x–3.0x",
        "notes": "Official z-lab DFlash drafter for MiniMax-M2.7",
    },
    {
        "match_patterns": [r"kimi[-_]?k2\.6", r"kimi[-_]?k2\.5"],
        "kind": "dflash",
        "repo_id": "z-lab/Kimi-K2.6-DFlash",
        "approx_size_mb": 1100,
        "expected_speedup": "2.0x–3.2x",
        "notes": "Official z-lab DFlash drafter for Kimi-K2.5 / K2.6",
    },
]


def _load_manifest_entries() -> list[dict[str, Any]]:
    entries = list(OPEN_SOURCE_DRAFT_MANIFEST)
    user_file = Path.home() / ".localkvflash" / "draft_manifest.json"
    if user_file.is_file():
        try:
            extra = json.loads(user_file.read_text(encoding="utf-8"))
            if isinstance(extra, list):
                entries = extra + entries
        except Exception:
            pass
    return entries


def detect_builtin_mtp(model_dir: Path) -> bool:
    """Detect whether a target MLX model directory contains native MTP / built-in drafter weights.

    Single source of truth delegating structural weight discovery to ``mtp_loader.detect_standalone_mtp_spec``
    so Qwen4 ``mtp.*``, DeepSeek/GLM ``nextn_predict_layers.*`` / ``eh_proj``, and Gemma 4
    ``assistant.*`` / ``drafter.*`` layouts are discovered consistently across CLI, API, and Loader.
    """
    from localkvflash.backends.accelerators.mtp_loader import detect_standalone_mtp_spec

    cfg_path = model_dir / "config.json"
    base_layers: Optional[int] = None
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            tc = cfg.get("text_config", cfg)
            raw_l = tc.get("num_hidden_layers")
            if raw_l is not None:
                base_layers = int(raw_l)
        except Exception:
            pass
    return detect_standalone_mtp_spec(model_dir, base_num_layers=base_layers) is not None


def is_eagle3_config(cfg: dict[str, Any]) -> bool:
    archs = [str(a).lower() for a in (cfg.get("architectures") or [])]
    return (
        any("eagle3" in a or "eagle" in a for a in archs)
        or "eagle_config" in cfg
        or "eagle_aux_hidden_state_layer_ids" in cfg
    )


def is_dflash_config(cfg: dict[str, Any]) -> tuple[bool, str]:
    """Return ``(is_dflash, kind)`` where kind is ``'dflash2'`` or ``'dflash'``."""
    archs = cfg.get("architectures") or []
    dc = cfg.get("dflash_config") or {}
    if "DFlash2DraftModel" in archs or "conv_kernel_size" in dc or "selector_rank" in dc:
        return True, "dflash2"
    if "DFlashDraftModel" in archs or "dflash_config" in cfg:
        return True, "dflash"
    return False, ""


def estimate_active_params_billions(model_name: str, cfg: dict[str, Any] | None = None) -> float:
    """Roughly estimate active parameters (in billions) to guard against slow dense drafts on MoE targets."""
    low = model_name.lower()
    # Explicit MoE active tag like "A3B", "A4B", "A10B", "A17B"
    m_act = re.search(r"[-_]a(\d+(?:\.\d+)?)b", low)
    if m_act:
        return float(m_act.group(1))
    # Explicit total size tag like "0.6B", "1.7B", "4B", "8B", "27B", "32B"
    m_tot = re.search(r"(\d+(?:\.\d+)?)b", low)
    if m_tot:
        return float(m_tot.group(1))
    # Fallback estimate from hidden_size & num_hidden_layers
    if cfg:
        tc = cfg.get("text_config", cfg)
        h = int(tc.get("hidden_size") or 0)
        l = int(tc.get("num_hidden_layers") or 0)
        if h and l:
            return max(0.2, (12.0 * h * h * l) / 1e9)
    return 0.0


def recommend_open_source_drafts(model_name: str) -> list[AcceleratorRecommendation]:
    """Match ``model_name`` against the open-source draft manifest."""
    low = model_name.lower()
    out: list[AcceleratorRecommendation] = []
    seen: set[str] = set()
    for item in _load_manifest_entries():
        pats = item.get("match_patterns") or []
        if any(re.search(p, low) for p in pats):
            repo_id = str(item.get("repo_id") or "")
            if repo_id and repo_id not in seen:
                seen.add(repo_id)
                out.append(
                    AcceleratorRecommendation(
                        kind=str(item.get("kind", "dflash")),
                        repo_id=repo_id,
                        approx_size_mb=int(item.get("approx_size_mb", 600)),
                        expected_speedup=str(item.get("expected_speedup", "1.8x–3.0x")),
                        notes=str(item.get("notes", "")),
                    )
                )
    return out


def _family_tokens(name: str) -> set[str]:
    low = name.lower()
    fams = (
        "qwen4",
        "qwen3.8",
        "qwen3.6",
        "qwen3.5",
        "qwen3",
        "qwen2.5",
        "llama-3",
        "llama3",
        "llama-4",
        "llama4",
        "gemma-4",
        "gemma4",
        "gemma-3",
        "deepseek",
        "minimax",
        "kimi",
        "glm",
        "muse",
        "mistral",
    )
    matched: set[str] = set()
    for f in fams:
        if f in low:
            matched.add(f.replace("-", ""))
    return matched


def _scan_special_drafts(extra_dirs: Optional[list[Path]] = None) -> list[dict[str, Any]]:
    """Scan local directories for DFlash2, DFlash v1, and EAGLE-3 draft weights."""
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

    found: list[dict[str, Any]] = []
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
                name = parent.name
                if parent.parent.name == "snapshots" and parent.parent.parent.name.startswith("models--"):
                    name = parent.parent.parent.name[len("models--") :].replace("--", "/")
                dc = cfg.get("dflash_config") or {}
                pinfo = detect_draft_precision(draft_path=parent, cfg=cfg)
                found.append(
                    {
                        "name": name,
                        "path": key,
                        "kind": df_kind if is_df else "eagle3",
                        "draft_precision": pinfo.precision,
                        "draft_bits": pinfo.bits,
                        "is_quantized": pinfo.is_quantized,
                        "precision_warning": pinfo.warning,
                        "vocab_size": int(cfg.get("draft_vocab_size") or cfg.get("vocab_size") or 0),
                        "hidden_size": int(cfg.get("hidden_size") or 0),
                        "target_layer_ids": list(
                            dc.get("target_layer_ids")
                            or cfg.get("eagle_aux_hidden_state_layer_ids")
                            or []
                        ),
                        "block_size": int(dc.get("block_size", cfg.get("block_size", 8))),
                    }
                )
        except OSError:
            continue
    return found


def build_accelerator_plan(
    target_model_path: str | Path,
    *,
    local_models: Optional[list[dict[str, Any]]] = None,
    extra_dirs: Optional[list[Path]] = None,
) -> AcceleratorMatchPlan:
    """Compute the optimal, strictly-positive, fail-safe accelerator plan for ``target_model_path``."""
    target = Path(target_model_path).expanduser().resolve()
    is_gguf = target.is_file() and target.suffix.lower() == ".gguf"
    fmt = "gguf" if is_gguf else "mlx"

    if is_gguf:
        return AcceleratorMatchPlan(
            target_path=str(target),
            target_format="gguf",
            selected_kind="prompt_lookup",
            available_local=[{"kind": "prompt_lookup", "name": "Adaptive N-gram Prompt Lookup (0 GB)"}],
            recommendations=[],
            reason="Zero-VRAM adaptive N-gram Prompt Lookup active for GGUF.",
        )

    cfg_file = target / "config.json"
    tcfg: dict[str, Any] = {}
    if cfg_file.is_file():
        try:
            tcfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            tcfg = {}
    tc = tcfg.get("text_config", tcfg)
    t_vocab = int(tc.get("vocab_size") or 0)
    t_hidden = int(tc.get("hidden_size") or 0)
    t_layers = int(tc.get("num_hidden_layers") or 0)
    t_name = target.name
    t_fams = _family_tokens(t_name)
    t_active_b = estimate_active_params_billions(t_name, tcfg)

    available: list[dict[str, Any]] = []
    special_drafts = _scan_special_drafts(extra_dirs=extra_dirs)

    # 1 & 2. Match local DFlash2 / DFlash v1 / EAGLE-3 drafts
    for d in special_drafts:
        if t_vocab and d["vocab_size"] and d["vocab_size"] != t_vocab:
            continue
        if t_hidden and d["hidden_size"] and d["hidden_size"] != t_hidden:
            continue
        tids = d.get("target_layer_ids") or []
        if tids and t_layers and max(int(x) for x in tids) >= t_layers:
            continue
        d_fams = _family_tokens(d["name"])
        if t_fams and d_fams and not (t_fams & d_fams):
            continue
        available.append(d)

    # 3. Built-in MTP check inside target model weights
    has_mtp = detect_builtin_mtp(target)
    if has_mtp:
        available.append(
            {
                "kind": "mtp",
                "name": f"{t_name} (built-in MTP)",
                "path": str(target),
                "draft_precision": "native",
                "draft_bits": 0,
                "is_quantized": False,
                "precision_warning": "",
            }
        )

    # 4. Local tiny same-family/same-vocab standard draft (STRICT Active-Param Ratio Guard!)
    # Prevents negative slowdown (e.g. never auto-pair 4B dense draft with 3B-active 30B MoE!).
    if local_models and t_vocab > 0 and t_active_b > 0:
        best_tiny: Optional[dict[str, Any]] = None
        best_tiny_b = 1e9
        for cand in local_models:
            cpath = Path(str(cand.get("path", ""))).expanduser()
            if not cpath.is_dir() or cpath.resolve() == target:
                continue
            ccfg_file = cpath / "config.json"
            if not ccfg_file.is_file():
                continue
            try:
                ccfg = json.loads(ccfg_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if is_dflash_config(ccfg)[0] or is_eagle3_config(ccfg):
                continue
            ctc = ccfg.get("text_config", ccfg)
            if int(ctc.get("vocab_size") or 0) != t_vocab:
                continue
            c_fams = _family_tokens(cpath.name)
            if t_fams and c_fams and not (t_fams & c_fams):
                continue
            c_active_b = estimate_active_params_billions(cpath.name, ccfg)
            # Strict guard: draft must be <= 25% of target's ACTIVE parameters (e.g. 0.6B for 3B+ active)
            if 0 < c_active_b <= 0.25 * t_active_b and c_active_b < best_tiny_b:
                best_tiny_b = c_active_b
                cpinfo = detect_draft_precision(draft_path=cpath, cfg=ccfg)
                best_tiny = {
                    "kind": "standard",
                    "name": cpath.name,
                    "path": str(cpath.resolve()),
                    "active_params_b": c_active_b,
                    "draft_precision": cpinfo.precision,
                    "draft_bits": cpinfo.bits,
                    "is_quantized": cpinfo.is_quantized,
                    "precision_warning": "",
                }
        if best_tiny is not None:
            available.append(best_tiny)

    # 5. Always-on Zero-VRAM universal floor
    available.append(
        {
            "kind": "prompt_lookup+async_eval",
            "name": "Adaptive N-gram Prompt Lookup + async_eval (0 GB)",
            "path": None,
            "draft_precision": "zero_vram",
            "draft_bits": 0,
            "is_quantized": False,
            "precision_warning": "",
        }
    )

    # Precision-Aware Priority Ranking:
    # Unquantized BF16/FP16 DFlash2 > Q8 DFlash2 > BF16/FP16 DFlash > Q8 DFlash >
    # Native MTP > Unquantized/Q8 EAGLE-3 > Guarded Standard > Prompt Lookup + async_eval >>
    # 4-bit (or lower) quantized external drafts (NEVER auto-selected over BF16 or Native MTP!).
    def _candidate_rank(item: dict[str, Any]) -> tuple[int, int]:
        kind = str(item.get("kind") or "")
        bits = int(item.get("draft_bits") or 0)
        is_low_bit_ext = kind in ("dflash2", "dflash", "eagle3") and 0 < bits <= 4
        if is_low_bit_ext:
            sub = {"dflash2": 0, "dflash": 1, "eagle3": 2}.get(kind, 9)
            return (20 + sub, -bits)
        is_q8 = kind in ("dflash2", "dflash", "eagle3") and bits == 8
        base_map = {
            ("dflash2", False): 0,
            ("dflash2", True): 1,
            ("dflash", False): 2,
            ("dflash", True): 3,
            ("mtp", False): 4,
            ("eagle3", False): 5,
            ("eagle3", True): 6,
            ("standard", False): 7,
            ("prompt_lookup+async_eval", False): 8,
        }
        return (base_map.get((kind, is_q8), 50), 0)

    available.sort(key=_candidate_rank)
    chosen = available[0]
    chosen_reason = f"Auto-selected {chosen['kind']}" + (
        f" ({chosen['name']}, {chosen.get('draft_precision') or 'auto'})" if chosen.get("name") else ""
    )

    # Honor empirical hardware benchmark winner from AccelProfileStore if still present locally
    profile_winner = AccelProfileStore().get(target)
    if profile_winner:
        w_kind = str(profile_winner.get("selected_kind") or "")
        w_path = profile_winner.get("selected_draft_path")
        for cand in available:
            if cand.get("kind") == w_kind and (w_path is None or cand.get("path") == w_path):
                chosen = cand
                w_tps = profile_winner.get("mean_tps")
                tps_str = f", {w_tps:.1f} tok/s measured" if isinstance(w_tps, (int, float)) else ""
                chosen_reason = f"Empirical profile winner: {w_kind} ({cand.get('draft_precision', 'auto')}{tps_str})"
                break

    # Surface warning if any quantized <=4-bit external draft was demoted
    demoted_warn = ""
    for cand in available:
        if cand is not chosen and cand.get("precision_warning"):
            demoted_warn = str(cand["precision_warning"])
            break

    # Recommendations (filter out repos already present locally)
    local_names_low = {str(d.get("name", "")).lower() for d in special_drafts}
    recs = [
        r.to_dict()
        for r in recommend_open_source_drafts(t_name)
        if r.repo_id.lower() not in local_names_low
    ]

    return AcceleratorMatchPlan(
        target_path=str(target),
        target_format="mlx",
        selected_kind=str(chosen["kind"]),
        selected_draft_path=chosen.get("path"),
        selected_draft_name=chosen.get("name"),
        selected_draft_precision=str(chosen.get("draft_precision") or ""),
        precision_warning=str(chosen.get("precision_warning") or demoted_warn),
        available_local=available,
        recommendations=recs,
        has_builtin_mtp=has_mtp,
        reason=chosen_reason,
    )
