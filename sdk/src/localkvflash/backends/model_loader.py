"""Unified MLX Model Loader, Dependency Diagnostics & TokenizerAdapter.

Consolidates three historically fragmented responsibilities into one clean contract:
  1. **Pre-flight Dependency Diagnostics**: Detects missing runtime packages or
     unreleased ``mlx-lm`` model modules (e.g. ``qwen4_exp``, ``tiktoken``,
     ``xgrammar``) and surfaces an exact, actionable install command instead of
     opaque loader crashes.
  2. **Single-Track Weight Loading & Sanitization**: Ensures verified-identity
     ``ngram_embedding.weight_scale`` cleanup runs identically whether cold-table
     offloading is ON (16–48 GB) or OFF (pure RAM on 64–128 GB+).
  3. **Unified ``TokenizerAdapter``**: Resolves ``chat_template`` across both
     ``TokenizerWrapper``, inner ``_tokenizer``, ``chat_template.jinja``, and
     ``tokenizer_config.json`` so borrowed-``tiktoken`` checkpoints never fall
     back to plain-text ``user: / assistant:`` prompting and leak markers.
"""

from __future__ import annotations

import importlib.util
import json
import pkgutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from localkvflash.core.cold_table_store import (
    _estimate_prefix_bytes,
    detect_offloadable_cold_tables,
)
from localkvflash.server.tool_parser import (
    inject_tools_fallback_prompt,
    normalize_messages_for_chat_template,
)


@dataclass(frozen=True)
class DependencyDiagnostic:
    ok: bool
    model_type: str
    missing_items: tuple[str, ...]
    fix_command: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "model_type": self.model_type,
            "missing_items": list(self.missing_items),
            "fix_command": self.fix_command,
            "summary": self.summary,
        }


def _resolve_model_type(model_config: dict[str, Any]) -> str:
    mt = str(model_config.get("model_type") or "").strip().lower()
    if not mt and isinstance(model_config.get("text_config"), dict):
        mt = str(model_config["text_config"].get("model_type") or "").strip().lower()
    return mt


def diagnose_model_dependencies(
    model_dir: str | Path,
    model_config: Optional[dict[str, Any]] = None,
    *,
    available_mlx_models: Optional[set[str]] = None,
) -> DependencyDiagnostic:
    """Check whether the local Python environment has every dependency needed to load ``model_dir``."""
    root = Path(model_dir).expanduser().resolve()
    cfg = model_config
    if cfg is None:
        cfg_file = root / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                cfg = {}
        else:
            cfg = {}

    model_type = _resolve_model_type(cfg)
    missing: list[str] = []
    pip_pkgs: list[str] = []

    mlx_lm_checked = available_mlx_models is not None
    if available_mlx_models is None:
        try:
            from mlx_lm import models as mlx_models

            available_mlx_models = {m.name for m in pkgutil.iter_modules(mlx_models.__path__)}
            mlx_lm_checked = True
        except Exception:
            available_mlx_models = set()
            mlx_lm_checked = False

    # 1. Universal mlx-lm architecture module pre-flight (covers Qwen4, Gemma 4, and any future
    #    unreleased model_type that lives only in mlx-lm git main and not yet in PyPI mlx-lm<=0.32.2).
    if model_type and mlx_lm_checked:
        remapping: dict[str, str] = {
            "qwen4_moe": "qwen4_exp",
            "qwen4_moe_text": "qwen4_exp",
            "gemma4_text": "gemma4",
            "gemma4_unified": "gemma4",
        }
        try:
            from localkvflash.core.profiles import collect_mlx_remappings

            for k, v in collect_mlx_remappings().items():
                remapping.setdefault(k, v)
        except Exception:
            pass
        try:
            from mlx_lm import models as mlx_models

            for k, v in (getattr(mlx_models, "MODEL_REMAPPING", {}) or {}).items():
                remapping.setdefault(str(k), str(v))
        except Exception:
            pass

        required_mod = remapping.get(model_type, model_type)
        # Only flag when neither the raw model_type nor its remapped module exists in mlx_lm.models
        if required_mod not in available_mlx_models and model_type not in available_mlx_models:
            missing.append(
                f"mlx-lm (git main with `{required_mod}` module for model_type=`{model_type}` "
                "— not yet in PyPI mlx-lm<=0.32.2)"
            )
            pip_pkgs.append("git+https://github.com/ml-explore/mlx-lm.git")

    # 2. Borrowed tiktoken tokenizer repos WITHOUT a HuggingFace `tokenizer.json`
    #    (e.g. mlx-community/Qwen4-35B-A3B-oQ4e-mtp) strictly require `tiktoken`.
    has_tiktoken_file = (root / "tiktoken.model").is_file() or any(root.glob("*.tiktoken"))
    has_hf_tokenizer_json = (root / "tokenizer.json").is_file()
    if has_tiktoken_file and not has_hf_tokenizer_json:
        if importlib.util.find_spec("tiktoken") is None:
            missing.append("tiktoken (model ships tiktoken.model without tokenizer.json)")
            pip_pkgs.append("tiktoken")

    if not missing:
        return DependencyDiagnostic(
            ok=True,
            model_type=model_type or "unknown",
            missing_items=(),
            fix_command="",
            summary=f"All runtime dependencies satisfied for model_type={model_type or 'unknown'}.",
        )

    fix_cmd = "pip install -U " + " ".join(pip_pkgs)
    summary = (
        f"Cannot load model '{root.name}' (model_type={model_type or 'unknown'}) — "
        f"missing runtime dependencies: {'; '.join(missing)}.\n"
        f"Fix: {fix_cmd}"
    )
    return DependencyDiagnostic(
        ok=False,
        model_type=model_type or "unknown",
        missing_items=tuple(missing),
        fix_command=fix_cmd,
        summary=summary,
    )


def format_missing_dependency_error(model_dir: str | Path, exc: BaseException) -> Optional[RuntimeError]:
    """Turn a runtime ``ModuleNotFoundError`` / ``ImportError`` during model load into an actionable error."""
    if not isinstance(exc, ImportError):
        return None
    pkg = getattr(exc, "name", None) or ""
    if not pkg:
        msg = str(exc)
        marker = "No module named "
        if marker in msg:
            pkg = msg.split(marker, 1)[1].strip().strip("'\"")
    top_pkg = pkg.split(".", 1)[0].strip()
    if not top_pkg:
        return None
    pip_name = {
        "google": "protobuf",
        "PIL": "pillow",
        "yaml": "pyyaml",
    }.get(top_pkg, top_pkg)
    root = Path(model_dir)
    return RuntimeError(
        f"Cannot load model '{root.name}' — required runtime package '{top_pkg}' is not installed ({exc}).\n"
        f"Fix: pip install -U {pip_name}"
    )


def estimate_checkpoint_sizes(
    model_dir: Path,
    weight_map: dict[str, str],
) -> tuple[int, int, dict[str, Any]]:
    """Estimate ``(total_model_weight_bytes, cold_table_bytes, detected_cold_tables)`` before load."""
    unique_files = sorted(set(weight_map.values()))
    total_bytes = 0
    for fn in unique_files:
        fp = model_dir / fn
        if fp.is_file():
            try:
                total_bytes += fp.stat().st_size
            except OSError:
                pass
    if total_bytes == 0:
        for sf in model_dir.glob("*.safetensors"):
            try:
                total_bytes += sf.stat().st_size
            except OSError:
                pass

    detected = detect_offloadable_cold_tables(model_dir, weight_map) if weight_map else {
        "sharded": [],
        "single_per_layer": [],
    }
    cold_bytes = 0
    for prefix in detected.get("sharded", []):
        shard_keys = [wk for wk in weight_map if wk.startswith(prefix + "shards.")]
        cold_bytes += _estimate_prefix_bytes(model_dir, weight_map, shard_keys)
    for prefix in detected.get("single_per_layer", []):
        cand_keys = [
            f"{prefix}.{suf}" for suf in ("weight", "scales", "biases") if f"{prefix}.{suf}" in weight_map
        ]
        cold_bytes += _estimate_prefix_bytes(model_dir, weight_map, cand_keys)
    return total_bytes, cold_bytes, detected


def needs_unified_selective_loader(
    weight_map: dict[str, str],
    *,
    offload_cold_tables: bool,
    has_cold_tables: bool,
) -> bool:
    """Decide whether to run LocalKVFlash's unified selective loader instead of raw ``mlx_load_model``.

    Critically, checkpoints carrying ``ngram_embedding.weight_scale`` (such as Qwen4 QAT /
    ``oQ4e-mtp``) ALWAYS route through the unified loader so pure-RAM loading
    (``offload_cold_tables=False`` or 128 GB auto-RAM mode) cleanly strips identity
    ``weight_scale`` tensors instead of crashing inside ``mlx_lm``.
    """
    if not weight_map:
        return False
    unique_files = set(weight_map.values())
    has_custom_shards = any(not fn.startswith("model") for fn in unique_files)
    has_ngram_scale = any(k.endswith("ngram_embedding.weight_scale") for k in weight_map)
    return has_custom_shards or has_ngram_scale or (offload_cold_tables and has_cold_tables)


def sanitize_extra_weight_scales(weights: dict[str, Any]) -> list[str]:
    """Drop verified-identity (==1.0) ``ngram_embedding.weight_scale`` tensors exported by QAT checkpoints."""
    import mlx.core as mx

    dropped: list[str] = []
    for k in [k for k in weights if k.endswith("ngram_embedding.weight_scale")]:
        val = weights[k]
        mx.eval(val)
        if float(mx.max(mx.abs(val - 1.0)).item()) < 1e-6:
            weights.pop(k)
            dropped.append(k)
    return dropped


# ---------------------------------------------------------------------------
# Unified Tokenizer & Chat Template Adapter (fixes borrowed-tiktoken leaks!)
# ---------------------------------------------------------------------------


def _read_template_from_disk(model_dir: Optional[Path]) -> Optional[str]:
    if model_dir is None or not model_dir.is_dir():
        return None
    jinja_path = model_dir / "chat_template.jinja"
    if jinja_path.is_file():
        try:
            txt = jinja_path.read_text(encoding="utf-8").strip()
            if txt:
                return txt
        except OSError:
            pass
    tok_cfg = model_dir / "tokenizer_config.json"
    if tok_cfg.is_file():
        try:
            data = json.loads(tok_cfg.read_text(encoding="utf-8"))
            tmpl = data.get("chat_template")
            if isinstance(tmpl, str) and tmpl.strip():
                return tmpl
            if isinstance(tmpl, list):
                for entry in tmpl:
                    if isinstance(entry, dict) and entry.get("name") == "default" and entry.get("template"):
                        return str(entry["template"])
        except Exception:
            pass
    return None


def get_effective_chat_template(tokenizer: Any, model_dir: Optional[Path] = None) -> Optional[str]:
    """Locate the active chat template on ``tokenizer``, ``tokenizer._tokenizer``, or disk."""
    direct = getattr(tokenizer, "chat_template", None)
    if isinstance(direct, str) and direct.strip():
        return direct
    inner = getattr(tokenizer, "_tokenizer", None)
    if inner is not None:
        inner_tmpl = getattr(inner, "chat_template", None)
        if isinstance(inner_tmpl, str) and inner_tmpl.strip():
            return inner_tmpl
    return _read_template_from_disk(model_dir)


def ensure_tokenizer_chat_template(tokenizer: Any, model_dir: Optional[Path] = None) -> Optional[str]:
    """Attach a discovered on-disk ``chat_template.jinja`` / ``tokenizer_config.json`` template if missing."""
    tmpl = get_effective_chat_template(tokenizer, model_dir=model_dir)
    if not tmpl:
        return None
    inner = getattr(tokenizer, "_tokenizer", None)
    if inner is not None and not getattr(inner, "chat_template", None):
        try:
            setattr(inner, "chat_template", tmpl)
        except Exception:
            pass
    if not getattr(tokenizer, "chat_template", None):
        try:
            setattr(tokenizer, "chat_template", tmpl)
        except Exception:
            pass
    return tmpl


def encode_messages_with_template(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    tools: Optional[Sequence[dict[str, Any]]] = None,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
    model_dir: Optional[Path] = None,
    encode_text_fn: Optional[Callable[[str], list[int]]] = None,
) -> list[int]:
    """Render and tokenize chat messages via native Jinja2 template (never leaking ``user: / assistant:``).

    Supports passing ``chat_template_kwargs`` (e.g. ``enable_thinking=False``, ``reasoning_effort``)
    across Gemma 4, Qwen3/4, DeepSeek, GLM, and any HuggingFace/Jinja2 template.
    """
    msg_list = normalize_messages_for_chat_template(messages)
    tmpl = ensure_tokenizer_chat_template(tokenizer, model_dir=model_dir)
    extra_kwargs = dict(chat_template_kwargs or {})

    def _encode_str(s: str) -> list[int]:
        if encode_text_fn is not None:
            return encode_text_fn(s)
        return [int(x) for x in tokenizer.encode(s)]

    def _apply_template(cur_msgs: list[dict[str, Any]], cur_tools: Optional[Sequence[dict[str, Any]]]) -> Optional[list[int]]:
        if not (hasattr(tokenizer, "apply_chat_template") and tmpl):
            return None
        call_kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": add_generation_prompt,
        }
        if cur_tools:
            call_kwargs["tools"] = list(cur_tools)
        if extra_kwargs:
            # Try passing all extra kwargs first; gracefully retry with filtered/no extra kwargs if unsupported
            try:
                ids = tokenizer.apply_chat_template(cur_msgs, **call_kwargs, **extra_kwargs)
                return _encode_str(ids) if isinstance(ids, str) else [int(x) for x in ids]
            except TypeError:
                # Filter to kwargs referenced in template text or drop unsupported ones
                filtered = {k: v for k, v in extra_kwargs.items() if k in tmpl}
                if filtered:
                    try:
                        ids = tokenizer.apply_chat_template(cur_msgs, **call_kwargs, **filtered)
                        return _encode_str(ids) if isinstance(ids, str) else [int(x) for x in ids]
                    except Exception:
                        pass
            except Exception:
                return None
        try:
            ids = tokenizer.apply_chat_template(cur_msgs, **call_kwargs)
            return _encode_str(ids) if isinstance(ids, str) else [int(x) for x in ids]
        except Exception:
            return None

    def _render_jinja_fallback(cur_msgs: list[dict[str, Any]], cur_tools: Optional[Sequence[dict[str, Any]]]) -> Optional[list[int]]:
        if not tmpl:
            return None
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
            render_ctx: dict[str, Any] = {
                "messages": cur_msgs,
                "tools": list(cur_tools) if cur_tools else None,
                "add_generation_prompt": add_generation_prompt,
                "bos_token": str(getattr(tokenizer, "bos_token", "") or ""),
                "eos_token": str(getattr(tokenizer, "eos_token", "") or ""),
            }
            render_ctx.update(extra_kwargs)
            rendered = env.from_string(tmpl).render(**render_ctx)
            return _encode_str(str(rendered))
        except Exception:
            return None

    if tmpl:
        if tools:
            res = _apply_template(msg_list, tools)
            if res is not None:
                return res
            msg_list = inject_tools_fallback_prompt(msg_list, tools)
        res = _apply_template(msg_list, None)
        if res is not None:
            return res
        res = _render_jinja_fallback(msg_list, tools if not tools else None)
        if res is not None:
            return res

    # Plain-text fallback ONLY for base/non-chat models genuinely lacking any chat_template
    if tools:
        msg_list = inject_tools_fallback_prompt(msg_list, tools)
    parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msg_list]
    if add_generation_prompt:
        parts.append("assistant:")
    return _encode_str("\n".join(parts))
