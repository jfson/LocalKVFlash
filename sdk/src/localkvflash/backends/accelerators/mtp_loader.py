"""Universal Standalone MTP Loader for All Open-Source MoE Architectures.

Many open-source MoE checkpoints ship built-in Multi-Token Prediction (MTP) heads
in their safetensors shards (DeepSeek V3/V3.2/R1, Qwen3-Next, Qwen3.5, Qwen4,
GLM-4.7/5, MiniMax-M2, MiMo-V2, etc.), but upstream ``mlx-lm`` text ports often
discard those ``mtp.*`` / ``nextn.*`` / extra ``layers.{N+k}.*`` tensors during
``sanitize()``.

Instead of writing one loader per model name, this module provides a single
model-agnostic pipeline driven purely by checkpoint weight structure and dynamic
reuse of the target model's own ``DecoderLayer`` classes:

  1. **Universal Weight Discovery & Selective Loading**:
     Scans ``model.safetensors.index.json`` for any MTP layout (``mtp.*``,
     ``model.mtp.*``, ``nextn_predict_layers.*``, or extra ``layers.{N+k}.*``
     carrying ``eh_proj``), reads only the shards containing MTP tensors,
     performs universal MoE/conv/norm sanitization and exact per-module mixed
     quantization inference, and verifies ``load_weights(..., strict=True)``.

  2. **Two Generic Architectural Paradigms** (covering all modern MoE MTP heads):
     - ``StandardConcatMTPHead`` (single-stream residual ``[B, S, d]``):
       ``concat(enorm(e), hnorm(h)) -> eh_proj/fc (2d -> d) -> target DecoderLayer(s) -> norm``
       Covers DeepSeek V3/V3.2, Qwen3-Next/3.5, GLM-4.7/5, MiMo-V2, etc.
     - ``HyperConnectionMTPHead`` (multi-stream residual ``[B, S, hc * d]``):
       ``fc_hidden(norm(h)) + fc_embedding(norm(e)) -> target DecoderLayer(s) -> hyper_connection_mixer``
       Covers Qwen4 and any future Hyper-Connection multi-stream MoE architecture.

  3. **Unified ``MTPHeadProtocol``**:
     Every loaded head exposes ``wants_raw_hyper_hidden``, ``make_cache()``, and
     ``__call__(hidden_states, token_embeddings, cache=None) -> (next_hidden, out_hidden)``,
     allowing ``NativeMTPAccelerator`` to stay 100% model-agnostic.
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:  # Non-Apple-Silicon platforms
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_NNModule = nn.Module if nn is not None else object

_ZERO_CENTERED_NORM_SUFFIXES = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)

_EXTRA_LAYER_RE = re.compile(r"^(?:language_model\.)?(?:model\.)?layers\.(\d+)\.")


@dataclass(frozen=True)
class StandaloneMTPSpec:
    """Structural description of standalone MTP / built-in drafter weights discovered in a checkpoint."""

    paradigm: str  # "hyper_connection" | "standard_concat" | "q_only_assistant"
    prefixes: tuple[str, ...]  # Ordered checkpoint prefixes (one per standalone MTP / drafter head)
    weight_keys: tuple[str, ...]
    fold_zero_centered_norms: bool = False


def _load_weight_map(model_dir: Path, weight_map: dict[str, str] | None = None) -> dict[str, str]:
    if weight_map is not None:
        return weight_map
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        try:
            return json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {}) or {}
        except Exception:
            return {}
    # Single-shard checkpoint fallback: read only the safetensors JSON header (0 tensor bytes read)
    single_files = sorted(model_dir.glob("*.safetensors"))
    if len(single_files) == 1:
        sf = single_files[0]
        try:
            with open(sf, "rb") as fp:
                hdr_len = struct.unpack("<Q", fp.read(8))[0]
                if 0 < hdr_len <= 64 * 1024 * 1024:
                    meta = json.loads(fp.read(hdr_len).decode("utf-8"))
                    return {k: sf.name for k in meta if k != "__metadata__"}
        except Exception:
            pass
    return {}


def _detect_zero_centered_norm_fold(weight_map: dict[str, str], keys: list[str]) -> bool:
    """Detect whether checkpoint stores zero-centered RMSNorm weights (`w` for `1 + w`)."""
    if any(
        k.startswith("model.language_model.")
        or (k.startswith("language_model.") and ".ngram_embedding.shards." in k)
        for k in weight_map
    ):
        return True
    # Qwen3-Next / Qwen3.5 MTP checkpoints use zero-centered pre_fc_norm_* when language_model prefix exists
    if any(k.startswith("model.language_model.") for k in keys):
        return True
    return False


def detect_standalone_mtp_spec(
    model_dir: Path | str,
    *,
    weight_map: dict[str, str] | None = None,
    base_num_layers: int | None = None,
) -> StandaloneMTPSpec | None:
    """Inspect a checkpoint's weight map and classify any standalone MTP heads structurally."""
    root = Path(model_dir).expanduser().resolve()
    wm = _load_weight_map(root, weight_map)
    if not wm:
        return None

    # 1. Explicit `mtp.*` / `model.mtp.*` / `language_model.mtp.*` container
    mtp_prefixes: dict[str, list[str]] = {}
    for k in wm:
        for pref in ("model.language_model.mtp.", "language_model.mtp.", "model.mtp.", "mtp."):
            if k.startswith(pref):
                mtp_prefixes.setdefault(pref, []).append(k)
                break

    if mtp_prefixes:
        # Pick the primary prefix carrying MTP weights
        pref = max(mtp_prefixes, key=lambda p: len(mtp_prefixes[p]))
        keys = sorted(mtp_prefixes[pref])
        stripped = [k[len(pref) :] for k in keys]
        is_hc = any(s.startswith("fc_hidden.") for s in stripped) and any(
            s.startswith("fc_embedding.") for s in stripped
        )
        has_layer_weights = any(
            tok in s
            for s in stripped
            for tok in ("layers.", "self_attn.", "mlp.", "eh_proj.", "fc_hidden.")
        )
        if not has_layer_weights:
            return None
        paradigm = "hyper_connection" if is_hc else "standard_concat"
        return StandaloneMTPSpec(
            paradigm=paradigm,
            prefixes=(pref,),
            weight_keys=tuple(keys),
            fold_zero_centered_norms=_detect_zero_centered_norm_fold(wm, keys),
        )

    # 2. DeepSeek / GLM / MiMo style extra MTP layers (`model.layers.{N_base + k}.eh_proj.*` or `nextn_predict_layers.{k}.*`)
    nextn_groups: dict[str, list[str]] = {}
    for k in wm:
        m = re.match(r"^((?:model\.)?nextn_predict_layers\.\d+\.)", k)
        if m:
            nextn_groups.setdefault(m.group(1), []).append(k)
    if nextn_groups:
        ordered_prefs = tuple(sorted(nextn_groups))
        all_keys = tuple(sorted(k for ks in nextn_groups.values() for k in ks))
        return StandaloneMTPSpec(
            paradigm="standard_concat",
            prefixes=ordered_prefs,
            weight_keys=all_keys,
            fold_zero_centered_norms=False,
        )

    # Extra numbered layers beyond `base_num_layers` carrying `eh_proj`
    eh_layer_prefs: set[str] = set()
    for k in wm:
        if ".eh_proj." in k:
            m = _EXTRA_LAYER_RE.match(k)
            if m:
                l_idx = int(m.group(1))
                if base_num_layers is None or l_idx >= base_num_layers:
                    eh_layer_prefs.add(m.group(0))
    if eh_layer_prefs:
        ordered_prefs = tuple(
            sorted(eh_layer_prefs, key=lambda p: int(_EXTRA_LAYER_RE.match(p).group(1)))  # type: ignore[union-attr]
        )
        all_keys = tuple(sorted(k for k in wm if any(k.startswith(p) for p in ordered_prefs)))
        return StandaloneMTPSpec(
            paradigm="standard_concat",
            prefixes=ordered_prefs,
            weight_keys=all_keys,
            fold_zero_centered_norms=False,
        )

    # 3. Gemma 4 / Q-only built-in Assistant / Drafter heads (`assistant.*`, `drafter.*`,
    #    `model.assistant.*`, `language_model.assistant.*` carrying `pre_projection` + `post_projection`)
    asst_prefixes: dict[str, list[str]] = {}
    for k in wm:
        for pref in (
            "model.language_model.assistant.",
            "language_model.assistant.",
            "model.assistant.",
            "assistant.",
            "model.language_model.drafter.",
            "language_model.drafter.",
            "model.drafter.",
            "drafter.",
        ):
            if k.startswith(pref):
                asst_prefixes.setdefault(pref, []).append(k)
                break
    if asst_prefixes:
        pref = max(asst_prefixes, key=lambda p: len(asst_prefixes[p]))
        keys = sorted(asst_prefixes[pref])
        stripped = [k[len(pref) :] for k in keys]
        has_proj = any("pre_projection." in s for s in stripped) or any("post_projection." in s for s in stripped)
        has_layers = any("layers." in s or "self_attn." in s for s in stripped)
        if has_proj or has_layers:
            return StandaloneMTPSpec(
                paradigm="q_only_assistant",
                prefixes=(pref,),
                weight_keys=tuple(keys),
                fold_zero_centered_norms=False,
            )

    return None


def has_standalone_mtp_weights(
    model_dir: Path | str,
    weight_map: dict[str, str] | None = None,
    *,
    base_num_layers: int | None = None,
) -> bool:
    """Return True if ``model_dir`` ships standalone MTP weights loadable by this registry."""
    return (
        detect_standalone_mtp_spec(model_dir, weight_map=weight_map, base_num_layers=base_num_layers)
        is not None
    )


# ---------------------------------------------------------------------------
# Shared Model-Agnostic Weight Sanitization & Quantization Helpers
# ---------------------------------------------------------------------------


def _infer_quant_config(path: str, module: Any, weights: dict[str, Any]) -> Any:
    """Infer exact ``(bits, group_size, mode)`` directly from safetensors tensor shapes."""
    w = weights.get(f"{path}.weight")
    s = weights.get(f"{path}.scales")
    if w is None or s is None or not hasattr(module, "weight"):
        return False
    in_features = int(module.weight.shape[-1])
    packed_cols = int(w.shape[-1])
    num_groups = int(s.shape[-1])
    if packed_cols <= 0 or num_groups <= 0 or in_features % num_groups != 0:
        return False
    group_size = in_features // num_groups
    elem_bits = 32 if w.dtype == mx.uint32 else 8
    bits = (packed_cols * elem_bits) // in_features
    if bits not in (2, 3, 4, 5, 6, 8):
        return False
    mode = "affine" if f"{path}.biases" in weights else "mxfp4"
    return {"group_size": group_size, "bits": bits, "mode": mode}


def _merge_linears(weights: dict[str, Any], parts: list[str], *, target: str) -> None:
    for name in ("weight", "scales", "biases"):
        keys = [f"{p}.{name}" for p in parts]
        if all(k in weights for k in keys):
            weights[f"{target}.{name}"] = mx.concatenate([weights.pop(k) for k in keys], axis=-2)


def _sanitize_common_mtp_weights(
    raw_weights: dict[str, Any],
    prefix: str,
    *,
    fold_norms: bool,
) -> dict[str, Any]:
    """Strip ``prefix`` and normalize common MoE/conv/norm layouts across all model families."""
    out: dict[str, Any] = {}
    for k, v in raw_weights.items():
        if not k.startswith(prefix):
            continue
        nk = k[len(prefix) :]
        if nk.endswith("mlp.experts.gate_up_proj"):
            base = nk[: -len("experts.gate_up_proj")]
            mid = v.shape[-2] // 2
            out[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
            out[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
            continue
        if nk.endswith("mlp.experts.down_proj"):
            base = nk[: -len("experts.down_proj")]
            out[base + "switch_mlp.down_proj.weight"] = v
            continue
        if nk.endswith("conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
            v = v.transpose(0, 2, 1)
        if fold_norms and nk.endswith(_ZERO_CENTERED_NORM_SUFFIXES):
            v = 1.0 + v
        out[nk] = v

    # Fuse Hyper-Connection block_inject_weight into input_mix_weight_down when present
    for k in [k for k in out if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        down = p + "input_mix_weight_down"
        _merge_linears(out, [down, p + "block_inject_weight"], target=down)

    return out


def _apply_quantization_and_load(
    module: Any,
    weights: dict[str, Any],
    model_config: dict[str, Any],
    raw_prefix: str,
    *,
    extra_key_aliases: dict[str, str] | None = None,
) -> None:
    """Apply exact per-module quantization matching config + tensor shapes, then strict-load."""
    q_cfg = model_config.get("quantization")
    aliases = extra_key_aliases or {}
    if isinstance(q_cfg, dict) or any(k.endswith(".scales") for k in weights):
        q_dict = q_cfg if isinstance(q_cfg, dict) else {}

        def class_predicate(p: str, m: Any, w_map: dict[str, Any] = weights) -> Any:
            if not hasattr(m, "to_quantized") or f"{p}.scales" not in w_map:
                return False
            # Prefer exact shape-inferred quantization; fall back to config.json lookup
            inferred = _infer_quant_config(p, m, w_map)
            if inferred:
                return inferred
            orig_p = aliases.get(p, p)
            for cand in (f"{raw_prefix}{orig_p}", f"{raw_prefix}{p}", orig_p, p):
                if cand in q_dict and isinstance(q_dict[cand], dict):
                    return q_dict[cand]
            return False

        nn.quantize(
            module,
            group_size=int(q_dict.get("group_size", 64)),
            bits=int(q_dict.get("bits", 4)),
            mode=str(q_dict.get("mode", "affine")),
            class_predicate=class_predicate,
        )

    module.load_weights(list(weights.items()), strict=True)
    mx.eval(module.parameters())
    mx.clear_cache()
    module.eval()


def _get_target_text_args(target_model: Any) -> Any:
    args = getattr(target_model, "args", None)
    if args is None:
        lm = getattr(target_model, "language_model", None)
        args = getattr(lm, "args", None) if lm is not None else None
    if args is not None and hasattr(args, "text"):
        return args.text
    if args is not None and hasattr(args, "text_config"):
        return args.text_config
    return args


def _find_donor_decoder_layer(inner_model: Any, prefer_full_attention: bool = True) -> Any:
    """Locate a donor DecoderLayer on ``inner_model`` so MTP dynamically reuses its exact class."""
    layers = getattr(inner_model, "layers", None) or []
    if not layers:
        raise ValueError("Target model exposes no decoder layers for standalone MTP instantiation")
    if prefer_full_attention:
        for layer in layers:
            if getattr(layer, "layer_type", None) == "full_attention" or hasattr(layer, "self_attn"):
                return layer
    return layers[-1]


def _instantiate_donor_layer(donor_cls: type, layer_args: Any, layer_idx: int) -> Any:
    """Instantiate any ``mlx-lm`` DecoderLayer class regardless of `(args)` vs `(args, layer_idx)` signature."""
    sig = inspect.signature(donor_cls.__init__)
    params = list(sig.parameters.values())[1:]  # skip self
    if any(p.name == "layer_idx" for p in params):
        return donor_cls(layer_args, layer_idx=layer_idx)
    if len(params) >= 2 and params[1].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        return donor_cls(layer_args, layer_idx)
    return donor_cls(layer_args)


def _make_layer_cache(layer: Any, target_model: Any) -> Any:
    """Create the exact KV/CacheList container expected by ``layer``."""
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

    if getattr(layer, "layer_type", None) == "linear_attention":
        return ArraysCache(2)
    # If the attention layer uses a secondary indexer cache (e.g. QSAIndexer), pair 2 KVCaches in a CacheList
    self_attn = getattr(layer, "self_attn", None)
    if self_attn is not None and hasattr(self_attn, "indexer"):
        return CacheList(KVCache(), KVCache())
    return KVCache()


# ---------------------------------------------------------------------------
# Paradigm 1: Standard Single-Stream Concat MTP (DeepSeek / Qwen3.5 / GLM / MiMo)
# ---------------------------------------------------------------------------


class StandardConcatMTPHead(_NNModule):
    """Generic single-stream MoE MTP head: ``eh_proj(concat(enorm(e), hnorm(h))) -> DecoderLayer(s)``."""

    wants_raw_hyper_hidden: bool = False

    def __init__(
        self,
        *,
        hidden_size: int,
        rms_norm_eps: float,
        donor_layer_cls: type,
        layer_args: Any,
        num_layers: int = 1,
        has_output_norm: bool = True,
        norm_cls: type | None = None,
        concat_order: str = "eh",  # "eh" = [enorm(e), hnorm(h)] (DeepSeek/Qwen3.5/GLM)
    ) -> None:
        super().__init__()
        self.d = int(hidden_size)
        self.concat_order = concat_order
        n_cls = norm_cls or nn.RMSNorm
        self.enorm = n_cls(self.d, eps=rms_norm_eps)
        self.hnorm = n_cls(self.d, eps=rms_norm_eps)
        self.eh_proj = nn.Linear(self.d * 2, self.d, bias=False)
        self.layers = [
            _instantiate_donor_layer(donor_layer_cls, layer_args, i) for i in range(num_layers)
        ]
        self.norm = n_cls(self.d, eps=rms_norm_eps) if has_output_norm else None

    def make_cache(self) -> list[Any]:
        return [_make_layer_cache(layer, None) for layer in self.layers]

    def __call__(
        self,
        hidden_states: mx.array,
        token_embeddings: mx.array,
        cache: list[Any] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Forward pass returning ``(next_hidden [B, S, d], output_hidden [B, S, d])``."""
        from mlx_lm.layers.attention import create_attention_mask

        e = self.enorm(token_embeddings)
        h_n = self.hnorm(hidden_states)
        fused_in = mx.concatenate([e, h_n], axis=-1) if self.concat_order == "eh" else mx.concatenate([h_n, e], axis=-1)
        h = self.eh_proj(fused_in)

        if cache is None:
            cache = [None] * len(self.layers)
        first_c = cache[0] if cache else None
        attn_c = first_c[0] if (first_c is not None and type(first_c).__name__ == "CacheList") else first_c
        mask = create_attention_mask(h, cache=attn_c)

        for layer, c in zip(self.layers, cache, strict=True):
            try:
                h = layer(h, mask=mask, cache=c)
            except TypeError:
                h = layer(h, mask, c)

        out = self.norm(h) if self.norm is not None else h
        return h, out


# ---------------------------------------------------------------------------
# Paradigm 2: Hyper-Connection Multi-Stream MTP (Qwen4 & future HC MoEs)
# ---------------------------------------------------------------------------


class HyperConnectionMTPHead(_NNModule):
    """Generic multi-stream Hyper-Connection MoE MTP head (dynamically reuses target's DecoderLayer & Mixer)."""

    wants_raw_hyper_hidden: bool = True

    def __init__(
        self,
        *,
        text_args: Any,
        donor_layer_cls: type,
        mixer_cls: type,
        hc_norm_cls: type,
        mtp_cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        cfg = mtp_cfg or {}
        self.hc = int(text_args.hc_count)
        self.d = int(text_args.hidden_size)
        hc_dim = self.hc * self.d

        self.pre_fc_norm_embedding = hc_norm_cls(self.d, eps=text_args.rms_norm_eps)
        self.pre_fc_norm_hidden = hc_norm_cls(hc_dim, group_size=self.d, eps=text_args.rms_norm_eps)
        self.fc_embedding = nn.Linear(self.d, self.d, bias=False)
        self.fc_hidden = nn.Linear(self.d, self.d, bias=False)

        raw_layer_types = list(cfg.get("layer_types") or ["full_attention"])
        num_layers = int(cfg.get("num_hidden_layers") or len(raw_layer_types))
        if len(raw_layer_types) < num_layers:
            raw_layer_types = raw_layer_types + ["full_attention"] * (num_layers - len(raw_layer_types))

        mtp_args = copy.copy(text_args)
        mtp_args.layer_types = raw_layer_types[:num_layers]
        mtp_args.num_hidden_layers = num_layers
        if hasattr(mtp_args, "ple_layer_ids"):
            mtp_args.ple_layer_ids = []
        if cfg.get("rope_theta") is not None and hasattr(mtp_args, "rope_theta"):
            mtp_args.rope_theta = float(cfg["rope_theta"])

        self.layers = [_instantiate_donor_layer(donor_layer_cls, mtp_args, i) for i in range(num_layers)]
        self.hyper_connection_mixer = mixer_cls(mtp_args, use_combine=False)
        self._first_attn = next(
            (i for i, layer in enumerate(self.layers) if getattr(layer, "layer_type", None) == "full_attention"),
            None,
        )
        self._first_linear = next(
            (i for i, layer in enumerate(self.layers) if getattr(layer, "layer_type", None) == "linear_attention"),
            None,
        )

    def make_cache(self) -> list[Any]:
        return [_make_layer_cache(layer, None) for layer in self.layers]

    def __call__(
        self,
        hidden_states: mx.array,
        token_embeddings: mx.array,
        cache: list[Any] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Forward pass returning ``(next_raw_hyper_hidden [B, S, hc*d], mixed_hidden [B, S, d])``."""
        from mlx_lm.layers.attention import create_attention_mask
        from mlx_lm.layers.recurrent import create_ssm_mask

        B, S, _ = token_embeddings.shape
        norm_e = self.pre_fc_norm_embedding(token_embeddings)
        proj_e = self.fc_embedding(norm_e)

        norm_h = self.pre_fc_norm_hidden(hidden_states)
        proj_h = self.fc_hidden(norm_h.reshape(B, S, self.hc, self.d))
        h = (proj_h + proj_e[:, :, None, :]).reshape(B, S, self.hc * self.d)

        if cache is None:
            cache = [None] * len(self.layers)

        mask = None
        if self._first_attn is not None:
            attn_c = cache[self._first_attn]
            mask = create_attention_mask(h, cache=attn_c[0] if attn_c is not None else None)
        conv_mask = None
        if self._first_linear is not None:
            conv_mask = create_ssm_mask(h, cache=cache[self._first_linear])

        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=None)

        mixed = self.hyper_connection_mixer(h)
        return h, mixed


# ---------------------------------------------------------------------------
# Unified Registry Entry Point
# ---------------------------------------------------------------------------


def _canonicalize_standard_concat_keys(
    weights: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Map DeepSeek / Qwen3.5 / GLM / MiMo MTP key conventions into ``StandardConcatMTPHead``."""
    canonical: dict[str, Any] = {}
    aliases: dict[str, str] = {}
    layer_sub_prefixes = (
        "self_attn.",
        "mlp.",
        "input_layernorm.",
        "post_attention_layernorm.",
        "linear_attn.",
    )
    for k, v in weights.items():
        # Drop duplicated embed_tokens / lm_head tensors (we always share the target model's tables!)
        if k.startswith(("embed_tokens.", "shared_head.head.", "lm_head.")):
            continue
        nk = k
        if nk.startswith("pre_fc_norm_embedding."):
            nk = "enorm." + nk[len("pre_fc_norm_embedding.") :]
        elif nk.startswith("pre_fc_norm_hidden."):
            nk = "hnorm." + nk[len("pre_fc_norm_hidden.") :]
        elif nk.startswith("fc."):
            nk = "eh_proj." + nk[len("fc.") :]
        elif nk.startswith("shared_head.norm."):
            nk = "norm." + nk[len("shared_head.norm.") :]
        elif nk.startswith("transformer_layer."):
            nk = "layers.0." + nk[len("transformer_layer.") :]
        elif nk.startswith("layer."):
            nk = "layers.0." + nk[len("layer.") :]
        elif nk.startswith(layer_sub_prefixes):
            nk = "layers.0." + nk
        canonical[nk] = v
        if nk != k:
            aliases[nk.rsplit(".", 1)[0]] = k.rsplit(".", 1)[0]
    return canonical, aliases


def load_standalone_mtp_heads(
    target_model: Any,
    model_dir: Path | str,
    model_config: dict[str, Any] | None = None,
    weight_map: dict[str, str] | None = None,
) -> list[Any]:
    """Model-agnostic loader returning standalone MTP head(s) for any supported MoE checkpoint."""
    if mx is None or nn is None:
        return []

    from localkvflash.backends.accelerators.dflash2 import _get_target_components

    root = Path(model_dir).expanduser().resolve()
    wm = _load_weight_map(root, weight_map)
    if not wm:
        return []

    inner, _, _ = _get_target_components(target_model)
    base_layers = getattr(inner, "layers", None) or []
    spec = detect_standalone_mtp_spec(root, weight_map=wm, base_num_layers=len(base_layers) or None)
    if spec is None:
        return []

    cfg = model_config or {}
    text_cfg = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    text_args = _get_target_text_args(target_model)
    if text_args is None:
        return []

    # Selectively load only the safetensors shards holding MTP tensors
    keys_by_file: dict[str, list[str]] = {}
    for k in spec.weight_keys:
        wf = wm.get(k)
        if wf:
            keys_by_file.setdefault(wf, []).append(k)
    if not keys_by_file:
        return []

    raw_weights: dict[str, Any] = {}
    for wf, ks in sorted(keys_by_file.items()):
        loaded = mx.load(str(root / wf))
        for k in ks:
            if k in loaded:
                raw_weights[k] = loaded[k]
        del loaded

    donor_layer = _find_donor_decoder_layer(inner, prefer_full_attention=True)
    donor_cls = type(donor_layer)
    heads: list[Any] = []

    try:
        if spec.paradigm == "q_only_assistant":
            # Q-only target-KV-sharing drafters (e.g. Gemma 4 assistant head) require
            # live KV-cache sharing from the target model port (or dedicated model.drafter).
            logger.info(
                "Detected built-in Q-only assistant/drafter weights (%s) in %s; "
                "using live target drafter module if exposed by model port.",
                spec.prefixes[0],
                root.name,
            )
            return []
        if spec.paradigm == "hyper_connection":
            mixer = getattr(inner, "hyper_connection_mixer", None)
            if mixer is None or not hasattr(mixer, "hc_norm"):
                return []
            mtp_cfg = text_cfg.get("mtp") if isinstance(text_cfg.get("mtp"), dict) else {}
            for pref in spec.prefixes:
                w = _sanitize_common_mtp_weights(
                    raw_weights, pref, fold_norms=spec.fold_zero_centered_norms
                )
                head = HyperConnectionMTPHead(
                    text_args=text_args,
                    donor_layer_cls=donor_cls,
                    mixer_cls=type(mixer),
                    hc_norm_cls=type(mixer.hc_norm),
                    mtp_cfg=mtp_cfg,
                )
                _apply_quantization_and_load(head, w, cfg, pref)
                w.clear()
                heads.append(head)
        else:
            mtp_cfg = text_cfg.get("mtp") if isinstance(text_cfg.get("mtp"), dict) else {}
            hidden_size = int(getattr(text_args, "hidden_size", text_cfg.get("hidden_size", 0)))
            rms_eps = float(getattr(text_args, "rms_norm_eps", text_cfg.get("rms_norm_eps", 1e-6)))
            norm_sample = getattr(inner, "norm", None)
            norm_cls = type(norm_sample) if norm_sample is not None else nn.RMSNorm

            for pref in spec.prefixes:
                w_raw = _sanitize_common_mtp_weights(
                    raw_weights, pref, fold_norms=spec.fold_zero_centered_norms
                )
                w, aliases = _canonicalize_standard_concat_keys(w_raw)
                layer_ids = {
                    int(m.group(1))
                    for k in w
                    for m in [re.match(r"^layers\.(\d+)\.", k)]
                    if m
                }
                num_layers = max(layer_ids) + 1 if layer_ids else 1
                layer_args = copy.copy(text_args)
                if hasattr(layer_args, "layer_types"):
                    lt = list(mtp_cfg.get("layer_types") or ["full_attention"] * num_layers)
                    layer_args.layer_types = lt[:num_layers]
                if hasattr(layer_args, "num_hidden_layers"):
                    layer_args.num_hidden_layers = num_layers

                head = StandardConcatMTPHead(
                    hidden_size=hidden_size,
                    rms_norm_eps=rms_eps,
                    donor_layer_cls=donor_cls,
                    layer_args=layer_args,
                    num_layers=num_layers,
                    has_output_norm=any(k.startswith("norm.") for k in w),
                    norm_cls=norm_cls,
                )
                _apply_quantization_and_load(head, w, cfg, pref, extra_key_aliases=aliases)
                w.clear()
                heads.append(head)
    finally:
        raw_weights.clear()

    if heads:
        logger.info(
            "Loaded %d standalone native MTP head(s) (paradigm=%s) from %s",
            len(heads),
            spec.paradigm,
            root.name,
        )
    return heads
