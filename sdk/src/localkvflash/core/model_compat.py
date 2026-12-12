"""Universal open-source model compatibility matrix & runtime architecture introspection.

LocalKVFlash does not hardcode single-model inference hacks. Instead, it introspects the
runtime cache structure (`KVCache`, `QuantizedKVCache`, `RotatingKVCache`, `ChunkedKVCache`,
`ConcatenateKVCache`, `ArraysCache`, `CacheList`) and safetensors weight layout so every
Top-10 open-source LLM family (and all 127+ mlx-lm architectures) works out of the box.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from localkvflash.core.codecs import CodecRegistry


@dataclass(frozen=True)
class FamilySpec:
    family: str
    display_name: str
    model_types: tuple[str, ...]
    attention_pattern: str
    expected_caches: tuple[str, ...]
    supports_cold_table_offload: bool = False
    notes: str = ""


# Top-10+ Open-Source Model Families supported natively by LocalKVFlash
TOP10_MODEL_FAMILIES: tuple[FamilySpec, ...] = (
    FamilySpec(
        family="qwen",
        display_name="Qwen (2.5 / 3 / 3.5 / 4)",
        model_types=(
            "qwen2",
            "qwen2_moe",
            "qwen2_vl",
            "qwen3",
            "qwen3_moe",
            "qwen3_5",
            "qwen3_next",
            "qwen3_vl",
            "qwen4_moe",
            "qwen4_exp",
        ),
        attention_pattern="GQA / MoE / Hybrid Linear (GatedDeltaNet) + Full + QSA",
        expected_caches=("KVCache", "QuantizedKVCache", "ArraysCache", "CacheList"),
        supports_cold_table_offload=True,
        notes="Supports arbitrary Radix truncation on Qwen2.5/3, and Hybrid Semantic Checkpoints + PLE SSD offload on Qwen3.5/4.",
    ),
    FamilySpec(
        family="deepseek",
        display_name="DeepSeek (V2 / V3 / R1 / V3.2 / V4)",
        model_types=("deepseek", "deepseek_v2", "deepseek_v3", "deepseek_v32", "deepseek_v41"),
        attention_pattern="MLA (Multi-Head Latent Attention) + MoE / DSA Indexer",
        expected_caches=("KVCache", "QuantizedKVCache", "CacheList"),
        supports_cold_table_offload=True,
        notes="Compresses MLA latent KV natively; preserves DSA secondary indexer cache at full precision.",
    ),
    FamilySpec(
        family="llama",
        display_name="Llama (3 / 3.1 / 3.2 / 3.3 / 4)",
        model_types=("llama", "llama4", "llama4_text"),
        attention_pattern="GQA (Llama 3) / Chunked iRoPE Local-Global + MoE (Llama 4)",
        expected_caches=("KVCache", "QuantizedKVCache", "ChunkedKVCache"),
        notes="Dedicated ChunkedKVCodec preserves Llama 4 chunk_size & start_position losslessly.",
    ),
    FamilySpec(
        family="gemma",
        display_name="Gemma (2 / 3 / 3n / 4)",
        model_types=("gemma", "gemma2", "gemma3", "gemma3_text", "gemma3n", "gemma4", "gemma4_text"),
        attention_pattern="Hybrid Sliding Window (SWA) + Full Attention (+ PLE)",
        expected_caches=("RotatingKVCache", "KVCache", "QuantizedKVCache"),
        supports_cold_table_offload=True,
        notes="RotatingKVCodec + full-attention Radix blocks; auto-offloads giant per-layer PLE tables when present.",
    ),
    FamilySpec(
        family="mistral",
        display_name="Mistral / Mixtral / Ministral (3 / 4)",
        model_types=("mistral", "mistral3", "mistral4", "ministral3", "mixtral"),
        attention_pattern="GQA / Sliding Window (SWA) / MoE",
        expected_caches=("KVCache", "QuantizedKVCache", "RotatingKVCache"),
        notes="Full Radix prefix sharing on GQA models and Semantic Checkpoints on SWA variants.",
    ),
    FamilySpec(
        family="glm",
        display_name="GLM (4 / 4-MoE / 4.5 / Z1)",
        model_types=("glm", "glm4", "glm4_moe", "glm4_moe_lite", "glm_moe_dsa"),
        attention_pattern="GQA / MoE / DSA Hybrid",
        expected_caches=("KVCache", "QuantizedKVCache", "CacheList"),
        notes="Full 256-token Radix block sharing with native 8-bit KV quantization.",
    ),
    FamilySpec(
        family="phi",
        display_name="Phi (3 / 3.5 / 4 / Phi-MoE)",
        model_types=("phi", "phi3", "phi3small", "phimoe", "phixtral"),
        attention_pattern="Dense GQA / SWA / MoE",
        expected_caches=("KVCache", "QuantizedKVCache", "RotatingKVCache"),
        notes="Native GQA and SWA support with zero per-model configuration.",
    ),
    FamilySpec(
        family="minimax",
        display_name="MiniMax (M1 / M2 / M3 / Text-01)",
        model_types=("minimax", "minimax_m3_vl"),
        attention_pattern="Hybrid Lightning Linear Attention + Full Attention MoE",
        expected_caches=("ArraysCache", "KVCache", "CacheList"),
        notes="Semantic State Checkpoints preserve recurrent linear-attention states in exact precision.",
    ),
    FamilySpec(
        family="kimi",
        display_name="Kimi (K2 / K2.5 / K3 / Linear)",
        model_types=("kimi_k25", "kimi_k3", "kimi_linear", "kimi_vl"),
        attention_pattern="MLA / Hybrid Linear Attention + MoE",
        expected_caches=("KVCache", "ArraysCache", "QuantizedKVCache"),
        notes="Works seamlessly across MLA and Kimi-Linear hybrid recurrent architectures.",
    ),
    FamilySpec(
        family="ssm_hybrid_open",
        display_name="Open Hybrid & General Families (GPT-OSS / Jamba / Mamba2 / Falcon-H1 / Nemotron-H / InternLM / Cohere / OLMo / LongCat)",
        model_types=(
            "gpt_oss",
            "jamba",
            "mamba",
            "mamba2",
            "falcon_h1",
            "nemotron_h",
            "internlm2",
            "internlm3",
            "cohere",
            "cohere2",
            "olmo2",
            "olmo3",
            "olmo_hybrid",
            "ernie4_5",
            "ernie4_5_moe",
            "longcat_flash",
            "longcat_flash_ngram",
        ),
        attention_pattern="GQA / SWA / SSM (Mamba2) / Hybrid Attention",
        expected_caches=("KVCache", "RotatingKVCache", "ArraysCache", "CacheList"),
        supports_cold_table_offload=True,
        notes="Auto-detected via runtime cache tree introspection with GenericStateCodec universal fallback.",
    ),
)

_MODEL_TYPE_TO_FAMILY: dict[str, FamilySpec] = {
    mt: spec for spec in TOP10_MODEL_FAMILIES for mt in spec.model_types
}


@dataclass(frozen=True)
class ModelArchProfile:
    """Runtime-detected architecture & caching profile for any loaded model."""

    model_type: str
    family: str
    family_display: str
    is_vlm_wrapper: bool
    layer_count: int
    cache_breakdown: dict[str, int]
    supports_arbitrary_prefix_truncation: bool
    checkpoint_strategy: str  # "radix_only" | "hybrid_semantic"
    native_kv_quant_enabled: bool
    kv_group_size: int
    kv_bits: int
    cold_tables_offloaded_bytes: int = 0
    cold_table_names: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "family": self.family,
            "family_display": self.family_display,
            "is_vlm_wrapper": self.is_vlm_wrapper,
            "layer_count": self.layer_count,
            "cache_breakdown": dict(self.cache_breakdown),
            "supports_arbitrary_prefix_truncation": self.supports_arbitrary_prefix_truncation,
            "checkpoint_strategy": self.checkpoint_strategy,
            "native_kv_quant_enabled": self.native_kv_quant_enabled,
            "kv_group_size": self.kv_group_size,
            "kv_bits": self.kv_bits,
            "cold_tables_offloaded_bytes": self.cold_tables_offloaded_bytes,
            "cold_table_names": list(self.cold_table_names),
        }


def resolve_family_spec(model_type: str) -> Optional[FamilySpec]:
    mt = (model_type or "").lower().strip()
    if mt in _MODEL_TYPE_TO_FAMILY:
        return _MODEL_TYPE_TO_FAMILY[mt]
    for spec in TOP10_MODEL_FAMILIES:
        if any(mt.startswith(prefix) for prefix in spec.model_types):
            return spec
    return None


def resolve_safe_kv_group_size(model_config: dict[str, Any], preferred: int = 64) -> Optional[int]:
    """Determine a safe `QuantizedKVCache` group_size divisible into KV head/latent dim.

    Returns `None` if KV head dimension is incompatible with MLX quantization group sizes
    (32 / 64 / 128), causing the backend to fall back cleanly to lossless `KVCache`.
    """
    text_cfg = model_config.get("text_config", model_config)
    dims: list[int] = []

    for key in ("head_dim", "global_head_dim", "sliding_head_dim", "v_head_dim"):
        val = text_cfg.get(key)
        if isinstance(val, int) and val > 0:
            dims.append(val)

    # DeepSeek MLA latent dim = kv_lora_rank + qk_rope_head_dim
    kv_lora = text_cfg.get("kv_lora_rank")
    qk_rope = text_cfg.get("qk_rope_head_dim")
    if isinstance(kv_lora, int) and isinstance(qk_rope, int) and kv_lora > 0:
        dims.append(kv_lora + qk_rope)

    if not dims:
        hidden = text_cfg.get("hidden_size")
        heads = text_cfg.get("num_attention_heads")
        if isinstance(hidden, int) and isinstance(heads, int) and heads > 0 and hidden % heads == 0:
            dims.append(hidden // heads)

    if not dims:
        return preferred

    candidates = [preferred] + [g for g in (64, 32, 128) if g != preferred]
    for gs in candidates:
        if all(d >= gs and d % gs == 0 for d in dims):
            return gs
    return None


def inspect_model_architecture(
    model: Any,
    model_config: dict[str, Any],
    prompt_cache: Sequence[Any],
    codecs: CodecRegistry,
    native_kv_quant_enabled: bool,
    kv_group_size: int,
    kv_bits: int,
    cold_tables_offloaded_bytes: int = 0,
    cold_table_names: Sequence[str] = (),
) -> ModelArchProfile:
    """Introspect any loaded model & its live `prompt_cache` into a unified `ModelArchProfile`."""
    model_type = str(model_config.get("model_type", "unknown"))
    spec = resolve_family_spec(model_type)
    family = spec.family if spec else "generic_open"
    family_display = spec.display_name if spec else f"Open Model ({model_type})"

    is_vlm = hasattr(model, "language_model") or "text_config" in model_config

    counts: Counter[str] = Counter()
    for lc in prompt_cache:
        cname = type(lc).__name__
        if cname == "CacheList":
            sub_names = "+".join(type(s).__name__ for s in getattr(lc, "caches", []))
            counts[f"CacheList({sub_names})"] += 1
        else:
            counts[cname] += 1

    has_non_trunc = codecs.has_non_truncatable_layers(list(prompt_cache))

    return ModelArchProfile(
        model_type=model_type,
        family=family,
        family_display=family_display,
        is_vlm_wrapper=is_vlm,
        layer_count=len(prompt_cache),
        cache_breakdown=dict(counts),
        supports_arbitrary_prefix_truncation=not has_non_trunc,
        checkpoint_strategy="hybrid_semantic" if has_non_trunc else "radix_only",
        native_kv_quant_enabled=native_kv_quant_enabled,
        kv_group_size=kv_group_size,
        kv_bits=kv_bits,
        cold_tables_offloaded_bytes=cold_tables_offloaded_bytes,
        cold_table_names=tuple(cold_table_names),
    )
