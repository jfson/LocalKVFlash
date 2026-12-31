"""Layer 3 open-source accelerator: DFlash 2 Block-Diffusion Speculative Decoder.

Implements the open-source DFlash 2 draft architecture (Apache-2.0, z-lab/dflash &
Inco AI DFlash 2) natively in MLX:
- Auto-detected from any draft directory whose ``config.json`` defines
  ``architectures: ["DFlash2DraftModel"]`` or ``dflash_config``.
- Zero hardcoding to a single model: reads ``target_layer_ids``, ``block_size``,
  ``mask_token_id``, ``conv_kernel_size``, ``conv_group_size``, ``selector_rank``,
  and ``selector_top_k`` directly from ``config.json``.
- Shares the target model's ``embed_tokens`` and ``lm_head`` (only ~791 MB VRAM).
- Supports BOTH pure-attention models (O(1) KVCache trim) AND hybrid recurrent
  models like Qwen4 (fast O(m) DeltaNet/PLE kernel state rollback without
  re-running MoE/Attention projections) — 100% lossless greedy equivalence.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:  # Non-Apple-Silicon platforms (Windows / Linux GGUF)
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

_NNModule = nn.Module if nn is not None else object

from localkvflash.backends.accelerators.engine import (
    Drafter,
    DraftProposal,
    SpeculativeEngine,
    detect_draft_precision,
)
from localkvflash.backends.accelerators.governor import SpeculationGovernor
from localkvflash.core.sampling import logits_to_probs_mx, probs_to_safe_logprobs_mx

logger = logging.getLogger(__name__)


def is_dflash_model_dir(path: str | Path) -> bool:
    """Return True for BOTH DFlash v1 (``DFlashDraftModel``) and DFlash 2 (``DFlash2DraftModel``)."""
    p = Path(path).expanduser()
    cfg_path = p / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        archs = cfg.get("architectures") or []
        return (
            "DFlash2DraftModel" in archs
            or "DFlashDraftModel" in archs
            or "dflash_config" in cfg
        )
    except Exception:
        return False


def is_dflash2_model_dir(path: str | Path) -> bool:
    return is_dflash_model_dir(path)


@dataclass
class DFlash2Config:
    hidden_size: int = 2048
    vocab_size: int = 248320
    num_hidden_layers: int = 5
    intermediate_size: int = 6144
    rms_norm_eps: float = 1e-6
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 1.0
    sliding_window: int | None = 2048
    block_size: int = 8
    target_layer_ids: list[int] = field(default_factory=lambda: [19, 23, 27, 31, 35])
    mask_token_id: int = 248077
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    output_multiplier: float = 1.0
    has_embed_tokens: bool = False
    is_v2: bool = True
    has_dynamic_conv: bool = True
    has_selector: bool = True
    use_qk_norm: bool = True
    quantization: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DFlash2Config":
        dc = data.get("dflash_config") or {}
        rope_params = data.get("rope_parameters") or data.get("rope_scaling") or {}
        archs = data.get("architectures") or []
        is_v2 = (
            "DFlash2DraftModel" in archs
            or "conv_kernel_size" in dc
            or "selector_rank" in dc
        )
        has_dynamic_conv = is_v2 and int(dc.get("conv_kernel_size", 2 if is_v2 else 0)) > 0
        has_selector = is_v2 and int(dc.get("selector_rank", 256 if is_v2 else 0)) > 0
        hidden_size = int(data.get("hidden_size", 2048))
        num_heads = int(data.get("num_attention_heads", 16))
        head_dim = int(data.get("head_dim") or (hidden_size // max(1, num_heads)))
        return cls(
            hidden_size=hidden_size,
            vocab_size=int(data.get("draft_vocab_size") or data.get("vocab_size", 248320)),
            num_hidden_layers=int(data.get("num_hidden_layers", 5)),
            intermediate_size=int(data.get("intermediate_size", 6144)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            num_attention_heads=num_heads,
            num_key_value_heads=int(data.get("num_key_value_heads", 2)),
            head_dim=head_dim,
            rope_theta=float(rope_params.get("rope_theta", data.get("rope_theta", 10_000_000.0))),
            partial_rotary_factor=float(
                rope_params.get("partial_rotary_factor", data.get("partial_rotary_factor", 1.0))
            ),
            sliding_window=data.get("sliding_window"),
            block_size=int(dc.get("block_size", data.get("block_size", 8))),
            target_layer_ids=[int(i) for i in (dc.get("target_layer_ids") or [19, 23, 27, 31, 35])],
            mask_token_id=int(dc.get("mask_token_id", data.get("mask_token_id", 248077))),
            conv_kernel_size=int(dc.get("conv_kernel_size", 2)),
            conv_group_size=int(dc.get("conv_group_size", 16)),
            selector_rank=int(dc.get("selector_rank", 256)),
            selector_top_k=int(dc.get("selector_top_k", 16)),
            output_multiplier=float(dc.get("output_multiplier", 1.0)),
            has_embed_tokens=bool(data.get("has_embed_tokens", False)),
            is_v2=is_v2,
            has_dynamic_conv=has_dynamic_conv,
            has_selector=has_selector,
            use_qk_norm=bool(data.get("qk_norm", True)),
            quantization=data.get("quantization") if isinstance(data.get("quantization"), dict) else None,
        )


class GroupedDynamicCausalConv(_NNModule):
    """DFlash 2 two-stage grouped dynamic causal depthwise convolution.

    ``base_kernel`` has shape ``[2, K, H]`` (stage 0 = prepare/pre-sublayer,
    stage 1 = finish/post-sublayer; tap 0 = current position t, tap 1 = t-1).
    ``kernel_projection`` maps ``[B, L, H] -> [B, L, 2 * K * (H // G)]``.
    """

    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = mx.zeros((2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * self.num_groups, bias=False)

    def _apply_conv(self, x: mx.array, base: mx.array, delta_groups: mx.array) -> mx.array:
        # x: [B, L, H], base: [K, H], delta_groups: [B, L, K, num_groups]
        B, L, H = x.shape
        K = self.kernel_size
        # Expand group deltas to channels: [B, L, K, num_groups, group_size] -> [B, L, K, H]
        delta = mx.broadcast_to(
            delta_groups[..., None], (B, L, K, self.num_groups, self.group_size)
        ).reshape(B, L, K, H)
        weights = base[None, None, :, :] + delta  # [B, L, K, H]

        # Tap 0 is current token x[t]; tap d is x[t-d] (zero-padded for t-d < 0)
        out = weights[:, :, 0, :] * x
        for d in range(1, K):
            if L > d:
                zeros = mx.zeros((B, d, H), dtype=x.dtype)
                shifted = mx.concatenate([zeros, x[:, :-d, :]], axis=1)
                out = out + weights[:, :, d, :] * shifted
        return out

    def prepare(self, x: mx.array) -> tuple[mx.array, mx.array]:
        B, L, _ = x.shape
        proj = self.kernel_projection(x).reshape(B, L, 2, self.kernel_size, self.num_groups)
        delta_in = proj[:, :, 0, :, :]
        delta_out = proj[:, :, 1, :, :]
        y = self._apply_conv(x, self.base_kernel[0], delta_in)
        return y, delta_out

    def finish(self, x: mx.array, delta_out: mx.array) -> mx.array:
        return self._apply_conv(x, self.base_kernel[1], delta_out)


class DFlash2Attention(_NNModule):
    """DFlash 2 dual-context GQA attention with QK-norm, RoPE, and KV context cache."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.use_qk_norm = cfg.use_qk_norm
        if self.use_qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None
        rotary_dim = int(self.head_dim * cfg.partial_rotary_factor)
        self.rope = nn.RoPE(rotary_dim, traditional=False, base=cfg.rope_theta)

    def __call__(
        self,
        hidden_states: mx.array,
        target_hidden: mx.array | None,
        cache: Any | None = None,
    ) -> mx.array:
        B, L_noise, _ = hidden_states.shape

        # 1. Append any newly accepted target context into draft KV cache
        if target_hidden is not None and target_hidden.shape[1] > 0:
            L_ctx = target_hidden.shape[1]
            ctx_offset = cache.offset if cache is not None else 0
            k_ctx_raw = self.k_proj(target_hidden).reshape(B, L_ctx, self.num_kv_heads, self.head_dim)
            if self.k_norm is not None:
                k_ctx_raw = self.k_norm(k_ctx_raw)
            k_ctx = k_ctx_raw.transpose(0, 2, 1, 3)
            v_ctx = (
                self.v_proj(target_hidden)
                .reshape(B, L_ctx, self.num_kv_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            k_ctx = self.rope(k_ctx, offset=ctx_offset)
            if cache is not None:
                k_past, v_past = cache.update_and_fetch(k_ctx, v_ctx)
            else:
                k_past, v_past = k_ctx, v_ctx
        elif cache is not None and cache.offset > 0:
            if hasattr(cache, "keys_and_values"):
                k_past, v_past = cache.keys_and_values()
            else:
                k_past = cache.keys[..., : cache.offset, :]
                v_past = cache.values[..., : cache.offset, :]
        else:
            k_past, v_past = None, None

        noise_offset = cache.offset if cache is not None else 0

        # 2. Compute Q, K, V for the parallel draft block (non-causal within block)
        q_raw = self.q_proj(hidden_states).reshape(B, L_noise, self.num_heads, self.head_dim)
        if self.q_norm is not None:
            q_raw = self.q_norm(q_raw)
        q = q_raw.transpose(0, 2, 1, 3)
        k_noise_raw = self.k_proj(hidden_states).reshape(B, L_noise, self.num_kv_heads, self.head_dim)
        if self.k_norm is not None:
            k_noise_raw = self.k_norm(k_noise_raw)
        k_noise = k_noise_raw.transpose(0, 2, 1, 3)
        v_noise = (
            self.v_proj(hidden_states)
            .reshape(B, L_noise, self.num_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )

        q = self.rope(q, offset=noise_offset)
        k_noise = self.rope(k_noise, offset=noise_offset)

        if k_past is not None:
            k = mx.concatenate([k_past, k_noise], axis=2)
            v = mx.concatenate([v_past, v_noise], axis=2)
        else:
            k, v = k_noise, v_noise

        # Full non-causal attention over [past target context, current draft block]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
        out = out.transpose(0, 2, 1, 3).reshape(B, L_noise, -1)
        return self.o_proj(out)


class DFlash2MLP(_NNModule):
    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2DecoderLayer(_NNModule):
    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.has_dynamic_conv = cfg.has_dynamic_conv
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.has_dynamic_conv:
            self.attention_conv = GroupedDynamicCausalConv(
                cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size
            )
        else:
            self.attention_conv = None
        self.self_attn = DFlash2Attention(cfg)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.has_dynamic_conv:
            self.mlp_conv = GroupedDynamicCausalConv(
                cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size
            )
        else:
            self.mlp_conv = None
        self.mlp = DFlash2MLP(cfg)

    def __call__(
        self,
        x: mx.array,
        target_hidden: mx.array | None,
        cache: Any | None = None,
    ) -> mx.array:
        h = self.input_layernorm(x)
        if self.attention_conv is not None:
            h, delta_attn = self.attention_conv.prepare(h)
            h = self.self_attn(h, target_hidden, cache=cache)
            h = self.attention_conv.finish(h, delta_attn)
        else:
            h = self.self_attn(h, target_hidden, cache=cache)
        x = x + h

        h = self.post_attention_layernorm(x)
        if self.mlp_conv is not None:
            h, delta_mlp = self.mlp_conv.prepare(h)
            h = self.mlp(h)
            h = self.mlp_conv.finish(h, delta_mlp)
        else:
            h = self.mlp(h)
        return x + h


class DFlash2CandidateSelector(_NNModule):
    """Low-rank bilinear path selector over top-K unary draft candidates.

    ``Score_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>``
    """

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.rank = cfg.selector_rank
        self.top_k = cfg.selector_top_k
        self.hidden_projection = nn.Linear(cfg.hidden_size, cfg.selector_rank, bias=False)
        self.predecessor_codebook = mx.zeros((cfg.vocab_size, cfg.selector_rank))
        self.successor_codebook = mx.zeros((cfg.vocab_size, cfg.selector_rank))

    def select_path(
        self,
        *,
        anchor_token_id: int,
        unary_logits: mx.array,
        hidden_states: mx.array,
    ) -> list[int]:
        """Trace a coherent path of draft token IDs for positions ``1..block_size-1``.

        Parameters
        ----------
        anchor_token_id:
            The confirmed token at position 0 of the draft block.
        unary_logits:
            Shape ``[M, V]`` where ``M = block_size - 1`` (positions 1..block_size-1).
        hidden_states:
            Shape ``[M, H]`` draft hidden states at positions 1..block_size-1.
        """
        M = unary_logits.shape[0]
        if M == 0:
            return []
        K = min(self.top_k, unary_logits.shape[-1])

        # Gather top-K candidates per position using argpartition (O(V), fast on Metal).
        # Official DFlash 2 uses exact unscaled Score_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>.
        part_idx = mx.argpartition(-unary_logits, kth=K - 1, axis=-1)[:, :K]  # [M, K]
        top_scores = mx.take_along_axis(unary_logits, part_idx, axis=-1).astype(mx.float32)  # [M, K]

        # Project hidden states once: [M, R]
        h_proj = self.hidden_projection(hidden_states).astype(mx.float32)  # [M, R]
        succ_emb = self.successor_codebook[part_idx].astype(mx.float32)  # [M, K, R]

        # Zero-sync GPU greedy path walk matching official DFlash 2 CandidateSelector
        cur_tok = mx.array(anchor_token_id, dtype=mx.int32)
        selected: list[mx.array] = []
        for t in range(M):
            pred_emb = self.predecessor_codebook[cur_tok].astype(mx.float32)  # [R]
            gated = pred_emb * h_proj[t]  # [R]
            scores = top_scores[t] + mx.sum(succ_emb[t] * gated[None, :], axis=-1)  # [K]
            best_k = mx.argmax(scores)
            cur_tok = part_idx[t, best_k]
            selected.append(cur_tok)

        # Single GPU-CPU sync for the entire block of M draft tokens
        return [int(x) for x in mx.stack(selected, axis=0).tolist()]


class DFlash2DraftModel(_NNModule):
    """Unified open-source MLX DFlash v1 & DFlash 2 block-diffusion draft model."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.cfg = cfg
        n_target = len(cfg.target_layer_ids)
        self.fc = nn.Linear(cfg.hidden_size * n_target, cfg.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.layers = [DFlash2DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.candidate_selector = DFlash2CandidateSelector(cfg) if cfg.has_selector else None

    def make_cache(self) -> list[Any]:
        from mlx_lm.models.cache import KVCache, RotatingKVCache

        sw = self.cfg.sliding_window
        if isinstance(sw, int) and sw > 0:
            return [RotatingKVCache(max_size=sw, keep=0) for _ in self.layers]
        return [KVCache() for _ in self.layers]

    def project_target_hidden(self, target_hidden: mx.array | None) -> mx.array | None:
        if target_hidden is None or target_hidden.shape[1] == 0:
            return None
        return self.hidden_norm(self.fc(target_hidden))

    def __call__(
        self,
        noise_embeddings: mx.array,
        projected_target_hidden: mx.array | None,
        cache: list[Any],
    ) -> mx.array:
        h = noise_embeddings
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(h, projected_target_hidden, cache=c)
        out = self.norm(h)
        if self.cfg.output_multiplier != 1.0:
            out = out * self.cfg.output_multiplier
        return out


# ---------------------------------------------------------------------------
# Universal Target Hidden Extractor + Fast Hybrid Rollback (Attention + DeltaNet)
# ---------------------------------------------------------------------------

def _get_target_components(target_model: Any) -> tuple[Any, Any, Callable[[mx.array], mx.array]]:
    """Return ``(inner_model, embed_tokens, lm_head_fn)`` across ALL MLX LLM & VLM families.

    Recursively unwraps nested wrappers such as:
    - Standard LLM: ``Model -> .model -> (embed_tokens, layers)``
    - VLM (LLaVA/Qwen-VL): ``Model -> .language_model -> .model -> (embed_tokens, layers)``
    - Gemma 4 VLM: ``Model -> .model (Gemma4Model) -> .language_model (Gemma4TextModel) -> (embed_tokens, layers)``
    """
    cur = target_model
    lm_head_fn: Callable[[mx.array], mx.array] | None = None
    visited: set[int] = set()

    for _ in range(5):
        if cur is None or id(cur) in visited:
            break
        visited.add(id(cur))
        if lm_head_fn is None and hasattr(cur, "lm_head") and getattr(cur, "lm_head", None) is not None:
            lm_head_fn = cur.lm_head
        if hasattr(cur, "embed_tokens") and hasattr(cur, "layers"):
            embed = cur.embed_tokens
            if lm_head_fn is None:
                lm_head_fn = embed.as_linear
            return cur, embed, lm_head_fn
        # Prefer descending into `.language_model` first, then `.model`
        if hasattr(cur, "language_model") and getattr(cur, "language_model", None) is not None:
            cur = cur.language_model
        elif hasattr(cur, "model") and getattr(cur, "model", None) is not None:
            cur = cur.model
        else:
            break

    embed = getattr(cur, "embed_tokens", None)
    if lm_head_fn is None and embed is not None and hasattr(embed, "as_linear"):
        lm_head_fn = embed.as_linear
    return cur, embed, lm_head_fn  # type: ignore[return-value]


def _is_qwen4_hyper_model(inner: Any) -> bool:
    return hasattr(inner, "hc") and hasattr(inner, "hyper_connection_mixer")


def _collapse_hyper_stream(h: mx.array, inner: Any, mode: str = "mean") -> mx.array:
    """Project Qwen4 hyper-connection tensor ``[B, L, hc*D]`` to ``[B, L, D]``."""
    hc = int(inner.hc)
    B, L, C = h.shape
    D = C // hc
    if mode == "mixer":
        return inner.hyper_connection_mixer(h)
    if mode == "stream0":
        return h[..., :D]
    return h.reshape(B, L, hc, D).mean(axis=-2)


def _run_qwen4_layer_with_trace(
    layer: Any,
    h: mx.array,
    *,
    mask: Any,
    conv_mask: Any,
    cache: Any,
    ids: mx.array,
    capture_rollback: bool,
) -> tuple[mx.array, dict[str, Any] | None, mx.array]:
    """Run a single Qwen4 DecoderLayer, optionally recording lightweight rollback trace."""
    from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
    from mlx_lm.models.qwen4_exp.layers import _inject, _keep_last

    # Record pre-step ArraysCache slots directly (zero-copy immutable MLX array refs!)
    pre_ng = cache[3] if (cache is not None and layer.ple is not None) else None
    trace: dict[str, Any] = {"kind": "qwen4_linear", "pre_ng": pre_ng, "layer": layer, "cache": cache}

    if not capture_rollback or layer.layer_type == "full_attention":
        if layer.ple is not None:
            h = h + layer.ple(h, ids, cache, mask=conv_mask)
        x_attn, inject = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            x_out = layer.linear_attn(x_attn, conv_mask, cache)
        else:
            x_out = layer.self_attn(x_attn, mask, cache)
        h = _inject(h, x_out, inject)
        x_mlp, inject_mlp = layer.mlp_hyper_connection(h)
        h = _inject(h, layer.mlp(x_mlp), inject_mlp)
        return h, None, x_attn

    # 1. Optional PLE layer
    if layer.ple is not None:
        ple = layer.ple
        ids_eff = mx.where(conv_mask, ids, ple.ple_embedding.eos_token_id) if conv_mask is not None else ids
        emb = ple.ple_embedding(ids_eff, cache)
        key = ple.norm_key(ple.key_proj(emb))
        key = key.reshape(*key.shape[:-1], ple.hc, ple.d)
        value = ple.value_proj(emb)
        query = ple.norm_query(h)
        query = query.reshape(*query.shape[:-1], ple.hc, ple.d)
        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(ple.d)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = mx.sigmoid(gate) * value[..., None, :]
        gated = gated.reshape(*gated.shape[:-2], -1)
        if conv_mask is not None:
            gated = mx.where(conv_mask[..., None], gated, 0)
        normed_gated = ple.norm_conv(gated)
        # Save short_conv input for fast O(m) rollback
        n_ple = ple.short_conv_state_len
        ple_state = (
            cache[2]
            if (cache is not None and cache[2] is not None)
            else mx.zeros((normed_gated.shape[0], n_ple, normed_gated.shape[-1]), dtype=normed_gated.dtype)
        )
        ple_full = mx.concatenate([ple_state, normed_gated], axis=1)
        if cache is not None:
            cache[2] = _keep_last(ple_full, n=n_ple, lengths=cache.lengths)
        h = h + gated + nn.silu(ple.conv1d(ple_full))
        trace["ple_ids"] = ids_eff
        trace["ple_full"] = ple_full
        trace["ple_n"] = n_ple

    # 2. GatedDeltaNet linear attention (capture tiny [B, S, ...] tensors for fast rollback)
    x, inject = layer.attn_hyper_connection(h)
    gdn = layer.linear_attn
    B, S, _ = x.shape
    mixed_qkv = gdn.in_proj_qkv(x)
    z = gdn.in_proj_z(x).reshape(B, S, gdn.n_v, gdn.dv)
    b = gdn.in_proj_b(x)
    a = gdn.in_proj_a(x)

    conv_state = (
        cache[0]
        if (cache is not None and cache[0] is not None)
        else mx.zeros((B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=x.dtype)
    )
    if conv_mask is not None:
        mixed_qkv = mx.where(conv_mask[..., None], mixed_qkv, 0)
    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    n_keep = gdn.conv_kernel_size - 1
    if cache is not None:
        cache[0] = _keep_last(conv_input, n=n_keep, lengths=cache.lengths)
    conv_out = nn.silu(gdn.conv1d(conv_input))

    q, k, v = mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], axis=-1)
    q = q.reshape(B, S, gdn.n_k, gdn.dk)
    k = k.reshape(B, S, gdn.n_k, gdn.dk)
    v = v.reshape(B, S, gdn.n_v, gdn.dv)
    q, k = normalize_qk(q, k, inv_scale=gdn.dk**-0.5, eps=1e-6)

    pre_rec_state = cache[1] if cache is not None else None
    out, new_state = gated_delta_update(
        q,
        k,
        v,
        a=a,
        b=b,
        A_log=gdn.A_log,
        dt_bias=gdn.dt_bias,
        state=pre_rec_state,
        mask=conv_mask,
        use_kernel=True,
    )
    if cache is not None:
        cache[1] = new_state
        cache.advance(S)

    trace.update(
        {
            "gdn": gdn,
            "conv_input": conv_input,
            "n_keep": n_keep,
            "q": q,
            "k": k,
            "v": v,
            "a": a,
            "b": b,
            "pre_rec_state": pre_rec_state,
        }
    )

    x_out = gdn.out_proj(gdn.norm(out, gate=z).reshape(B, S, -1))
    h = _inject(h, x_out, inject)

    # 3. MoE MLP
    x_mlp, inject_mlp = layer.mlp_hyper_connection(h)
    h = _inject(h, layer.mlp(x_mlp), inject_mlp)
    return h, trace, x


def _rollback_qwen4_traces(traces: list[dict[str, Any]], accepted: int, block_len: int) -> None:
    """Fast O(accepted) exact rollback for Qwen4 DeltaNet + PLE ArraysCaches.

    Skips all MoE/MLP/QKV projections — replays only the tiny recurrent kernel!
    """
    from mlx_lm.layers.recurrent import gated_delta_update

    if accepted >= block_len:
        return
    for tr in traces:
        cache = tr["cache"]
        if cache is None:
            continue
        gdn = tr["gdn"]
        n_keep = tr["n_keep"]
        # 1. Exact conv_state after `accepted` tokens: slice conv_input[:, accepted : accepted + n_keep]
        conv_input = tr["conv_input"]
        cache[0] = mx.contiguous(conv_input[:, accepted : accepted + n_keep, :])

        # 2. Exact recurrent state after `accepted` tokens via 1 tiny Metal kernel call
        if accepted > 0:
            _, rec_state = gated_delta_update(
                tr["q"][:, :accepted],
                tr["k"][:, :accepted],
                tr["v"][:, :accepted],
                a=tr["a"][:, :accepted],
                b=tr["b"][:, :accepted],
                A_log=gdn.A_log,
                dt_bias=gdn.dt_bias,
                state=tr["pre_rec_state"],
                mask=None,
                use_kernel=True,
            )
            cache[1] = rec_state
        else:
            cache[1] = tr["pre_rec_state"]

        # 3. Exact PLE short_conv + n-gram context rollback if present
        if "ple_full" in tr:
            n_ple = tr["ple_n"]
            ple_full = tr["ple_full"]
            cache[2] = mx.contiguous(ple_full[:, accepted : accepted + n_ple, :])
            # N-gram tail state (slot 3 holds token ^ eos)
            pre_ng = tr["pre_ng"]
            ids_acc = tr["ple_ids"][:, :accepted]
            ple_emb = tr["layer"].ple.ple_embedding
            ng_len = ple_emb.ngram_size - 1
            eos = ple_emb.eos_token_id
            if pre_ng is not None:
                prev = pre_ng ^ eos
            else:
                prev = mx.full((ids_acc.shape[0], ng_len), eos, dtype=ids_acc.dtype)
            if accepted > 0:
                full_ids = mx.concatenate([prev, ids_acc], axis=1)
                cache[3] = mx.contiguous(full_ids[:, -ng_len:]) ^ eos
            else:
                cache[3] = pre_ng


def _trim_attention_caches(cache: list[Any], trim_n: int) -> None:
    """Trim all attention KVCache / CacheList entries by ``trim_n`` tokens."""
    if trim_n <= 0:
        return
    for c in cache:
        if c is None:
            continue
        cls_name = type(c).__name__
        if cls_name == "CacheList" and hasattr(c, "caches"):
            for sub in c.caches:
                if hasattr(sub, "trim") and sub.is_trimmable():
                    sub.trim(trim_n)
        elif hasattr(c, "trim") and hasattr(c, "is_trimmable") and c.is_trimmable():
            c.trim(trim_n)


def forward_target_with_hidden(
    target_model: Any,
    ids: mx.array,
    cache: list[Any],
    target_layer_ids: list[int],
    *,
    capture_rollback: bool = False,
    hyper_collapse_mode: str = "next_attn_hc_in",
    layer_index_offset: int = 0,
) -> tuple[mx.array, mx.array, list[dict[str, Any]]]:
    """Run target model forward, collecting concatenated hidden states at ``target_layer_ids``.

    Delegates to ``governor.tap_target_layers`` so EVERY MLX model architecture
    (Gemma 4 VLM + embed_scale + logit_softcap + dual masks, Qwen3, Llama 3/4,
    DeepSeek, and Qwen4 hyper-connections) runs with 100% native fidelity.
    """
    from localkvflash.backends.accelerators.governor import tap_target_layers

    logits, captured, traces = tap_target_layers(
        target_model,
        ids,
        cache,
        target_layer_ids,
        capture_rollback=capture_rollback,
        hyper_collapse_mode=hyper_collapse_mode,
        layer_index_offset=layer_index_offset,
    )
    ordered = [captured[idx + layer_index_offset] for idx in target_layer_ids]
    concat_hidden = mx.concatenate(ordered, axis=-1)
    return logits, concat_hidden, traces


@dataclass
class _DFlash2Session:
    embed: Any
    lm_head_fn: Callable[[mx.array], mx.array]
    draft_cache: list[Any]
    pending_target_hidden: mx.array | None
    mask_suffix: mx.array
    draft_cache_stale: bool = False


class DFlash2Accelerator(Drafter):
    """Unified open-source DFlash v1 & DFlash 2 block-diffusion speculative plugin."""

    def __init__(
        self,
        draft_model: DFlash2DraftModel,
        draft_path: Path,
        cfg: DFlash2Config,
        *,
        block_size: int | None = None,
        hyper_collapse_mode: str = "next_attn_hc_in",
        layer_index_offset: int = 0,
        raw_cfg: dict[str, Any] | None = None,
    ) -> None:
        pinfo = detect_draft_precision(draft_path=draft_path, cfg=raw_cfg)
        super().__init__(
            name="dflash2" if cfg.is_v2 else "dflash",
            draft_precision=pinfo.precision,
            precision_warning=pinfo.warning,
        )
        self.draft_model = draft_model
        self.draft_path = draft_path
        self.cfg = cfg
        self.block_size = int(block_size or cfg.block_size)
        self.hyper_collapse_mode = hyper_collapse_mode
        self.layer_index_offset = layer_index_offset

    # Backward-compatible telemetry proxies
    @property
    def total_steps(self) -> int:
        return self.stats.steps

    @total_steps.setter
    def total_steps(self, val: int) -> None:
        self.stats.steps = int(val)

    @property
    def total_tokens_emitted(self) -> int:
        return self.stats.tokens_emitted

    @total_tokens_emitted.setter
    def total_tokens_emitted(self, val: int) -> None:
        self.stats.tokens_emitted = int(val)

    @property
    def total_draft_accepted(self) -> int:
        return self.stats.draft_accepted

    @total_draft_accepted.setter
    def total_draft_accepted(self, val: int) -> None:
        self.stats.draft_accepted = int(val)

    @classmethod
    def from_pretrained(
        cls,
        draft_path: str | Path,
        *,
        target_model: Any = None,
        block_size: int | None = None,
        hyper_collapse_mode: str = "next_attn_hc_in",
        layer_index_offset: int = 0,
    ) -> "DFlash2Accelerator":
        p = Path(draft_path).expanduser().resolve()
        raw_cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        cfg = DFlash2Config.from_dict(raw_cfg)

        weight_files = sorted(p.glob("*.safetensors"))
        if not weight_files:
            raise FileNotFoundError(f"No .safetensors weights found in {p}")
        raw_weights: dict[str, mx.array] = {}
        for wf in weight_files:
            raw_weights.update(mx.load(str(wf)))

        # Normalize HuggingFace `model.*` prefix if present (common in DFlash v1 checkpoints)
        weights: dict[str, mx.array] = {}
        for k, v in raw_weights.items():
            nk = k[len("model.") :] if k.startswith("model.") else k
            if nk.startswith("embed_tokens.") or nk.startswith("lm_head."):
                continue
            weights[nk] = v

        # Auto-reconcile v1 vs v2 sublayers directly from safetensors keys
        key_set = set(weights.keys())
        cfg.has_dynamic_conv = any(".attention_conv." in k for k in key_set)
        cfg.has_selector = any(k.startswith("candidate_selector.") for k in key_set)
        cfg.use_qk_norm = any(".q_norm." in k for k in key_set)
        cfg.is_v2 = cfg.has_dynamic_conv or cfg.has_selector

        model = DFlash2DraftModel(cfg)
        if cfg.quantization:
            q_bits = int(cfg.quantization.get("bits", 4))
            q_group = int(cfg.quantization.get("group_size", 64))
            nn.quantize(
                model,
                group_size=q_group,
                bits=q_bits,
                class_predicate=lambda path, m: hasattr(m, "to_quantized")
                and f"{path}.scales" in key_set,
            )

        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        pinfo = detect_draft_precision(draft_path=p, cfg=raw_cfg)
        if pinfo.warning:
            logger.warning("Draft precision warning (%s): %s", p.name, pinfo.warning)
        logger.info(
            "Loaded open-source %s from %s (precision=%s, layers=%d, block_size=%d, target_layers=%s)",
            "DFlash2DraftModel" if cfg.is_v2 else "DFlashDraftModel",
            p.name,
            pinfo.precision,
            cfg.num_hidden_layers,
            block_size or cfg.block_size,
            cfg.target_layer_ids,
        )
        return cls(
            model,
            p,
            cfg,
            block_size=block_size,
            hyper_collapse_mode=hyper_collapse_mode,
            layer_index_offset=layer_index_offset,
            raw_cfg=raw_cfg,
        )

    @property
    def mode(self) -> str:
        return "dflash2" if self.cfg.is_v2 else "dflash"

    def tap_layer_ids(self, target_model: Any) -> list[int]:
        return list(self.cfg.target_layer_ids)

    def tap_options(self) -> dict[str, Any]:
        return {
            "hyper_collapse_mode": self.hyper_collapse_mode,
            "layer_index_offset": self.layer_index_offset,
        }

    def can_accelerate(self, target_model: Any, target_cache: list[Any]) -> bool:
        from localkvflash.backends.accelerators.governor import is_cache_speculation_safe

        inner, _, _ = _get_target_components(target_model)
        if not hasattr(inner, "layers"):
            return False
        max_layer = max(self.cfg.target_layer_ids) + self.layer_index_offset
        if max_layer >= len(inner.layers):
            return False
        return is_cache_speculation_safe(target_model, target_cache)

    def make_governor(self) -> SpeculationGovernor:
        max_k = max(1, self.block_size - 1)
        min_k = min(3, max_k)
        return SpeculationGovernor(
            initial_draft_len=max_k,
            min_draft_len=min_k,
            max_draft_len=max_k,
            max_consecutive_misses=6,
            cooldown_tokens=32,
            max_cooldown_tokens=1024,
            min_throughput_ratio=0.96,
            throughput_window=5,
        )

    def _concat_captured(self, captured_hidden: dict[int, Any]) -> mx.array | None:
        if not captured_hidden:
            return None
        ordered = [captured_hidden[idx + self.layer_index_offset] for idx in self.cfg.target_layer_ids]
        return mx.concatenate(ordered, axis=-1)

    def begin_session(
        self,
        *,
        target_model: Any,
        target_cache: list[Any],
        prompt_tokens: Sequence[int],
        initial_hidden: Any,
        first_token: int,
    ) -> _DFlash2Session:
        _, embed, lm_head_fn = _get_target_components(target_model)
        if isinstance(initial_hidden, dict):
            init_h = self._concat_captured(initial_hidden)
        else:
            init_h = initial_hidden
        return _DFlash2Session(
            embed=embed,
            lm_head_fn=lm_head_fn,
            draft_cache=self.draft_model.make_cache(),
            pending_target_hidden=init_h,
            mask_suffix=mx.full((1, max(1, self.block_size - 1)), self.cfg.mask_token_id, dtype=mx.int32),
        )

    def propose(
        self,
        session: _DFlash2Session,
        *,
        anchor_token: int,
        max_k: int,
        temperature: float,
        top_p: float,
        top_k: int = 0,
        min_p: float = 0.0,
    ) -> DraftProposal:
        active_k = max(1, min(int(max_k), self.block_size - 1))
        anchor_arr = mx.array([[anchor_token]], dtype=mx.int32)
        noise_ids = mx.concatenate([anchor_arr, session.mask_suffix], axis=1)  # [1, B_blk]
        noise_emb = session.embed(noise_ids)

        proj_ctx = self.draft_model.project_target_hidden(session.pending_target_hidden)
        draft_h = self.draft_model(noise_emb, proj_ctx, session.draft_cache)  # [1, B_blk, H]

        # Slice to active_k BEFORE lm_head & selector so shrinking depth saves lm_head + selector + MoE verify!
        draft_h_tail = draft_h[0, 1 : 1 + active_k, :]  # [active_k, H]
        unary_logits = session.lm_head_fn(draft_h_tail)  # [active_k, V]

        if temperature > 0.0:
            # Sample from exact filtered draft distribution (matching target temp/top_p/top_k/min_p)
            # so engine executes 100% lossless vectorized Leviathan rejection sampling.
            draft_probs = logits_to_probs_mx(
                unary_logits,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
            )
            sampled_mx = mx.random.categorical(probs_to_safe_logprobs_mx(draft_probs))
            mx.eval(sampled_mx, draft_probs)
            draft_tokens = [int(x) for x in sampled_mx.tolist()]
            return DraftProposal(tokens=draft_tokens, draft_probs=draft_probs)

        if self.draft_model.candidate_selector is not None:
            draft_tokens = self.draft_model.candidate_selector.select_path(
                anchor_token_id=anchor_token,
                unary_logits=unary_logits,
                hidden_states=draft_h_tail,
            )
        else:
            draft_tokens = [int(x) for x in mx.argmax(unary_logits, axis=-1).tolist()]
        return DraftProposal(tokens=draft_tokens, draft_probs=None)

    def on_commit(
        self,
        session: _DFlash2Session,
        *,
        verify_ids: list[int],
        committed_len: int,
        bonus_token: int,
        captured_hidden: dict[int, Any],
    ) -> None:
        concat_h = self._concat_captured(captured_hidden)
        session.pending_target_hidden = concat_h[:, :committed_len, :] if concat_h is not None else None
        session.draft_cache_stale = False

    def on_fallback_step(
        self,
        session: _DFlash2Session,
        *,
        emitted_token: int,
        captured_hidden: dict[int, Any] | None = None,
        reanchored: bool = False,
    ) -> None:
        if captured_hidden:
            step_h = self._concat_captured(captured_hidden)
            if reanchored or session.draft_cache_stale:
                # Preserve existing prompt + accepted draft KV context (do NOT wipe!)
                # and anchor from the freshly tapped target hidden state.
                session.pending_target_hidden = step_h
                session.draft_cache_stale = False
            elif session.pending_target_hidden is not None and step_h is not None:
                session.pending_target_hidden = mx.concatenate(
                    [session.pending_target_hidden, step_h], axis=1
                )
            else:
                session.pending_target_hidden = step_h
        else:
            session.pending_target_hidden = None
            session.draft_cache_stale = True

    def decode_loop(
        self,
        *,
        target_model: Any,
        target_cache: list[Any],
        initial_hidden: Any,
        first_token: int,
        sample_fn: Callable[[mx.array], mx.array],
        max_tokens: int,
        eos_token_ids: set[int],
        temperature: float = 0.0,
        top_p: float = 0.95,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[int]:
        """Run lossless DFlash / DFlash 2 via the unified ``SpeculativeEngine``."""
        return SpeculativeEngine.run(
            self,
            target_model=target_model,
            target_cache=target_cache,
            prompt_tokens=(),
            initial_hidden=initial_hidden,
            first_token=first_token,
            sample_fn=sample_fn,
            max_tokens=max_tokens,
            eos_token_ids=eos_token_ids,
            temperature=temperature,
            top_p=top_p,
            cancel_event=cancel_event,
        )

    def status(self) -> dict[str, Any]:
        draft_label = self.draft_path.name
        if (
            self.draft_path.parent.name == "snapshots"
            and self.draft_path.parent.parent.name.startswith("models--")
        ):
            draft_label = self.draft_path.parent.parent.name[len("models--") :].replace("--", "/")
        return {
            **super().status(),
            "mode": self.mode,
            "draft_model": draft_label,
            "block_size": self.block_size,
            "target_layer_ids": self.cfg.target_layer_ids,
            **self.stats.to_telemetry(
                draft_precision=self.draft_precision,
                precision_warning=self.precision_warning,
                baseline_tps_est=self._last_baseline_tps,
            ),
        }
