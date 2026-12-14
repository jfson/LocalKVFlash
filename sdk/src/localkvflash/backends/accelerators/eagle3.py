"""Tier 3 open-source accelerator: EAGLE-3 Multi-Layer Feature Speculative Head.

Implements the open-source EAGLE-3 draft architecture natively in MLX:
- Auto-detected from any draft directory whose ``config.json`` has ``Eagle3`` /
  ``Eagle`` in ``architectures`` or ``eagle_config`` / ``eagle_aux_hidden_state_layer_ids``.
- Fuses early/mid/late target hidden states (``fc: 3*H -> H``), runs a 1-layer
  autoregressive draft decoder conditioned on ``[embed(tok), hidden]`` with shared
  KV cache, and optionally maps compact draft vocabularies via ``d2t``.
- Runs on the unified ``SpeculativeEngine`` with wall-clock ``SpeculationGovernor``,
  ``DraftPrecisionGuard`` metadata, exact rollback, and full quad-telemetry.
"""

from __future__ import annotations

import json
import logging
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

from localkvflash.backends.accelerators.dflash2 import _get_target_components
from localkvflash.backends.accelerators.engine import (
    Drafter,
    DraftProposal,
    SpeculativeEngine,
    detect_draft_precision,
)
from localkvflash.backends.accelerators.governor import (
    SpeculationGovernor,
    is_cache_speculation_safe,
)

logger = logging.getLogger(__name__)


def is_eagle3_model_dir(path: str | Path) -> bool:
    p = Path(path).expanduser()
    cfg_path = p / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        archs = [str(a).lower() for a in (cfg.get("architectures") or [])]
        return (
            any("eagle3" in a or "eagle" in a for a in archs)
            or "eagle_config" in cfg
            or "eagle_aux_hidden_state_layer_ids" in cfg
        )
    except Exception:
        return False


@dataclass
class Eagle3Config:
    hidden_size: int = 4096
    vocab_size: int = 128256
    draft_vocab_size: int = 32000
    intermediate_size: int = 14336
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500_000.0
    aux_layer_ids: list[int] = field(default_factory=lambda: [2, 16, 29])
    num_draft_tokens: int = 5
    has_draft_lm_head: bool = True
    has_d2t: bool = False
    quantization: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], target_num_layers: int = 32) -> "Eagle3Config":
        ec = data.get("eagle_config") or {}
        hidden_size = int(data.get("hidden_size", 4096))
        num_heads = int(data.get("num_attention_heads", 32))
        head_dim = int(data.get("head_dim") or (hidden_size // max(1, num_heads)))
        default_aux = [
            min(2, max(0, target_num_layers - 1)),
            max(0, target_num_layers // 2),
            max(0, target_num_layers - 3),
        ]
        aux_ids = (
            data.get("eagle_aux_hidden_state_layer_ids")
            or ec.get("aux_hidden_state_layer_ids")
            or ec.get("target_layer_ids")
            or default_aux
        )
        vocab = int(data.get("vocab_size", 128256))
        draft_vocab = int(data.get("draft_vocab_size") or vocab)
        return cls(
            hidden_size=hidden_size,
            vocab_size=vocab,
            draft_vocab_size=draft_vocab,
            intermediate_size=int(data.get("intermediate_size", hidden_size * 3)),
            num_attention_heads=num_heads,
            num_key_value_heads=int(data.get("num_key_value_heads", max(1, num_heads // 4))),
            head_dim=head_dim,
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-5)),
            rope_theta=float(data.get("rope_theta", 500_000.0)),
            aux_layer_ids=[int(i) for i in aux_ids],
            num_draft_tokens=int(ec.get("num_draft_tokens", data.get("num_draft_tokens", 5))),
            has_draft_lm_head=bool(draft_vocab != vocab or data.get("has_lm_head", True)),
            has_d2t=bool(draft_vocab != vocab),
            quantization=data.get("quantization") if isinstance(data.get("quantization"), dict) else None,
        )


class Eagle3Attention(_NNModule):
    """EAGLE-3 GQA attention receiving concatenated ``[embed, hidden]`` (2*H input)."""

    def __init__(self, cfg: Eagle3Config, input_dim: int) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(input_dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(input_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(input_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)

    def __call__(self, x: mx.array, cache: Any | None = None) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        mask = "causal" if L > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out)


class Eagle3MLP(_NNModule):
    def __init__(self, cfg: Eagle3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3MidLayer(_NNModule):
    def __init__(self, cfg: Eagle3Config, concat_input: bool = True) -> None:
        super().__init__()
        self.concat_input = concat_input
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.hidden_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        in_dim = cfg.hidden_size * 2 if concat_input else cfg.hidden_size
        self.self_attn = Eagle3Attention(cfg, input_dim=in_dim)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = Eagle3MLP(cfg)

    def __call__(self, emb: mx.array, hidden: mx.array, cache: Any | None = None) -> mx.array:
        e = self.input_layernorm(emb)
        h = self.hidden_norm(hidden)
        attn_in = mx.concatenate([e, h], axis=-1) if self.concat_input else (e + h)
        x = hidden + self.self_attn(attn_in, cache=cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Eagle3DraftModel(_NNModule):
    """Complete open-source MLX EAGLE-3 draft head."""

    def __init__(self, cfg: Eagle3Config, *, concat_input: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        n_aux = len(cfg.aux_layer_ids)
        self.fc = nn.Linear(cfg.hidden_size * n_aux, cfg.hidden_size, bias=False)
        self.midlayer = Eagle3MidLayer(cfg, concat_input=concat_input)
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = (
            nn.Linear(cfg.hidden_size, cfg.draft_vocab_size, bias=False)
            if cfg.has_draft_lm_head
            else None
        )
        self.d2t = mx.zeros((cfg.draft_vocab_size,), dtype=mx.int32) if cfg.has_d2t else None

    def make_cache(self) -> Any:
        from mlx_lm.models.cache import KVCache

        return KVCache()

    def fuse_aux_hidden(self, aux_concat: mx.array) -> mx.array:
        return self.fc(aux_concat)

    def step(
        self,
        emb: mx.array,
        hidden: mx.array,
        cache: Any,
        target_lm_head: Callable[[mx.array], mx.array],
    ) -> tuple[int, mx.array]:
        out_h = self.midlayer(emb, hidden, cache=cache)
        normed = self.norm(out_h)
        logits = self.lm_head(normed) if self.lm_head is not None else target_lm_head(normed)
        draft_idx = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        if self.d2t is not None and 0 <= draft_idx < self.d2t.shape[0]:
            target_tok = int((draft_idx + self.d2t[draft_idx]).item())
        else:
            target_tok = draft_idx
        return target_tok, out_h


@dataclass
class _Eagle3Session:
    embed: Any
    lm_head_fn: Callable[[mx.array], mx.array]
    draft_cache: Any
    cur_fused: Any
    draft_cache_stale: bool = False


class Eagle3Accelerator(Drafter):
    """Open-source EAGLE-3 multi-layer feature speculative decoding plugin."""

    def __init__(
        self,
        draft_model: Eagle3DraftModel,
        draft_path: Path,
        cfg: Eagle3Config,
        *,
        num_draft_tokens: int | None = None,
        raw_cfg: dict[str, Any] | None = None,
    ) -> None:
        pinfo = detect_draft_precision(draft_path=draft_path, cfg=raw_cfg)
        super().__init__(
            name="eagle3",
            draft_precision=pinfo.precision,
            precision_warning=pinfo.warning,
        )
        self.draft_model = draft_model
        self.draft_path = draft_path
        self.cfg = cfg
        self.num_draft_tokens = int(num_draft_tokens or cfg.num_draft_tokens)

    @classmethod
    def from_pretrained(
        cls,
        draft_path: str | Path,
        *,
        target_model: Any = None,
        num_draft_tokens: int | None = None,
    ) -> "Eagle3Accelerator":
        p = Path(draft_path).expanduser().resolve()
        raw_cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        target_layers = 32
        if target_model is not None:
            inner, _, _ = _get_target_components(target_model)
            if hasattr(inner, "layers"):
                target_layers = len(inner.layers)
        cfg = Eagle3Config.from_dict(raw_cfg, target_num_layers=target_layers)

        weight_files = sorted(p.glob("*.safetensors"))
        if not weight_files:
            raise FileNotFoundError(f"No .safetensors weights found in {p}")
        raw_weights: dict[str, mx.array] = {}
        for wf in weight_files:
            raw_weights.update(mx.load(str(wf)))

        weights: dict[str, mx.array] = {}
        for k, v in raw_weights.items():
            nk = k[len("model.") :] if k.startswith("model.") else k
            if nk.startswith("embed_tokens.") or nk == "t2d":
                continue
            weights[nk] = v

        key_set = set(weights.keys())
        cfg.has_draft_lm_head = any(k.startswith("lm_head.") for k in key_set)
        cfg.has_d2t = "d2t" in key_set
        q_w = weights.get("midlayer.self_attn.q_proj.weight")
        concat_input = True
        if q_w is not None and q_w.ndim == 2:
            concat_input = int(q_w.shape[1]) == cfg.hidden_size * 2

        model = Eagle3DraftModel(cfg, concat_input=concat_input)
        if cfg.quantization:
            nn.quantize(
                model,
                group_size=int(cfg.quantization.get("group_size", 64)),
                bits=int(cfg.quantization.get("bits", 4)),
                class_predicate=lambda path, m: hasattr(m, "to_quantized")
                and f"{path}.scales" in key_set,
            )

        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        pinfo = detect_draft_precision(draft_path=p, cfg=raw_cfg)
        if pinfo.warning:
            logger.warning("Draft precision warning (%s): %s", p.name, pinfo.warning)
        logger.info(
            "Loaded open-source Eagle3DraftModel from %s (precision=%s, aux_layers=%s, draft_k=%d)",
            p.name,
            pinfo.precision,
            cfg.aux_layer_ids,
            num_draft_tokens or cfg.num_draft_tokens,
        )
        return cls(model, p, cfg, num_draft_tokens=num_draft_tokens, raw_cfg=raw_cfg)

    @property
    def mode(self) -> str:
        return "eagle3"

    def tap_layer_ids(self, target_model: Any) -> list[int]:
        return list(self.cfg.aux_layer_ids)

    def can_accelerate(self, target_model: Any, target_cache: list[Any]) -> bool:
        inner, _, _ = _get_target_components(target_model)
        if not hasattr(inner, "layers"):
            return False
        if max(self.cfg.aux_layer_ids) >= len(inner.layers):
            return False
        return is_cache_speculation_safe(target_model, target_cache)

    def make_governor(self) -> SpeculationGovernor:
        return SpeculationGovernor(
            initial_draft_len=self.num_draft_tokens,
            min_draft_len=2,
            max_draft_len=max(self.num_draft_tokens + 3, 8),
            max_consecutive_misses=4,
            cooldown_tokens=16,
            max_cooldown_tokens=96,
            min_throughput_ratio=0.98,
            throughput_window=5,
        )

    def _concat_aux(self, captured_hidden: dict[int, Any]) -> mx.array:
        return mx.concatenate([captured_hidden[i] for i in self.cfg.aux_layer_ids], axis=-1)

    def begin_session(
        self,
        *,
        target_model: Any,
        target_cache: list[Any],
        prompt_tokens: Sequence[int],
        initial_hidden: Any,
        first_token: int,
    ) -> _Eagle3Session:
        _, embed, lm_head_fn = _get_target_components(target_model)
        aux_h = self._concat_aux(initial_hidden) if isinstance(initial_hidden, dict) else initial_hidden
        cur_fused = self.draft_model.fuse_aux_hidden(aux_h[:, -1:, :]) if aux_h is not None else None
        return _Eagle3Session(
            embed=embed,
            lm_head_fn=lm_head_fn,
            draft_cache=self.draft_model.make_cache(),
            cur_fused=cur_fused,
        )

    def propose(
        self,
        session: _Eagle3Session,
        *,
        anchor_token: int,
        max_k: int,
        temperature: float,
        top_p: float,
    ) -> DraftProposal:
        if session.cur_fused is None or max_k <= 0:
            return DraftProposal(tokens=[])
        pre_draft_offset = session.draft_cache.offset
        h_d = session.cur_fused
        t_d = anchor_token
        draft_tokens: list[int] = []
        for _ in range(int(max_k)):
            tok_emb = session.embed(mx.array([[t_d]], dtype=mx.int32))
            t_next, h_d = self.draft_model.step(tok_emb, h_d, session.draft_cache, session.lm_head_fn)
            draft_tokens.append(t_next)
            t_d = t_next
        if session.draft_cache.offset > pre_draft_offset:
            session.draft_cache.trim(session.draft_cache.offset - pre_draft_offset)
        return DraftProposal(tokens=draft_tokens, draft_probs=None)

    def on_commit(
        self,
        session: _Eagle3Session,
        *,
        verify_ids: list[int],
        committed_len: int,
        bonus_token: int,
        captured_hidden: dict[int, Any],
    ) -> None:
        aux_concat = self._concat_aux(captured_hidden)
        committed_fused = self.draft_model.fuse_aux_hidden(aux_concat[:, :committed_len, :])
        if committed_len > 1:
            commit_embs = session.embed(mx.array([verify_ids[: committed_len - 1]], dtype=mx.int32))
            _ = self.draft_model.midlayer(commit_embs, committed_fused[:, :-1, :], cache=session.draft_cache)
        session.cur_fused = committed_fused[:, -1:, :]
        session.draft_cache_stale = False

    def on_fallback_step(
        self,
        session: _Eagle3Session,
        *,
        emitted_token: int,
        captured_hidden: dict[int, Any] | None = None,
        reanchored: bool = False,
    ) -> None:
        if captured_hidden:
            aux_concat = self._concat_aux(captured_hidden)
            step_fused = self.draft_model.fuse_aux_hidden(aux_concat[:, -1:, :])
            if reanchored or session.draft_cache_stale:
                session.draft_cache = self.draft_model.make_cache()
                session.draft_cache_stale = False
            session.cur_fused = step_fused
        else:
            session.cur_fused = None
            session.draft_cache_stale = True

    def decode_loop(
        self,
        *,
        target_model: Any,
        target_cache: list[Any],
        initial_aux_hidden: Any,
        first_token: int,
        sample_fn: Callable[[mx.array], mx.array],
        max_tokens: int,
        eos_token_ids: set[int],
        temperature: float = 0.0,
        top_p: float = 0.95,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[int]:
        return SpeculativeEngine.run(
            self,
            target_model=target_model,
            target_cache=target_cache,
            prompt_tokens=(),
            initial_hidden=initial_aux_hidden,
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
            "aux_layer_ids": self.cfg.aux_layer_ids,
            **self.stats.to_telemetry(
                draft_precision=self.draft_precision,
                precision_warning=self.precision_warning,
                baseline_tps_est=self._last_baseline_tps,
            ),
        }
