"""Unified Speculative Execution Engine & Drafter Strategy Protocol.

Decouples HOW speculative decoding executes (pipelining, vectorized greedy &
lossless Leviathan rejection sampling, O(1) cache rollback, wall-clock cost-aware
circuit breaking, and quad-telemetry) from WHAT proposes draft tokens (DFlash2,
DFlash v1, Native MTP, EAGLE-3, Prompt Lookup).

Every MLX drafter implements the lean ``Drafter`` protocol and runs on this single
execution kernel, eliminating duplicated decode loops and guaranteeing:
- Zero per-token ``.item()`` GPU-CPU synchronization bubbles in verification;
- 100% lossless greedy equivalence (``temperature <= 0``) AND mathematically exact
  vectorized rejection sampling (``temperature > 0``);
- Strictly non-negative throughput via ``SpeculationGovernor`` wall-clock cost
  control + double-buffered ``mx.async_eval`` fallback;
- Uniform quad-telemetry (``draft_precision``, ``tokens_per_cycle``, ``accept_rate``,
  ``stage_ms``, ``effective_tps``, ``baseline_tps``, ``circuit_breaks``).
"""

from __future__ import annotations

import inspect
import json
import struct
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

try:
    import mlx.core as mx
except ImportError:  # Non-Apple-Silicon platforms (Windows / Linux GGUF)
    mx = None  # type: ignore[assignment]

from localkvflash.backends.accelerators.governor import (
    DEFAULT_THROUGHPUT_MEMORY,
    DrafterThroughputMemory,
    SpeculationGovernor,
    SpeculationStats,
    rollback_caches,
    snapshot_rotating_caches,
    tap_target_layers,
)
from localkvflash.core.kernel import BasePlugin
from localkvflash.core.sampling import logits_to_probs_mx, probs_to_safe_logprobs_mx


# ---------------------------------------------------------------------------
# Draft Precision Introspection (Zero Weight Loading — <1 ms Header Peek)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DraftPrecisionInfo:
    precision: str  # "bf16" | "fp16" | "fp32" | "q8" | "q4" | "q3" | "q2" | "native" | "zero_vram" | "unknown"
    bits: int       # 16, 8, 4, etc. (0 for zero_vram / unknown)
    is_quantized: bool
    warning: str = ""


def _peek_safetensors_primary_dtype(draft_dir: Path) -> str:
    """Read only the JSON header of the first safetensors shard (0 tensor bytes read)."""
    shards = sorted(draft_dir.glob("*.safetensors"))
    if not shards:
        return ""
    try:
        with open(shards[0], "rb") as f:
            hdr_len_bytes = f.read(8)
            if len(hdr_len_bytes) < 8:
                return ""
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            if hdr_len <= 0 or hdr_len > 32 * 1024 * 1024:
                return ""
            meta = json.loads(f.read(hdr_len).decode("utf-8"))
        dtypes: dict[str, int] = {}
        has_scales = False
        for k, v in meta.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            if k.endswith(".scales"):
                has_scales = True
            dt = str(v.get("dtype", "")).upper()
            if dt:
                dtypes[dt] = dtypes.get(dt, 0) + 1
        if has_scales and "U32" in dtypes:
            return "quantized"
        if not dtypes:
            return ""
        # Return most common float dtype
        for pref in ("BF16", "F16", "F32", "F8_E4M3", "U8", "I8"):
            if pref in dtypes:
                return pref
        return max(dtypes, key=lambda x: dtypes[x])
    except Exception:
        return ""


def detect_draft_precision(
    draft_path: Path | None = None,
    cfg: dict[str, Any] | None = None,
) -> DraftPrecisionInfo:
    """Classify an external draft model's precision without loading weights."""
    data = cfg
    if data is None and draft_path is not None:
        cfg_file = Path(draft_path) / "config.json"
        if cfg_file.is_file():
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                data = {}
    data = data or {}

    quant = data.get("quantization") or data.get("quantization_config")
    if isinstance(quant, dict) and quant.get("bits") is not None:
        bits = int(quant["bits"])
        prec = f"q{bits}"
        warn = (
            f"{bits}-bit quantized draft degrades acceptance and can slow down generation on "
            "high-entropy/story workloads; unquantized BF16/FP16 draft is strongly recommended."
            if bits <= 4
            else ""
        )
        return DraftPrecisionInfo(precision=prec, bits=bits, is_quantized=True, warning=warn)

    # Check folder name hints (e.g. "...-4bit", "...-Q4", "...-8bit") when config lacks quantization dict
    if draft_path is not None:
        low_name = draft_path.name.lower()
        if any(tok in low_name for tok in ("4bit", "4-bit", "q4_", "-q4", "fp4", "nvfp4", "mxfp4")):
            return DraftPrecisionInfo(
                precision="q4",
                bits=4,
                is_quantized=True,
                warning="4-bit quantized draft may collapse acceptance on prose/code; BF16 draft recommended.",
            )
        if any(tok in low_name for tok in ("8bit", "8-bit", "q8_", "-q8", "fp8")):
            return DraftPrecisionInfo(precision="q8", bits=8, is_quantized=True)

    # Peek safetensors header first for ground-truth weight dtype
    if draft_path is not None:
        st_dt = _peek_safetensors_primary_dtype(Path(draft_path))
        if st_dt == "quantized":
            return DraftPrecisionInfo(
                precision="q4",
                bits=4,
                is_quantized=True,
                warning="Quantized draft detected from safetensors scales; BF16 draft recommended.",
            )
        if st_dt == "BF16":
            return DraftPrecisionInfo(precision="bf16", bits=16, is_quantized=False)
        if st_dt == "F16":
            return DraftPrecisionInfo(precision="fp16", bits=16, is_quantized=False)
        if st_dt == "F32":
            return DraftPrecisionInfo(precision="fp32", bits=32, is_quantized=False)
        if st_dt in ("F8_E4M3", "U8", "I8"):
            return DraftPrecisionInfo(precision="q8", bits=8, is_quantized=True)

    raw_dt = str(data.get("torch_dtype") or data.get("dtype") or "").lower()
    if "bfloat16" in raw_dt or raw_dt == "bf16":
        return DraftPrecisionInfo(precision="bf16", bits=16, is_quantized=False)
    if "float16" in raw_dt or raw_dt == "fp16":
        return DraftPrecisionInfo(precision="fp16", bits=16, is_quantized=False)
    if "float32" in raw_dt or raw_dt == "fp32":
        return DraftPrecisionInfo(precision="fp32", bits=32, is_quantized=False)

    return DraftPrecisionInfo(precision="unknown", bits=0, is_quantized=False)


# ---------------------------------------------------------------------------
# Drafter Strategy Protocol
# ---------------------------------------------------------------------------

@dataclass
class DraftProposal:
    """Candidate draft sequence returned by ``Drafter.propose()``."""

    tokens: list[int]
    # Optional per-position draft probability distributions [K, V] (float32) for
    # exact Leviathan rejection sampling when temperature > 0.
    draft_probs: Any | None = None
    propose_seconds: float = 0.0


class Drafter(BasePlugin, ABC):
    """Lean strategy interface for all MLX speculative drafters.

    Subclasses ONLY implement proposal generation & state updates — NEVER a
    custom decode loop. Execution, pipelining, lossless sampling/verification,
    rollback, cost-aware circuit breaking, and quad-telemetry are owned centrally
    by ``SpeculativeEngine``.
    """

    def __init__(self, *, name: str, draft_precision: str = "zero_vram", precision_warning: str = "") -> None:
        super().__init__(name=name, kind="accelerator")
        self.draft_precision: str = draft_precision
        self.precision_warning: str = precision_warning
        self.stats = SpeculationStats()
        self._last_baseline_tps: float = 0.0

    @property
    @abstractmethod
    def mode(self) -> str:
        """Canonical accelerator mode identifier."""

    @property
    def calibrate_baseline(self) -> bool:
        """If True, engine runs 2 real vanilla async_eval tokens first to calibrate wall-clock baseline."""
        return True

    def reset_stats(self) -> None:
        self.stats.reset()
        self._last_baseline_tps = 0.0

    def tap_layer_ids(self, target_model: Any) -> list[int]:
        """Target layer indices whose hidden states must be captured during prefill & verify."""
        return []

    def tap_options(self) -> dict[str, Any]:
        """Optional kwargs forwarded to ``tap_target_layers`` (e.g. hyper_collapse_mode)."""
        return {}

    @abstractmethod
    def can_accelerate(self, target_model: Any, target_cache: list[Any]) -> bool:
        """Return True if this drafter can safely run lossless speculation on ``target_model``."""

    @abstractmethod
    def make_governor(self) -> SpeculationGovernor:
        """Create a fresh per-turn ``SpeculationGovernor`` tuned for this drafter."""

    @abstractmethod
    def begin_session(
        self,
        *,
        target_model: Any,
        target_cache: list[Any],
        prompt_tokens: Sequence[int],
        initial_hidden: Any,
        first_token: int,
    ) -> Any:
        """Initialize per-generation drafter state (e.g. draft KV cache, N-gram table)."""

    @abstractmethod
    def propose(
        self,
        session: Any,
        *,
        anchor_token: int,
        max_k: int,
        temperature: float,
        top_p: float,
    ) -> DraftProposal:
        """Propose up to ``max_k`` draft tokens following ``anchor_token``."""

    @abstractmethod
    def on_commit(
        self,
        session: Any,
        *,
        verify_ids: list[int],
        committed_len: int,
        bonus_token: int,
        captured_hidden: dict[int, Any],
    ) -> None:
        """Update drafter state with the committed verified prefix & target hidden states."""

    def on_fallback_step(
        self,
        session: Any,
        *,
        emitted_token: int,
        captured_hidden: dict[int, Any] | None = None,
        reanchored: bool = False,
    ) -> None:
        """Keep drafter synchronized during single-token vanilla / cooldown fallback steps."""


# ---------------------------------------------------------------------------
# Vectorized Lossless Verification & Sampling (Zero Per-Position .item() Syncs)
# ---------------------------------------------------------------------------

def _apply_top_p_probs(
    logits: Any,
    temperature: float,
    top_p: float,
    top_k: int = 0,
    min_p: float = 0.0,
) -> Any:
    """Delegate to single-source-of-truth ``core.sampling.logits_to_probs_mx``."""
    return logits_to_probs_mx(
        logits,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
    )


def verify_and_accept_block(
    *,
    target_logits: Any,
    draft_tokens: list[int],
    temperature: float,
    top_p: float,
    top_k: int = 0,
    min_p: float = 0.0,
    draft_probs: Any | None = None,
) -> tuple[int, int]:
    """Verify ``draft_tokens`` against ``target_logits`` (shape ``[1, block_len, V]``).

    Returns ``(accepted_draft_count, bonus_or_correction_token)``.

    - ``temperature <= 0.0``: 100% greedy bit-exact via ONE ``mx.argmax().tolist()``.
    - ``temperature > 0.0`` + ``draft_probs``: mathematically exact vectorized
      Leviathan rejection sampling (``u < min(1, p_target(d) / p_draft(d))`` with
      exact residual resampling ``norm(max(0, p_target - p_draft))`` on rejection
      and strict ``-1e9`` zero masking).
    - ``temperature > 0.0`` without ``draft_probs``: single batched vectorized
      categorical sample across all ``block_len`` positions (ONE ``.tolist()``).
    """
    n_draft = len(draft_tokens)
    logits_2d = target_logits[0]  # [block_len, V]

    if temperature <= 0.0:
        preds = mx.argmax(logits_2d, axis=-1).tolist()
        accepted = 0
        for i in range(n_draft):
            if int(preds[i]) == draft_tokens[i]:
                accepted += 1
            else:
                break
        return accepted, int(preds[accepted])

    # Non-greedy lossless path: single unified distribution filter (temp + top_k + min_p + top_p)
    p_target = logits_to_probs_mx(
        logits_2d,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
    )  # [block_len, V]

    if draft_probs is not None and n_draft > 0:
        # Exact Leviathan Rejection Sampling — single GPU sync for all K decisions!
        d_idx = mx.array(draft_tokens, dtype=mx.int32)  # [K]
        rows = mx.arange(n_draft, dtype=mx.int32)
        p_t_at_d = p_target[rows, d_idx]  # [K]
        q_d_at_d = mx.maximum(draft_probs[rows, d_idx].astype(mx.float32), 1e-12)  # [K]
        accept_prob = mx.minimum(p_t_at_d / q_d_at_d, 1.0)
        u = mx.random.uniform(shape=(n_draft,))
        accepted_flags = (u < accept_prob).tolist()

        accepted = 0
        for flag in accepted_flags:
            if flag:
                accepted += 1
            else:
                break

        if accepted < n_draft:
            # Exact residual distribution: norm(max(0, p_target[accepted] - p_draft[accepted]))
            residual = mx.maximum(p_target[accepted] - draft_probs[accepted].astype(mx.float32), 0.0)
            res_sum = mx.sum(residual)
            dist = mx.where(res_sum > 1e-9, residual / mx.maximum(res_sum, 1e-12), p_target[accepted])
            bonus = int(mx.random.categorical(probs_to_safe_logprobs_mx(dist)).item())
        else:
            bonus = int(mx.random.categorical(probs_to_safe_logprobs_mx(p_target[n_draft])).item())
        return accepted, bonus

    # Deterministic drafter (e.g. N-gram) at temp > 0: sample all positions in ONE vectorized op
    sampled = mx.random.categorical(probs_to_safe_logprobs_mx(p_target)).tolist()
    accepted = 0
    for i in range(n_draft):
        if int(sampled[i]) == draft_tokens[i]:
            accepted += 1
        else:
            break
    return accepted, int(sampled[accepted])


# ---------------------------------------------------------------------------
# Unified Speculative Execution Engine (Single Loop for ALL MLX Drafters)
# ---------------------------------------------------------------------------

class SpeculativeEngine:
    """Single unified execution kernel for every MLX ``Drafter``."""

    @staticmethod
    def run(
        drafter: Drafter,
        *,
        target_model: Any,
        target_cache: list[Any],
        prompt_tokens: Sequence[int],
        initial_hidden: Any,
        first_token: Any,
        sample_fn: Callable[[Any], Any],
        max_tokens: int,
        eos_token_ids: set[int],
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        cancel_event: threading.Event | None = None,
        throughput_memory: DrafterThroughputMemory | None = None,
        memory_key: str | None = None,
    ) -> Iterator[int]:
        if max_tokens <= 0:
            return

        from localkvflash.backends.accelerators.dflash2 import (
            _get_target_components,
            _is_qwen4_hyper_model,
        )

        inner, _, _ = _get_target_components(target_model)
        is_qwen4 = _is_qwen4_hyper_model(inner)
        tap_ids = drafter.tap_layer_ids(target_model)
        tap_opts = drafter.tap_options()

        # Materialize first token (already computed by prefill)
        first_id = int(first_token.item()) if hasattr(first_token, "item") else int(first_token)
        session = drafter.begin_session(
            target_model=target_model,
            target_cache=target_cache,
            prompt_tokens=prompt_tokens,
            initial_hidden=initial_hidden,
            first_token=first_id,
        )
        governor = drafter.make_governor()
        mem = throughput_memory if throughput_memory is not None else DEFAULT_THROUGHPUT_MEMORY
        mem_key = (
            memory_key or f"model:{id(target_model)}",
            drafter.mode,
            DrafterThroughputMemory.temp_bucket(temperature),
        )
        seeded_from_mem = mem.seed(mem_key, governor)
        if seeded_from_mem and governor.baseline_tps > 0:
            drafter._last_baseline_tps = governor.baseline_tps

        emitted = 1
        yield first_id
        if first_id in eos_token_ids or emitted >= max_tokens:
            return

        current_token = first_id

        # Pending async single-token future (used during pure fallback / cooldown / calibration)
        pending_async_tok: Any | None = None
        pending_async_t0: float = 0.0

        def _launch_single_async(tok_id: int) -> tuple[Any, float]:
            t0 = time.perf_counter()
            lg = target_model(mx.array([[tok_id]], dtype=mx.int32), cache=target_cache)
            nxt = sample_fn(lg)
            mx.async_eval(nxt)
            return nxt, t0

        # True vanilla async_eval baseline calibration (ZERO tap_target_layers overhead!).
        # Measuring vanilla throughput with raw double-buffered `mx.async_eval` guarantees
        # exact parity with vanilla decoding even on ultra-fast chips (e.g. M5 Max at 138+ tok/s)
        # where synchronous tap_target_layers would otherwise distort baseline by 25-35%.
        if (
            drafter.calibrate_baseline
            and not governor.has_baseline
            and (max_tokens - emitted) >= 6
        ):
            cal_dts: list[float] = []
            # Run 3 raw vanilla async_eval steps (step 0 warms Metal shaders; steps 1-2 measure true speed)
            n_vanilla_cal = 3 if (max_tokens - emitted) >= 8 else 2
            cal_next_mx, cal_t0 = _launch_single_async(current_token)
            for c_idx in range(n_vanilla_cal):
                if (cancel_event is not None and cancel_event.is_set()) or emitted >= max_tokens:
                    break
                nxt_id = int(cal_next_mx.item())
                dt_b = time.perf_counter() - cal_t0
                cal_dts.append(dt_b)

                # Pipeline next vanilla calibration token BEFORE yielding (true double-buffering!)
                if c_idx + 1 < n_vanilla_cal and nxt_id not in eos_token_ids and (emitted + 1) < max_tokens:
                    cal_next_mx, cal_t0 = _launch_single_async(nxt_id)

                drafter.stats.fallback_steps += 1
                drafter.stats.tokens_emitted += 1
                drafter.stats.fallback_seconds += dt_b
                drafter.on_fallback_step(
                    session, emitted_token=nxt_id, captured_hidden=None, reanchored=False
                )

                emitted += 1
                current_token = nxt_id
                yield nxt_id
                if nxt_id in eos_token_ids or emitted >= max_tokens:
                    return

            # Drop cold shader-warmup step 0 when we have >=3 samples (or spiked step 0)
            usable_dts = cal_dts[1:] if len(cal_dts) >= 3 else cal_dts
            if len(usable_dts) == 2 and usable_dts[0] > usable_dts[1] * 1.25:
                governor.record_baseline_step(usable_dts[1])
                governor.record_baseline_step(usable_dts[1])
            else:
                for dt_c in usable_dts:
                    governor.record_baseline_step(dt_c)
            drafter._last_baseline_tps = governor.baseline_tps

            # Re-anchor hidden-dependent drafters on 1 tapped step (NOT counted into baseline_tps!)
            if tap_ids and emitted < max_tokens and not (cancel_event is not None and cancel_event.is_set()):
                t_a0 = time.perf_counter()
                inp = mx.array([[current_token]], dtype=mx.int32)
                lg, cap_h, _ = tap_target_layers(
                    target_model, inp, target_cache, tap_ids, capture_rollback=False, **tap_opts
                )
                nxt_mx = sample_fn(lg)
                mx.eval(nxt_mx, *cap_h.values())
                nxt_id = int(nxt_mx.item())
                dt_a = time.perf_counter() - t_a0

                drafter.stats.fallback_steps += 1
                drafter.stats.tokens_emitted += 1
                drafter.stats.fallback_seconds += dt_a
                drafter.on_fallback_step(
                    session, emitted_token=nxt_id, captured_hidden=cap_h, reanchored=True
                )

                emitted += 1
                current_token = nxt_id
                yield nxt_id
                if nxt_id in eos_token_ids or emitted >= max_tokens:
                    return

        def _should_pipeline_next_async(next_rem: int) -> bool:
            if next_rem < 1:
                return False
            # Leave the final cooldown step unpipelined for hidden-dependent drafters so it can re-anchor!
            if governor._cooldown_remaining > (1 if tap_ids else 0):
                return True
            if (
                not tap_ids
                and not governor.in_cooldown
                and hasattr(session, "peek_has_match")
                and not session.peek_has_match()
            ):
                return True
            return False

        turn_spec_steps = 0
        try:
            while emitted < max_tokens:
                if cancel_event is not None and cancel_event.is_set():
                    break

                remaining = max_tokens - emitted

                # Case A: Consume an already-pipelined async_eval single-token future
                if pending_async_tok is not None:
                    next_id = int(pending_async_tok.item())
                    dt_f = time.perf_counter() - pending_async_t0
                    pending_async_tok = None

                    if governor.in_cooldown:
                        governor.tick_cooldown()
                    governor.record_baseline_step(dt_f)
                    drafter._last_baseline_tps = governor.baseline_tps
                    drafter.stats.fallback_steps += 1
                    drafter.stats.tokens_emitted += 1
                    drafter.stats.fallback_seconds += dt_f
                    drafter.on_fallback_step(
                        session, emitted_token=next_id, captured_hidden=None, reanchored=False
                    )

                    emitted += 1
                    current_token = next_id
                    yield next_id
                    if next_id in eos_token_ids or emitted >= max_tokens:
                        break

                    if _should_pipeline_next_async(max_tokens - emitted):
                        pending_async_tok, pending_async_t0 = _launch_single_async(current_token)
                    continue

                # Case B: Re-anchor hidden-dependent drafters on their final cooldown step
                if tap_ids and governor._cooldown_remaining == 1:
                    governor.tick_cooldown()
                    t_f0 = time.perf_counter()
                    inp = mx.array([[current_token]], dtype=mx.int32)
                    lg, cap_h, _ = tap_target_layers(
                        target_model, inp, target_cache, tap_ids, capture_rollback=False, **tap_opts
                    )
                    nxt_mx = sample_fn(lg)
                    mx.eval(nxt_mx, *cap_h.values())
                    next_id = int(nxt_mx.item())
                    dt_f = time.perf_counter() - t_f0

                    # Do NOT record tapped synchronous re-anchor latency into vanilla async_eval baseline EMA!
                    drafter.stats.fallback_steps += 1
                    drafter.stats.tokens_emitted += 1
                    drafter.stats.fallback_seconds += dt_f
                    drafter.on_fallback_step(
                        session, emitted_token=next_id, captured_hidden=cap_h, reanchored=True
                    )

                    emitted += 1
                    current_token = next_id
                    yield next_id
                    if next_id in eos_token_ids or emitted >= max_tokens:
                        break
                    continue

                # Case C: Attempt speculative proposal if allowed by CostAwareGovernor
                want_spec = remaining >= 2 and governor.should_speculate()
                proposal = DraftProposal(tokens=[])
                if want_spec:
                    max_k = min(governor.current_draft_len, remaining)
                    t_d0 = time.perf_counter()
                    propose_kwargs: dict[str, Any] = {
                        "anchor_token": current_token,
                        "max_k": max_k,
                        "temperature": temperature,
                        "top_p": top_p,
                    }
                    propose_params = inspect.signature(drafter.propose).parameters
                    if "top_k" in propose_params:
                        propose_kwargs["top_k"] = top_k
                    if "min_p" in propose_params:
                        propose_kwargs["min_p"] = min_p
                    try:
                        proposal = drafter.propose(session, **propose_kwargs)
                    except Exception:
                        proposal = DraftProposal(tokens=[])
                    if proposal.propose_seconds <= 0.0:
                        proposal.propose_seconds = time.perf_counter() - t_d0

                if proposal.tokens:
                    draft_tokens = proposal.tokens
                    verify_ids_list = [current_token] + draft_tokens
                    block_len = len(verify_ids_list)
                    verify_ids = mx.array([verify_ids_list], dtype=mx.int32)

                    # --- Stage 2: Target Batch Verify ---
                    t_v0 = time.perf_counter()
                    rotating_snaps = snapshot_rotating_caches(target_cache)
                    if tap_ids or is_qwen4:
                        eff_tap = tap_ids if tap_ids else [0]
                        target_logits, captured_h, rollback_traces = tap_target_layers(
                            target_model,
                            verify_ids,
                            target_cache,
                            eff_tap,
                            capture_rollback=True,
                            **tap_opts,
                        )
                    else:
                        target_logits = target_model(verify_ids, cache=target_cache)
                        captured_h = {}
                        rollback_traces = []

                    accepted, bonus_token = verify_and_accept_block(
                        target_logits=target_logits,
                        draft_tokens=draft_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        draft_probs=proposal.draft_probs,
                    )
                    verify_sec = time.perf_counter() - t_v0

                    # --- Stage 3: Exact Rollback & Drafter Commit ---
                    t_r0 = time.perf_counter()
                    committed_len = 1 + accepted
                    if block_len - committed_len > 0:
                        rollback_caches(
                            target_cache,
                            committed_len=committed_len,
                            block_len=block_len,
                            rotating_snaps=rotating_snaps,
                            qwen4_traces=rollback_traces,
                        )
                    drafter.on_commit(
                        session,
                        verify_ids=verify_ids_list,
                        committed_len=committed_len,
                        bonus_token=bonus_token,
                        captured_hidden=captured_h,
                    )
                    rollback_sec = time.perf_counter() - t_r0

                    # --- Stage 4: Wall-Clock Cost-Aware Governor & Telemetry ---
                    cycle_sec = proposal.propose_seconds + verify_sec + rollback_sec
                    prev_breaks = governor.circuit_breaks
                    governor.record(len(draft_tokens), accepted, step_seconds=cycle_sec)

                    turn_spec_steps += 1
                    drafter.stats.steps += 1
                    drafter.stats.draft_proposed += len(draft_tokens)
                    drafter.stats.draft_accepted += accepted
                    drafter.stats.tokens_emitted += committed_len
                    drafter.stats.draft_seconds += proposal.propose_seconds
                    drafter.stats.verify_seconds += verify_sec
                    drafter.stats.rollback_seconds += rollback_sec
                    if governor.circuit_breaks > prev_breaks:
                        drafter.stats.circuit_breaks += governor.circuit_breaks - prev_breaks

                    # Emit confirmed tokens
                    confirmed = draft_tokens[:accepted] + [bonus_token]
                    stopped = False
                    for tok_id in confirmed:
                        if emitted >= max_tokens:
                            stopped = True
                            break
                        emitted += 1
                        yield tok_id
                        if tok_id in eos_token_ids:
                            stopped = True
                            break
                    if stopped:
                        break
                    current_token = bonus_token
                else:
                    # --- Single-Token Vanilla / Cooldown Fallback (starts double-buffered pipeline) ---
                    tok_mx, t_f0 = _launch_single_async(current_token)
                    next_id = int(tok_mx.item())
                    dt_f = time.perf_counter() - t_f0

                    # Do NOT record tapped synchronous re-anchor latency into vanilla async_eval baseline EMA!
                    drafter.stats.fallback_steps += 1
                    drafter.stats.tokens_emitted += 1
                    drafter.stats.fallback_seconds += dt_f
                    drafter.on_fallback_step(
                        session, emitted_token=next_id, captured_hidden=None, reanchored=False
                    )

                    emitted += 1
                    current_token = next_id
                    yield next_id
                    if next_id in eos_token_ids or emitted >= max_tokens:
                        break

                    if _should_pipeline_next_async(max_tokens - emitted):
                        pending_async_tok, pending_async_t0 = _launch_single_async(current_token)
        finally:
            mem.update(mem_key, governor, had_spec_steps=(turn_spec_steps > 0))
