"""Universal zero-intrusion open-source acceleration plugins for MLX & GGUF inference.

Automatic Fail-Safe 6-Tier Cascade (all 100% lossless, zero weight re-quantization):
  Tier 1: ``DFlash2Accelerator``       — DFlash 2 & DFlash v1 block-diffusion drafters
  Tier 2: ``NativeMTPAccelerator``     — Target model's built-in MTP heads (0 download)
  Tier 3: ``Eagle3Accelerator``        — Open-source EAGLE-3 multi-layer feature head
  Tier 4: ``StandardDraftAccelerator`` — Generic tiny same-vocab draft (guarded <= 25% active)
  Tier 5: ``PromptLookupAccelerator``  — Zero-VRAM adaptive N-gram Prompt Lookup + async_eval
  Tier 6: ``AsyncPipelineAccelerator`` — Universal ``mx.async_eval`` double-buffered floor
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from localkvflash.backends.accelerators.async_pipeline import (
    AsyncPipelineAccelerator,
    async_decode_loop,
)
from localkvflash.backends.accelerators.dflash2 import (
    DFlash2Accelerator,
    is_dflash2_model_dir,
    is_dflash_model_dir,
)
from localkvflash.backends.accelerators.eagle3 import (
    Eagle3Accelerator,
    is_eagle3_model_dir,
)
from localkvflash.backends.accelerators.engine import (
    Drafter,
    DraftPrecisionInfo,
    DraftProposal,
    SpeculativeEngine,
    detect_draft_precision,
    verify_and_accept_block,
)
from localkvflash.backends.accelerators.governor import (
    SpeculationGovernor,
    SpeculationStats,
    is_cache_speculation_safe,
    rollback_caches,
    snapshot_rotating_caches,
    tap_target_layers,
)
from localkvflash.backends.accelerators.matcher import (
    OPEN_SOURCE_DRAFT_MANIFEST,
    AccelProfileStore,
    AcceleratorMatchPlan,
    AcceleratorRecommendation,
    build_accelerator_plan,
    detect_builtin_mtp,
    recommend_open_source_drafts,
)
from localkvflash.backends.accelerators.mtp import (
    NativeMTPAccelerator,
    find_native_mtp_modules,
)
from localkvflash.backends.accelerators.mtp_loader import (
    HyperConnectionMTPHead,
    StandaloneMTPSpec,
    StandardConcatMTPHead,
    detect_standalone_mtp_spec,
    has_standalone_mtp_weights,
    load_standalone_mtp_heads,
)
from localkvflash.backends.accelerators.prompt_lookup import (
    NGramMatcher,
    PromptLookupAccelerator,
)
from localkvflash.backends.accelerators.speculative_draft import (
    StandardDraftAccelerator,
)

logger = logging.getLogger(__name__)


def detect_draft_kind(draft_path: str | Path) -> str:
    """Inspect a draft model directory and return ``dflash2``, ``dflash``, ``eagle3``, or ``standard``."""
    p = Path(draft_path).expanduser()
    cfg_file = p / "config.json"
    if cfg_file.exists():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            from localkvflash.backends.accelerators.matcher import is_dflash_config, is_eagle3_config

            is_df, df_kind = is_dflash_config(cfg)
            if is_df:
                return df_kind
            if is_eagle3_config(cfg):
                return "eagle3"
        except Exception:
            pass
    if is_dflash_model_dir(p):
        return "dflash2"
    if is_eagle3_model_dir(p):
        return "eagle3"
    return "standard"


def load_accelerator(
    draft_model_path: str | Path | None = None,
    *,
    target_model: Any = None,
    target_model_path: str | Path | None = None,
    model_config: dict[str, Any] | None = None,
    num_draft_tokens: int = 3,
    dflash_block_size: int | None = None,
    enable_prompt_lookup: bool = True,
    auto_stack: bool = True,
) -> Any:
    """Create the highest-priority valid accelerator plugin with strict fail-safe fallback.

    Never raises on a bad/incompatible draft model — logs a warning and falls back
    cleanly so target model loading can NEVER fail due to an accelerator plugin.
    """
    # 1. Explicit draft path (DFlash2 / DFlash v1 / EAGLE-3 / Standard)
    if draft_model_path:
        kind = detect_draft_kind(draft_model_path)
        try:
            if kind in ("dflash2", "dflash"):
                return DFlash2Accelerator.from_pretrained(
                    draft_model_path,
                    target_model=target_model,
                    block_size=dflash_block_size,
                )
            if kind == "eagle3":
                return Eagle3Accelerator.from_pretrained(
                    draft_model_path,
                    target_model=target_model,
                    num_draft_tokens=max(num_draft_tokens, 4),
                )
            return StandardDraftAccelerator.from_pretrained(
                draft_model_path,
                num_draft_tokens=num_draft_tokens,
            )
        except Exception as exc:
            logger.warning(
                "Accelerator '%s' from %s failed to load (%s); falling back safely.",
                kind,
                draft_model_path,
                exc,
            )

    # 2. Automatic built-in MTP head on target model (0 extra download; universal standalone MTP loader)
    if auto_stack and target_model is not None:
        try:
            mtp = NativeMTPAccelerator.try_attach(
                target_model,
                target_model_path=target_model_path,
                model_config=model_config,
            )
            if mtp is not None:
                return mtp
        except Exception as exc:
            logger.warning("Native MTP probe failed (%s); continuing fallback.", exc)

    # 3. Universal Zero-VRAM Adaptive N-gram Prompt Lookup + mx.async_eval
    if enable_prompt_lookup:
        return PromptLookupAccelerator()

    # 4. Guaranteed universal floor
    return AsyncPipelineAccelerator()


__all__ = [
    "OPEN_SOURCE_DRAFT_MANIFEST",
    "AccelProfileStore",
    "AcceleratorMatchPlan",
    "AcceleratorRecommendation",
    "AsyncPipelineAccelerator",
    "DFlash2Accelerator",
    "Drafter",
    "DraftPrecisionInfo",
    "DraftProposal",
    "Eagle3Accelerator",
    "HyperConnectionMTPHead",
    "NGramMatcher",
    "NativeMTPAccelerator",
    "PromptLookupAccelerator",
    "SpeculationGovernor",
    "SpeculationStats",
    "SpeculativeEngine",
    "StandaloneMTPSpec",
    "StandardConcatMTPHead",
    "StandardDraftAccelerator",
    "async_decode_loop",
    "build_accelerator_plan",
    "detect_builtin_mtp",
    "detect_draft_kind",
    "detect_draft_precision",
    "detect_standalone_mtp_spec",
    "find_native_mtp_modules",
    "has_standalone_mtp_weights",
    "is_cache_speculation_safe",
    "is_dflash2_model_dir",
    "is_dflash_model_dir",
    "is_eagle3_model_dir",
    "load_accelerator",
    "load_standalone_mtp_heads",
    "recommend_open_source_drafts",
    "rollback_caches",
    "snapshot_rotating_caches",
    "tap_target_layers",
    "verify_and_accept_block",
]
