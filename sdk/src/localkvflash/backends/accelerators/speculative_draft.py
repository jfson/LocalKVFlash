"""Layer 2 universal accelerator: generic ``--draft-model`` speculative decoding.

Works with any standard open-source MLX draft model sharing the target model's
vocabulary (e.g., Qwen3-30B + Qwen3-0.6B, Llama3-8B + Llama3-1B, Gemma).
Zero impact when no draft model is configured.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

from localkvflash.core.kernel import BasePlugin

logger = logging.getLogger(__name__)


class StandardDraftAccelerator(BasePlugin):
    """Standard MLX speculative decoding plugin via ``mlx_lm``."""

    def __init__(
        self,
        draft_model: Any,
        draft_path: Path,
        *,
        num_draft_tokens: int = 3,
    ) -> None:
        super().__init__(name="standard_draft", kind="accelerator")
        self.draft_model = draft_model
        self.draft_path = draft_path
        self.num_draft_tokens = max(1, int(num_draft_tokens))
        self.total_drafted = 0
        self.total_accepted = 0

    @classmethod
    def from_pretrained(
        cls,
        draft_path: str | Path,
        *,
        num_draft_tokens: int = 3,
    ) -> "StandardDraftAccelerator":
        from mlx_lm.utils import load_model as mlx_load_model

        p = Path(draft_path).expanduser().resolve()
        draft_model, _ = mlx_load_model(p, lazy=False)
        logger.info("Loaded generic speculative draft model from %s", p)
        return cls(draft_model, p, num_draft_tokens=num_draft_tokens)

    @property
    def mode(self) -> str:
        return "speculative_draft"

    def can_accelerate(self, target_cache: list[Any]) -> bool:
        """Check whether the target cache supports rollback (trimming)."""
        from localkvflash.core.codecs import is_cache_truncatable

        return all(is_cache_truncatable(c) for c in target_cache)

    def decode_loop(
        self,
        *,
        target_model: Any,
        target_cache: list[Any],
        prompt_suffix_tokens: list[int],
        sample_fn: Callable[[Any], Any],
        max_tokens: int,
        eos_token_ids: set[int],
        cancel_event: threading.Event | None = None,
    ) -> Iterator[int]:
        """Run ``mlx_lm.generate.speculative_generate_step`` with abort support."""
        import importlib
        import sys
        import mlx.core as mx

        gen_mod = importlib.import_module("mlx_lm.generate")
        if not hasattr(gen_mod, "speculative_generate_step"):
            gen_mod = sys.modules["mlx_lm.generate"]

        # Create fresh draft cache synced with prompt_suffix
        draft_cache = self.draft_model.make_cache()
        prompt_arr = mx.array(prompt_suffix_tokens, dtype=mx.int32)

        # Wrap sample_fn to match mlx_lm sampler signature (logprobs -> token)
        def _sampler(logprobs: Any) -> Any:
            return sample_fn(logprobs)

        step_gen = gen_mod.speculative_generate_step(
            prompt=prompt_arr,
            model=target_model,
            draft_model=self.draft_model,
            num_draft_tokens=self.num_draft_tokens,
            max_tokens=max_tokens,
            sampler=_sampler,
            prompt_cache=target_cache + draft_cache,
        )

        # Wait: mlx_lm's speculative_generate_step expects prompt_cache to be
        # target_cache + draft_cache only when len matches model.layers + draft.layers.
        for tok, _logprobs, from_draft in step_gen:
            if cancel_event is not None and cancel_event.is_set():
                break
            self.total_drafted += 1
            if from_draft:
                self.total_accepted += 1
            tok_id = int(tok)
            yield tok_id
            if tok_id in eos_token_ids:
                break

    def status(self) -> dict[str, Any]:
        rate = (self.total_accepted / self.total_drafted) if self.total_drafted else 0.0
        return {
            **super().status(),
            "mode": self.mode,
            "draft_model": self.draft_path.name,
            "num_draft_tokens": self.num_draft_tokens,
            "acceptance_rate": round(rate, 4),
        }
