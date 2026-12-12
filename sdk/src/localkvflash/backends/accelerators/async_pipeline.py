"""Layer 1 universal accelerator: ``mx.async_eval`` asynchronous decode pipeline.

Overlaps GPU execution of token N+1 with CPU detokenization and SSE streaming
of token N. Works across 100% of MLX open-source models without modifying
weights or sampling distribution.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Iterator

from localkvflash.core.kernel import BasePlugin


def async_decode_loop(
    *,
    model: Any,
    cache: list[Any],
    first_token: Any,
    sample_fn: Callable[[Any], Any],
    max_tokens: int,
    eos_token_ids: set[int],
    cancel_event: threading.Event | None = None,
) -> Iterator[int]:
    """Double-buffered ``mx.async_eval`` decode generator.

    Parameters
    ----------
    first_token:
        Already-computed 0-D or 1-D MLX scalar array for the first generated
        token (from prefill logits).
    sample_fn:
        Maps ``logits`` (shape ``[1, 1, vocab]`` or ``[1, vocab]``) to next
        scalar token array (un-evaluated MLX graph).
    """
    import mlx.core as mx

    if max_tokens <= 0:
        return

    # Kick off async evaluation of first_token if not already realized
    y = first_token
    mx.async_eval(y)

    for step in range(max_tokens):
        if cancel_event is not None and cancel_event.is_set():
            break

        # Schedule GPU forward for step+1 BEFORE synchronizing step's token ID
        next_y = None
        if step + 1 < max_tokens:
            next_logits = model(y.reshape(1, 1), cache=cache)
            next_y = sample_fn(next_logits)
            mx.async_eval(next_y)

        # Synchronize ONLY current token while GPU is already computing next_y
        tok_id = int(y.item())
        yield tok_id

        if tok_id in eos_token_ids:
            # Ensure scheduled async op finishes cleanly before cache reuse
            if next_y is not None:
                mx.eval(next_y)
            break

        if next_y is None:
            break
        y = next_y


class AsyncPipelineAccelerator(BasePlugin):
    """Default universal MLX accelerator using ``mx.async_eval``."""

    def __init__(self) -> None:
        super().__init__(name="async_pipeline", kind="accelerator")

    @property
    def mode(self) -> str:
        return "async_eval"

    def status(self) -> dict[str, Any]:
        return {
            **super().status(),
            "mode": self.mode,
            "draft_model": None,
            "universal": True,
        }
