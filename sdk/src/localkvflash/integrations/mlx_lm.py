"""Zero-intrusion `mlx-lm` adapter for LocalKVFlash SDK.

Wraps ``mlx_lm.stream_generate`` with transparent RAM/SSD prefix restore and
post-turn persistence while forwarding ``draft_model`` and all native ``mlx-lm``
kwargs untouched.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional

from localkvflash.sdk import FlashKVPool


def stream_generate_with_flashkv(
    model: Any,
    tokenizer: Any,
    prompt: str | list[int],
    *,
    pool: FlashKVPool,
    session_id: str,
    model_fp: str,
    draft_model: Optional[Any] = None,
    persist_async: bool = True,
    **mlx_kwargs: Any,
) -> Iterator[Any]:
    """Run ``mlx_lm.stream_generate`` backed by a :class:`FlashKVPool`.

    All host ``mlx_lm`` features — including ``draft_model``, ``sampler``,
    ``logits_processors``, and ``kv_bits`` — pass through untouched.
    """
    from mlx_lm import stream_generate as mlx_stream_generate
    from mlx_lm.models.cache import make_prompt_cache

    token_ids = (
        [int(t) for t in prompt]
        if isinstance(prompt, list)
        else [int(t) for t in tokenizer.encode(prompt)]
    )

    res = pool.restore(
        session_id=session_id,
        model_fp=model_fp,
        token_ids=token_ids,
        make_cache=lambda: make_prompt_cache(model),
    )
    prompt_cache = res.prompt_cache
    assert prompt_cache is not None
    suffix_tokens = token_ids[res.matched_tokens :]
    if not suffix_tokens:
        suffix_tokens = token_ids[-1:]

    generated_ids: list[int] = []
    if draft_model is not None:
        mlx_kwargs["draft_model"] = draft_model
    mlx_kwargs["prompt_cache"] = prompt_cache

    for response in mlx_stream_generate(model, tokenizer, suffix_tokens, **mlx_kwargs):
        if hasattr(response, "token"):
            generated_ids.append(int(response.token))
        yield response

    pool.persist(
        session_id=session_id,
        model_fp=model_fp,
        token_ids=token_ids + generated_ids,
        prompt_cache=prompt_cache,
        async_write=persist_async,
    )
