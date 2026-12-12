"""Lightweight model fingerprinting and chained prefix block hashing."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Iterable, Optional, Sequence

CODEC_SCHEMA_VERSION = 1


def compute_model_fingerprint(
    model_path: Path,
    quant_mode: str,
    backend_name: str,
    backend_version: str = "unknown",
    extra: Optional[dict[str, str]] = None,
) -> str:
    """Compute a fast, deterministic 64-hex-char SHA256 fingerprint for a local model.

    Avoids hashing multi-gigabyte weight payloads by combining config.json,
    safetensors index / shard file metadata, tokenizer config, codec schema,
    and active KV quantization mode.
    """
    h = hashlib.sha256()
    root = model_path.expanduser().resolve()

    h.update(f"schema:{CODEC_SCHEMA_VERSION}\n".encode())
    h.update(f"backend:{backend_name}:{backend_version}\n".encode())
    h.update(f"quant:{quant_mode}\n".encode())
    if extra:
        h.update(json.dumps(extra, sort_keys=True).encode())

    for fname in ("config.json", "model.safetensors.index.json", "tokenizer_config.json"):
        fpath = root / fname
        if fpath.exists():
            h.update(f"file:{fname}\n".encode())
            h.update(fpath.read_bytes())

    # Include safetensors / gguf filenames + sizes (fast stat-only metadata)
    weight_entries: list[tuple[str, int]] = []
    if root.is_dir():
        for p in sorted(root.iterdir()):
            if p.suffix in (".safetensors", ".gguf", ".npz"):
                st = p.stat()
                weight_entries.append((p.name, st.st_size))
    elif root.is_file():
        weight_entries.append((root.name, root.stat().st_size))

    h.update(json.dumps(weight_entries).encode())
    return h.hexdigest()


def hash_token_block(
    parent_hash: str,
    token_ids: Sequence[int],
    model_fingerprint: str,
    media_hash: str = "",
) -> str:
    """Compute chained SHA256 block ID for a sequence of tokens (with multimodal slot)."""
    h = hashlib.sha256()
    h.update(b"LKVF_BLK_V1")
    h.update(model_fingerprint.encode("ascii"))
    h.update(parent_hash.encode("ascii"))
    h.update(media_hash.encode("utf-8"))
    # Pack signed/unsigned ints deterministically as 64-bit little-endian
    h.update(struct.pack("<I", len(token_ids)))
    if token_ids:
        h.update(struct.pack(f"<{len(token_ids)}q", *token_ids))
    return h.hexdigest()


def hash_checkpoint_id(
    prefix_block_hash: str,
    tail_token_ids: Sequence[int],
    total_tokens: int,
    model_fingerprint: str,
    media_hash: str = "",
) -> str:
    """Compute deterministic checkpoint ID at an exact token offset (semantic boundary)."""
    h = hashlib.sha256()
    h.update(b"LKVF_CKPT_V1")
    h.update(model_fingerprint.encode("ascii"))
    h.update(prefix_block_hash.encode("ascii"))
    h.update(struct.pack("<QI", total_tokens, len(tail_token_ids)))
    if tail_token_ids:
        h.update(struct.pack(f"<{len(tail_token_ids)}q", *tail_token_ids))
    h.update(media_hash.encode("utf-8"))
    return h.hexdigest()


def chain_block_hashes(
    token_ids: Sequence[int],
    block_tokens: int,
    model_fingerprint: str,
    media_hashes: Optional[Iterable[str]] = None,
) -> tuple[list[tuple[str, int, int]], Sequence[int]]:
    """Split `token_ids` into full `block_tokens` chunks with chained hashes, plus tail tokens.

    Returns:
        (blocks, tail_tokens) where each block is (block_id, start_offset, end_offset).
    """
    if block_tokens <= 0:
        raise ValueError("block_tokens must be positive")
    media_iter = iter(media_hashes) if media_hashes is not None else None
    blocks: list[tuple[str, int, int]] = []
    parent = "ROOT"
    n_full = len(token_ids) // block_tokens
    for idx in range(n_full):
        start = idx * block_tokens
        end = start + block_tokens
        mhash = next(media_iter, "") if media_iter is not None else ""
        blk_id = hash_token_block(parent, token_ids[start:end], model_fingerprint, media_hash=mhash)
        blocks.append((blk_id, start, end))
        parent = blk_id
    tail = token_ids[n_full * block_tokens :]
    return blocks, tail
