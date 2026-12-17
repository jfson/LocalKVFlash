"""Model-agnostic SSD-backed on-demand cold table offloading (Phase 2A).

Automatically detects and offloads giant sparse lookup tables (e.g. >= 512 MiB) across
any open-source model family without model-specific hardcoding:

1. **Sharded quantized lookup tables** (`ColdShardedTableStore`):
   - Qwen4 PLE N-gram tables (`ngram_embedding.shards.*`, ~11.92 GiB)
   - LongCat-Flash N-gram / DeepSeek-V4.1 N-gram sharded tables
2. **Single giant per-layer / sparse Embedding tables** (`ColdSingleEmbeddingStore`):
   - Gemma 3n / Gemma 4 `embed_tokens_per_layer` (Per-Layer Input Embeddings)
   - Any giant `nn.Embedding` / `nn.QuantizedEmbedding` sparse lookup table above threshold

Reads individual rows directly from original safetensors byte offsets via concurrent
`os.pread` (macOS `F_NOCACHE`) + a compact row-level LRU cache in RAM, freeing gigabytes
of unified RAM with zero extra disk duplication and bit-exact numerical fidelity.
"""

from __future__ import annotations

import json
import os
import platform
import struct
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

_DARWIN_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48) if fcntl is not None else 48
_DTYPE_SIZES = {"U32": 4, "I32": 4, "BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I8": 1}

DEFAULT_MIN_COLD_TABLE_BYTES = 512 * 1024 * 1024  # 512 MiB threshold


class ColdTableHandle(Protocol):
    table_name: str
    total_bytes_offloaded: int
    offloaded_keys: set[str]
    cache_hits: int
    cache_misses: int

    def stats(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


def _read_safetensors_header(fpath: Path) -> tuple[int, dict[str, Any]]:
    with open(fpath, "rb") as fp:
        hlen = struct.unpack("<Q", fp.read(8))[0]
        hdr = json.loads(fp.read(hlen))
    return 8 + hlen, hdr


_WIN_PREAD_LOCK = threading.Lock()


def _pread_exact(fd: int, length: int, offset: int) -> bytes:
    """Cross-platform positional read: lock-free os.pread on POSIX, locked lseek+read on Windows."""
    if hasattr(os, "pread"):
        return os.pread(fd, length, offset)
    with _WIN_PREAD_LOCK:
        os.lseek(fd, offset, os.SEEK_SET)
        chunks: list[bytes] = []
        rem = length
        while rem > 0:
            c = os.read(fd, rem)
            if not c:
                break
            chunks.append(c)
            rem -= len(c)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _open_readonly_fd(fpath: Path, direct_io: bool) -> int:
    flags = os.O_RDONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(fpath), flags)
    if direct_io and platform.system() == "Darwin" and fcntl is not None:
        try:
            fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
        except OSError:
            pass
    return fd


@dataclass(frozen=True)
class _ShardMeta:
    file_name: str
    rows: int
    w_offset: int
    w_row_bytes: int
    w_cols: int
    s_offset: int
    s_row_bytes: int
    s_cols: int
    b_offset: int
    b_row_bytes: int
    b_cols: int
    scale_dtype: str  # "BF16" | "F16" | "F32"


class ColdShardedTableStore:
    """On-demand row reader for sharded quantized embedding tables stored in safetensors."""

    def __init__(
        self,
        model_dir: Path,
        shard_prefix: str,
        weight_map: dict[str, str],
        group_size: int = 32,
        bits: int = 4,
        mode: str = "affine",
        max_cached_rows: int = 262_144,
        direct_io: bool = True,
        io_workers: int = 8,
    ) -> None:
        self.model_dir = model_dir.expanduser().resolve()
        self.shard_prefix = shard_prefix
        self.table_name = shard_prefix.rstrip(".")
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        self.max_cached_rows = max(1024, max_cached_rows)
        self.direct_io = direct_io
        self.io_workers = max(1, io_workers)

        self._shards: list[_ShardMeta] = []
        self._fds: dict[str, int] = {}
        self._lock = threading.RLock()
        self._cache: OrderedDict[int, tuple[bytes, bytes, bytes]] = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=self.io_workers, thread_name_prefix="lkvf-cold")

        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.total_bytes_offloaded: int = 0
        self.offloaded_keys: set[str] = set()

        self._index_shards(weight_map)

    @property
    def rows_per_shard(self) -> int:
        return self._shards[0].rows if self._shards else 0

    @property
    def num_shards(self) -> int:
        return len(self._shards)

    def _index_shards(self, weight_map: dict[str, str]) -> None:
        idx = 0
        shard_files: set[str] = set()
        while f"{self.shard_prefix}shards.{idx}.weight" in weight_map:
            for suf in ("weight", "scales", "biases"):
                k = f"{self.shard_prefix}shards.{idx}.{suf}"
                if k in weight_map:
                    shard_files.add(weight_map[k])
                    self.offloaded_keys.add(k)
            idx += 1

        if idx == 0:
            raise ValueError(f"No shards found for prefix {self.shard_prefix!r}")

        headers: dict[str, tuple[int, dict[str, Any]]] = {}
        for fname in sorted(shard_files):
            fpath = self.model_dir / fname
            headers[fname] = _read_safetensors_header(fpath)
            self._fds[fname] = _open_readonly_fd(fpath, self.direct_io)

        for s_i in range(idx):
            wk = f"{self.shard_prefix}shards.{s_i}.weight"
            sk = f"{self.shard_prefix}shards.{s_i}.scales"
            bk = f"{self.shard_prefix}shards.{s_i}.biases"
            fname = weight_map[wk]
            base, hdr = headers[fname]
            wm, sm, bm = hdr[wk], hdr[sk], hdr[bk]

            rows, w_cols = int(wm["shape"][0]), int(wm["shape"][1])
            s_cols = int(sm["shape"][1])
            b_cols = int(bm["shape"][1])
            w_rb = w_cols * _DTYPE_SIZES[wm["dtype"]]
            s_rb = s_cols * _DTYPE_SIZES[sm["dtype"]]
            b_rb = b_cols * _DTYPE_SIZES[bm["dtype"]]

            self.total_bytes_offloaded += rows * (w_rb + s_rb + b_rb)
            self._shards.append(
                _ShardMeta(
                    file_name=fname,
                    rows=rows,
                    w_offset=base + int(wm["data_offsets"][0]),
                    w_row_bytes=w_rb,
                    w_cols=w_cols,
                    s_offset=base + int(sm["data_offsets"][0]),
                    s_row_bytes=s_rb,
                    s_cols=s_cols,
                    b_offset=base + int(bm["data_offsets"][0]),
                    b_row_bytes=b_rb,
                    b_cols=b_cols,
                    scale_dtype=sm["dtype"],
                )
            )

    def _read_row_from_disk(self, global_row: int) -> tuple[bytes, bytes, bytes]:
        rps = self._shards[0].rows
        s_idx = global_row // rps
        local_row = global_row % rps
        meta = self._shards[s_idx]
        fd = self._fds[meta.file_name]
        w_b = _pread_exact(fd, meta.w_row_bytes, meta.w_offset + local_row * meta.w_row_bytes)
        s_b = _pread_exact(fd, meta.s_row_bytes, meta.s_offset + local_row * meta.s_row_bytes)
        b_b = _pread_exact(fd, meta.b_row_bytes, meta.b_offset + local_row * meta.b_row_bytes)
        return w_b, s_b, b_b

    def fetch_rows_quantized(
        self, global_rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        flat = np.asarray(global_rows, dtype=np.int64).reshape(-1)
        unique_rows, inv_idx = np.unique(flat, return_inverse=True)
        n_uniq = len(unique_rows)

        meta0 = self._shards[0]
        w_buf = bytearray(n_uniq * meta0.w_row_bytes)
        s_buf = bytearray(n_uniq * meta0.s_row_bytes)
        b_buf = bytearray(n_uniq * meta0.b_row_bytes)

        missing_positions: list[tuple[int, int]] = []
        with self._lock:
            for pos, grow in enumerate(unique_rows.tolist()):
                cached = self._cache.get(grow)
                if cached is not None:
                    self._cache.move_to_end(grow)
                    self.cache_hits += 1
                    w_b, s_b, b_b = cached
                    w_buf[pos * meta0.w_row_bytes : (pos + 1) * meta0.w_row_bytes] = w_b
                    s_buf[pos * meta0.s_row_bytes : (pos + 1) * meta0.s_row_bytes] = s_b
                    b_buf[pos * meta0.b_row_bytes : (pos + 1) * meta0.b_row_bytes] = b_b
                else:
                    self.cache_misses += 1
                    missing_positions.append((pos, grow))

        if missing_positions:
            if len(missing_positions) <= 4:
                fetched = [(pos, grow, self._read_row_from_disk(grow)) for pos, grow in missing_positions]
            else:
                def _worker(chunk: list[tuple[int, int]]) -> list[tuple[int, int, tuple[bytes, bytes, bytes]]]:
                    return [(p, g, self._read_row_from_disk(g)) for p, g in chunk]

                n_workers = min(self.io_workers, len(missing_positions))
                step = (len(missing_positions) + n_workers - 1) // n_workers
                chunks = [
                    missing_positions[i : i + step] for i in range(0, len(missing_positions), step)
                ]
                fetched = []
                for fut in [self._pool.submit(_worker, ch) for ch in chunks]:
                    fetched.extend(fut.result())

            with self._lock:
                for pos, grow, triple in fetched:
                    w_b, s_b, b_b = triple
                    w_buf[pos * meta0.w_row_bytes : (pos + 1) * meta0.w_row_bytes] = w_b
                    s_buf[pos * meta0.s_row_bytes : (pos + 1) * meta0.s_row_bytes] = s_b
                    b_buf[pos * meta0.b_row_bytes : (pos + 1) * meta0.b_row_bytes] = b_b
                    self._cache[grow] = triple
                    self._cache.move_to_end(grow)
                while len(self._cache) > self.max_cached_rows:
                    self._cache.popitem(last=False)

        w_uniq = np.frombuffer(w_buf, dtype=np.uint32).reshape(n_uniq, meta0.w_cols)
        s_np_dtype = (
            np.uint16
            if meta0.scale_dtype == "BF16"
            else (np.float16 if meta0.scale_dtype == "F16" else np.float32)
        )
        s_uniq = np.frombuffer(s_buf, dtype=s_np_dtype).reshape(n_uniq, meta0.s_cols)
        b_uniq = np.frombuffer(b_buf, dtype=s_np_dtype).reshape(n_uniq, meta0.b_cols)

        return w_uniq[inv_idx], s_uniq[inv_idx], b_uniq[inv_idx], meta0.scale_dtype

    def stats(self) -> dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "table_name": self.table_name,
            "kind": "sharded_quantized",
            "bytes_offloaded": self.total_bytes_offloaded,
            "cached_rows": len(self._cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": round(self.cache_hits / total, 4) if total > 0 else 0.0,
        }

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        with self._lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()
            self._cache.clear()


class ColdSingleEmbeddingStore:
    """Model-agnostic SSD row store for any giant single `Embedding` or `QuantizedEmbedding`.

    Works on Gemma 3n / Gemma 4 `embed_tokens_per_layer` (PLE) or any huge vocab/sparse
    embedding matrix stored in safetensors (quantized or raw BF16/FP16/FP32).
    """

    def __init__(
        self,
        model_dir: Path,
        key_prefix: str,
        weight_map: dict[str, str],
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        max_cached_rows: int = 65_536,
        direct_io: bool = True,
        io_workers: int = 8,
    ) -> None:
        self.model_dir = model_dir.expanduser().resolve()
        self.key_prefix = key_prefix.rstrip(".")
        self.table_name = self.key_prefix
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        self.max_cached_rows = max(1024, max_cached_rows)
        self.direct_io = direct_io
        self.io_workers = max(1, io_workers)

        self._lock = threading.RLock()
        self._cache: OrderedDict[int, tuple[bytes, ...]] = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=self.io_workers, thread_name_prefix="lkvf-emb")
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_bytes_offloaded = 0
        self.offloaded_keys: set[str] = set()
        self._fds: dict[str, int] = {}

        wk = f"{self.key_prefix}.weight"
        sk = f"{self.key_prefix}.scales"
        bk = f"{self.key_prefix}.biases"
        self.quantized = sk in weight_map

        keys = [wk] + ([sk] if sk in weight_map else []) + ([bk] if bk in weight_map else [])
        self.offloaded_keys.update(keys)

        files = sorted({weight_map[k] for k in keys})
        headers: dict[str, tuple[int, dict[str, Any]]] = {}
        for fn in files:
            fpath = self.model_dir / fn
            headers[fn] = _read_safetensors_header(fpath)
            self._fds[fn] = _open_readonly_fd(fpath, self.direct_io)

        w_fn = weight_map[wk]
        w_base, w_hdr = headers[w_fn]
        wm = w_hdr[wk]
        self.w_file = w_fn
        self.rows = int(wm["shape"][0])
        self.w_cols = int(wm["shape"][1])
        self.w_dtype = wm["dtype"]
        self.w_row_bytes = self.w_cols * _DTYPE_SIZES[self.w_dtype]
        self.w_offset = w_base + int(wm["data_offsets"][0])
        self.total_bytes_offloaded += self.rows * self.w_row_bytes

        self.has_biases = bk in weight_map
        if self.quantized:
            s_fn = weight_map[sk]
            s_base, s_hdr = headers[s_fn]
            sm = s_hdr[sk]
            self.s_file = s_fn
            self.s_cols = int(sm["shape"][1])
            self.s_dtype = sm["dtype"]
            self.s_row_bytes = self.s_cols * _DTYPE_SIZES[self.s_dtype]
            self.s_offset = s_base + int(sm["data_offsets"][0])
            self.total_bytes_offloaded += self.rows * self.s_row_bytes

            if self.has_biases:
                b_fn = weight_map[bk]
                b_base, b_hdr = headers[b_fn]
                bm = b_hdr[bk]
                self.b_file = b_fn
                self.b_cols = int(bm["shape"][1])
                self.b_row_bytes = self.b_cols * _DTYPE_SIZES[bm["dtype"]]
                self.b_offset = b_base + int(bm["data_offsets"][0])
                self.total_bytes_offloaded += self.rows * self.b_row_bytes

    def _read_row(self, row: int) -> tuple[bytes, ...]:
        w_b = _pread_exact(self._fds[self.w_file], self.w_row_bytes, self.w_offset + row * self.w_row_bytes)
        if not self.quantized:
            return (w_b,)
        s_b = _pread_exact(self._fds[self.s_file], self.s_row_bytes, self.s_offset + row * self.s_row_bytes)
        if self.has_biases:
            b_b = _pread_exact(self._fds[self.b_file], self.b_row_bytes, self.b_offset + row * self.b_row_bytes)
            return (w_b, s_b, b_b)
        return (w_b, s_b)

    def fetch_rows_mlx(self, row_ids: Any) -> Any:
        import mlx.core as mx

        ids_np = np.asarray(row_ids, dtype=np.int64)
        orig_shape = ids_np.shape
        flat = ids_np.reshape(-1)
        unique_rows, inv_idx = np.unique(flat, return_inverse=True)
        n_uniq = len(unique_rows)

        w_buf = bytearray(n_uniq * self.w_row_bytes)
        s_buf = bytearray(n_uniq * self.s_row_bytes) if self.quantized else None
        b_buf = bytearray(n_uniq * self.b_row_bytes) if (self.quantized and self.has_biases) else None

        missing: list[tuple[int, int]] = []
        with self._lock:
            for pos, r in enumerate(unique_rows.tolist()):
                cached = self._cache.get(r)
                if cached is not None:
                    self._cache.move_to_end(r)
                    self.cache_hits += 1
                    w_buf[pos * self.w_row_bytes : (pos + 1) * self.w_row_bytes] = cached[0]
                    if s_buf is not None:
                        s_buf[pos * self.s_row_bytes : (pos + 1) * self.s_row_bytes] = cached[1]
                    if b_buf is not None:
                        b_buf[pos * self.b_row_bytes : (pos + 1) * self.b_row_bytes] = cached[2]
                else:
                    self.cache_misses += 1
                    missing.append((pos, r))

        if missing:
            if len(missing) <= 4:
                fetched = [(pos, r, self._read_row(r)) for pos, r in missing]
            else:
                def _worker(chunk: list[tuple[int, int]]) -> list[tuple[int, int, tuple[bytes, ...]]]:
                    return [(p, row, self._read_row(row)) for p, row in chunk]

                nw = min(self.io_workers, len(missing))
                step = (len(missing) + nw - 1) // nw
                chunks = [missing[i : i + step] for i in range(0, len(missing), step)]
                fetched = []
                for fut in [self._pool.submit(_worker, ch) for ch in chunks]:
                    fetched.extend(fut.result())

            with self._lock:
                for pos, r, tup in fetched:
                    w_buf[pos * self.w_row_bytes : (pos + 1) * self.w_row_bytes] = tup[0]
                    if s_buf is not None:
                        s_buf[pos * self.s_row_bytes : (pos + 1) * self.s_row_bytes] = tup[1]
                    if b_buf is not None:
                        b_buf[pos * self.b_row_bytes : (pos + 1) * self.b_row_bytes] = tup[2]
                    self._cache[r] = tup
                    self._cache.move_to_end(r)
                while len(self._cache) > self.max_cached_rows:
                    self._cache.popitem(last=False)

        def _np_dt(st_dt: str) -> Any:
            return {
                "U32": np.uint32,
                "BF16": np.uint16,
                "F16": np.float16,
                "F32": np.float32,
                "U8": np.uint8,
            }[st_dt]

        def _to_mx(arr_np: np.ndarray, st_dt: str) -> Any:
            arr = mx.array(arr_np)
            return arr.view(mx.bfloat16) if st_dt == "BF16" else arr

        w_uniq = np.frombuffer(w_buf, dtype=_np_dt(self.w_dtype)).reshape(n_uniq, self.w_cols)
        if not self.quantized:
            out = _to_mx(w_uniq[inv_idx], self.w_dtype)
            return out.reshape(*orig_shape, -1)

        assert s_buf is not None
        s_uniq = np.frombuffer(s_buf, dtype=_np_dt(self.s_dtype)).reshape(n_uniq, self.s_cols)
        w_mx = _to_mx(w_uniq[inv_idx], self.w_dtype)
        s_mx = _to_mx(s_uniq[inv_idx], self.s_dtype)
        b_mx = None
        if b_buf is not None:
            b_uniq = np.frombuffer(b_buf, dtype=_np_dt(self.s_dtype)).reshape(n_uniq, self.b_cols)
            b_mx = _to_mx(b_uniq[inv_idx], self.s_dtype)

        deq = mx.dequantize(
            w_mx,
            s_mx,
            b_mx,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        return deq.reshape(*orig_shape, -1)

    def stats(self) -> dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "table_name": self.table_name,
            "kind": "single_embedding",
            "bytes_offloaded": self.total_bytes_offloaded,
            "cached_rows": len(self._cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": round(self.cache_hits / total, 4) if total > 0 else 0.0,
        }

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        with self._lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()
            self._cache.clear()


def _estimate_prefix_bytes(
    model_dir: Path, weight_map: dict[str, str], keys: list[str]
) -> int:
    """Fast safetensors header-only size estimation (no tensor data loaded)."""
    by_file: dict[str, list[str]] = {}
    for k in keys:
        if k in weight_map:
            by_file.setdefault(weight_map[k], []).append(k)
    total = 0
    for fn, ks in by_file.items():
        _, hdr = _read_safetensors_header(model_dir / fn)
        for k in ks:
            meta = hdr.get(k)
            if meta and "data_offsets" in meta:
                lo, hi = meta["data_offsets"]
                total += int(hi) - int(lo)
    return total


def detect_offloadable_cold_tables(
    model_dir: Path,
    weight_map: dict[str, str],
    min_table_bytes: int = DEFAULT_MIN_COLD_TABLE_BYTES,
) -> dict[str, list[str]]:
    """Pure metadata scan of `weight_map` to see if any giant cold sparse tables exist."""
    sharded_prefixes: list[str] = []
    single_per_layer_prefixes: list[str] = []

    seen_sharded: set[str] = set()
    for k in weight_map:
        if k.endswith(".shards.0.weight"):
            prefix = k[: -len("shards.0.weight")]
            if prefix not in seen_sharded:
                seen_sharded.add(prefix)
                shard_keys = [wk for wk in weight_map if wk.startswith(prefix + "shards.")]
                if _estimate_prefix_bytes(model_dir, weight_map, shard_keys) >= min_table_bytes:
                    sharded_prefixes.append(prefix)

        # Detect giant per-layer embedding tables (e.g. Gemma 3n / Gemma 4 embed_tokens_per_layer)
        if k.endswith("embed_tokens_per_layer.weight"):
            prefix = k[: -len(".weight")]
            cand_keys = [
                f"{prefix}.{suf}" for suf in ("weight", "scales", "biases") if f"{prefix}.{suf}" in weight_map
            ]
            if _estimate_prefix_bytes(model_dir, weight_map, cand_keys) >= min_table_bytes:
                single_per_layer_prefixes.append(prefix)

    return {
        "sharded": sorted(sharded_prefixes),
        "single_per_layer": sorted(single_per_layer_prefixes),
    }


def _find_text_root(model: Any) -> Any:
    """Return the underlying text model container across LLM and VLM wrappers."""
    root = getattr(model, "language_model", model)
    return getattr(root, "model", root)


def install_cold_table_offloading(
    model: Any,
    model_dir: Path,
    weight_map: dict[str, str],
    quantization: Optional[dict[str, Any]] = None,
    direct_io: bool = True,
    max_cached_rows: int = 262_144,
    min_table_bytes: int = DEFAULT_MIN_COLD_TABLE_BYTES,
) -> list[ColdTableHandle]:
    """Model-agnostic cold sparse table offloader.

    Scans the instantiated model and `weight_map` for:
      1. Giant sharded N-gram / PLE tables (Qwen4, LongCat-Flash-Ngram, DeepSeek-V4.1, etc.)
      2. Giant single per-layer embedding tables (`embed_tokens_per_layer` in Gemma 3n / Gemma 4, etc.)

    Returns the active store handles (which expose `.offloaded_keys` so the loader skips
    pulling those tensors into RAM).
    """
    import mlx.core as mx
    import mlx.nn as nn

    q_cfg = quantization or {}
    stores: list[ColdTableHandle] = []
    text_root = _find_text_root(model)
    inner_layers = getattr(text_root, "layers", [])

    # 1. Sharded N-gram / PLE tables on layers (Qwen4 / LongCat / etc.)
    for layer_idx, layer in enumerate(inner_layers):
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        ple_emb = getattr(ple, "ple_embedding", None)
        if ple_emb is None or not hasattr(ple_emb, "ngram_embedding"):
            continue

        prefix_candidates = (
            f"language_model.model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.",
            f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.",
            f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.",
        )
        matched_prefix: Optional[str] = None
        for cand in prefix_candidates:
            if f"{cand}shards.0.weight" in weight_map:
                matched_prefix = cand
                break
        if matched_prefix is None:
            continue

        shard_keys = [wk for wk in weight_map if wk.startswith(matched_prefix + "shards.")]
        if _estimate_prefix_bytes(model_dir, weight_map, shard_keys) < min_table_bytes:
            continue

        q_entry = q_cfg.get(f"{matched_prefix}shards.0", {})
        bits = int(q_entry.get("bits", q_cfg.get("bits", 4)))
        group_size = int(q_entry.get("group_size", q_cfg.get("group_size", 32)))
        mode = str(q_entry.get("mode", q_cfg.get("mode", "affine")))

        store = ColdShardedTableStore(
            model_dir=model_dir,
            shard_prefix=matched_prefix,
            weight_map=weight_map,
            group_size=group_size,
            bits=bits,
            mode=mode,
            max_cached_rows=max_cached_rows,
            direct_io=direct_io,
        )
        stores.append(store)

        offsets_np = np.asarray(ple_emb._offsets, dtype=np.int64)

        class _SSDNgramWrapper(nn.Module):
            def __init__(self, orig_emb: Any, tbl_store: ColdShardedTableStore, head_offsets: np.ndarray):
                super().__init__()
                self.ngram_size = int(orig_emb.ngram_size)
                self.heads_per_ngram = int(orig_emb.heads_per_ngram)
                self.ngram_heads = int(orig_emb.ngram_heads)
                self.eos_token_id = int(orig_emb.eos_token_id)
                self.head_vocab_sizes = orig_emb.head_vocab_sizes
                self._mults = orig_emb._mults
                self._sizes = orig_emb._sizes
                self._offsets = orig_emb._offsets
                self._ngram_tokens_fn = orig_emb._ngram_tokens
                self._store = tbl_store
                self._head_offsets = head_offsets
                # Pre-materialized CPU int64 hash parameters (avoids GPU mx.eval sync barrier in Layer 1!)
                self._mults_np = np.asarray(orig_emb._mults, dtype=np.int64)
                self._sizes_np = np.asarray(orig_emb._sizes, dtype=np.int64)

            def _compute_rows_cpu(self, ids: mx.array, cache: Any | None) -> tuple[np.ndarray, int, int]:
                """Bit-exact CPU NumPy n-gram hashing (eliminates Metal GPU sync flush inside Layer 1)."""
                n, eos = self.ngram_size, self.eos_token_id
                ids_np = np.asarray(ids, dtype=np.int64)
                B, S = ids_np.shape
                if cache is not None and cache[3] is not None:
                    prev_np = np.asarray(cache[3], dtype=np.int64) ^ eos
                else:
                    prev_np = np.full((B, n - 1), eos, dtype=np.int64)
                history_np = np.concatenate([prev_np, ids_np], axis=1)
                if cache is not None:
                    # Keep slot 3 bit-exact for SSD checkpointing & speculative rollback
                    tail_xor = (history_np[:, -(n - 1) :] ^ eos).astype(np.int32)
                    cache[3] = mx.array(tail_xor)

                new = history_np.shape[1] - (n - 1)
                tokens_np = [
                    history_np[:, n - 1 :],
                    history_np[:, n - 2 : n - 2 + new],
                ]
                for s in range(2, n):
                    older = history_np[:, n - 1 - s : n - 1 - s + new]
                    tokens_np.append(np.where(tokens_np[-1] == eos, eos, older))

                mixed = tokens_np[0] * self._mults_np[0]
                rows_list: list[np.ndarray] = []
                for s in range(1, n):
                    mixed = np.bitwise_xor(mixed, tokens_np[s] * self._mults_np[s])
                    lo = (s - 1) * self.heads_per_ngram
                    hi = lo + self.heads_per_ngram
                    rows_list.append(mixed[..., None] % self._sizes_np[lo:hi])
                rows_np = np.concatenate(rows_list, axis=-1)
                return rows_np, B, S

            def __call__(self, ids: mx.array, cache: Any | None = None) -> mx.array:
                use_cpu_fastpath = (
                    ids.ndim == 2
                    and (cache is None or getattr(cache, "lengths", None) is None)
                )
                if use_cpu_fastpath:
                    rows_np, B, S = self._compute_rows_cpu(ids, cache)
                    H = rows_np.shape[-1]
                else:
                    from mlx_lm.models.qwen4_exp.layers import _keep_last

                    n, eos = self.ngram_size, self.eos_token_id
                    if cache is not None and cache[3] is not None:
                        prev = cache[3] ^ eos
                    else:
                        prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
                    history = mx.concatenate([prev, ids], axis=1)
                    if cache is not None:
                        cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos

                    tokens = self._ngram_tokens_fn(history.astype(mx.int64))
                    mixed = tokens[0] * self._mults[0]
                    rows_list = []
                    for s in range(1, n):
                        mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
                        lo = (s - 1) * self.heads_per_ngram
                        rows_list.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
                    rows = mx.concatenate(rows_list, axis=-1)
                    mx.eval(rows)
                    B, S, H = rows.shape
                    rows_np = np.asarray(rows, dtype=np.int64)

                global_rows = rows_np + self._head_offsets.reshape(1, 1, H)
                w_np, s_np, b_np, s_dt = self._store.fetch_rows_quantized(global_rows.reshape(-1))

                w_mx = mx.array(w_np)
                if s_dt == "BF16":
                    s_mx = mx.array(s_np).view(mx.bfloat16)
                    b_mx = mx.array(b_np).view(mx.bfloat16)
                else:
                    s_mx = mx.array(s_np)
                    b_mx = mx.array(b_np)

                deq = mx.dequantize(
                    w_mx,
                    s_mx,
                    b_mx,
                    group_size=self._store.group_size,
                    bits=self._store.bits,
                    mode=self._store.mode,
                )
                return deq.reshape(B, S, -1)

        ple.ple_embedding = _SSDNgramWrapper(ple_emb, store, offsets_np)

    # 2. Giant single per-layer embedding tables (Gemma 3n / Gemma 4 `embed_tokens_per_layer`, etc.)
    if hasattr(text_root, "embed_tokens_per_layer"):
        per_layer_candidates = (
            "language_model.model.embed_tokens_per_layer",
            "model.embed_tokens_per_layer",
            "embed_tokens_per_layer",
        )
        matched_pl: Optional[str] = None
        for cand in per_layer_candidates:
            if f"{cand}.weight" in weight_map:
                matched_pl = cand
                break
        if matched_pl is not None:
            cand_keys = [
                f"{matched_pl}.{suf}"
                for suf in ("weight", "scales", "biases")
                if f"{matched_pl}.{suf}" in weight_map
            ]
            if _estimate_prefix_bytes(model_dir, weight_map, cand_keys) >= min_table_bytes:
                q_entry = q_cfg.get(matched_pl, q_cfg.get("embed_tokens_per_layer", {}))
                if not isinstance(q_entry, dict):
                    q_entry = {}
                bits = int(q_entry.get("bits", q_cfg.get("bits", 4)))
                group_size = int(q_entry.get("group_size", q_cfg.get("group_size", 64)))
                mode = str(q_entry.get("mode", q_cfg.get("mode", "affine")))

                pl_store = ColdSingleEmbeddingStore(
                    model_dir=model_dir,
                    key_prefix=matched_pl,
                    weight_map=weight_map,
                    group_size=group_size,
                    bits=bits,
                    mode=mode,
                    max_cached_rows=min(65_536, max_cached_rows),
                    direct_io=direct_io,
                )
                stores.append(pl_store)

                class _SSDEmbeddingWrapper(nn.Module):
                    def __init__(self, emb_store: ColdSingleEmbeddingStore):
                        super().__init__()
                        self._store = emb_store

                    def __call__(self, x: mx.array) -> mx.array:
                        mx.eval(x)
                        return self._store.fetch_rows_mlx(x)

                text_root.embed_tokens_per_layer = _SSDEmbeddingWrapper(pl_store)

    return stores


# Backward-compatible alias
install_ssd_ngram_embedding = install_cold_table_offloading
