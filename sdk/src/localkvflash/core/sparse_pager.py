"""MFlashKV-inspired Global Block Exact-LRU Pool + Sparse Indexer SSD Pager (Phase 2D / P3-3).

Implements two key mechanisms inspired by MiniMax MFlashKV (`arXiv:2612.09588`) adapted
for personal-computer single-node execution:

1. **GlobalBlockLRUPool**:
   - Shares one unified Exact-LRU RAM pool across all layers & sessions instead of
     isolated per-session partitions, pinning Attention Sink / System Prompt prefix blocks
     permanently in RAM while evicting cold middle blocks to SSD first.
2. **SparseIndexBlockPager**:
   - Designed for Sparse-Indexer open-source models (DeepSeek DSA, Qwen4 QSA `indexer_budget=2048`,
     GLM-MoE-DSA, MiniMax-M4 MSA2). Given Top-K selected block IDs from an attention indexer,
     fetches only missing blocks from `SlabStore` via coalesced concurrent `pread` and
     warms them into `GlobalBlockLRUPool` — enabling single-session 256K~1M context on
     16GB/24GB personal computers.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from localkvflash.core.slab_store import RecordLocation, SlabRecord, SlabStore


@dataclass
class CachedBlockEntry:
    block_key: str  # e.g. f"{layer_idx}:{block_id}"
    payload: Any
    nbytes: int
    is_sink: bool = False
    last_access_ts: float = field(default_factory=time.time)


@dataclass(frozen=True)
class SparseFetchStats:
    requested_blocks: int
    ram_hits: int
    ssd_fetches: int
    bytes_read: int
    io_seconds: float


class GlobalBlockLRUPool:
    """Global Exact-LRU RAM pool with permanent Attention-Sink / System-Prompt pinning."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(1, int(max_bytes))
        self._lock = threading.RLock()
        self._sinks: dict[str, CachedBlockEntry] = {}
        self._lru: OrderedDict[str, CachedBlockEntry] = OrderedDict()
        self._used_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    @property
    def sink_count(self) -> int:
        with self._lock:
            return len(self._sinks)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

    def get(self, block_key: str) -> Optional[Any]:
        with self._lock:
            sink = self._sinks.get(block_key)
            if sink is not None:
                sink.last_access_ts = time.time()
                self.hits += 1
                return sink.payload
            entry = self._lru.get(block_key)
            if entry is not None:
                entry.last_access_ts = time.time()
                self._lru.move_to_end(block_key)
                self.hits += 1
                return entry.payload
            self.misses += 1
            return None

    def put(self, block_key: str, payload: Any, nbytes: int, is_sink: bool = False) -> list[str]:
        """Insert a block into the global pool (or pin as Sink); returns evicted block keys."""
        evicted: list[str] = []
        now = time.time()
        with self._lock:
            # Remove previous occurrence if updating
            if block_key in self._sinks:
                self._used_bytes -= self._sinks.pop(block_key).nbytes
            elif block_key in self._lru:
                self._used_bytes -= self._lru.pop(block_key).nbytes

            entry = CachedBlockEntry(
                block_key=block_key,
                payload=payload,
                nbytes=max(0, int(nbytes)),
                is_sink=is_sink,
                last_access_ts=now,
            )
            if is_sink:
                self._sinks[block_key] = entry
                self._used_bytes += entry.nbytes
            else:
                self._lru[block_key] = entry
                self._lru.move_to_end(block_key)
                self._used_bytes += entry.nbytes

            # Exact-LRU eviction over non-sink entries only
            while self._used_bytes > self.max_bytes and self._lru:
                oldest_key, oldest = self._lru.popitem(last=False)
                self._used_bytes -= oldest.nbytes
                self.evictions += 1
                evicted.append(oldest_key)

        return evicted

    def warm_from_prefill(
        self,
        blocks: Sequence[tuple[str, Any, int, bool]],
    ) -> list[str]:
        """Proactively warm the global pool with prefill-selected blocks (MFlashKV warm-up)."""
        evicted: list[str] = []
        for key, payload, nbytes, is_sink in blocks:
            evicted.extend(self.put(key, payload, nbytes, is_sink=is_sink))
        return evicted

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_bytes": self.max_bytes,
                "used_bytes": self._used_bytes,
                "sink_blocks": len(self._sinks),
                "lru_blocks": len(self._lru),
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": round(self.hit_rate, 4),
            }


class SparseIndexBlockPager:
    """On-demand Top-K sparse KV block pager backed by GlobalBlockLRUPool + SlabStore."""

    def __init__(
        self,
        store: SlabStore,
        ram_pool: GlobalBlockLRUPool,
        decode_record_fn: Optional[Callable[[SlabRecord], Any]] = None,
    ) -> None:
        self.store = store
        self.ram_pool = ram_pool
        self._decode = decode_record_fn or (lambda rec: rec.payload)

    def fetch_selected_blocks(
        self,
        selected_keys: Sequence[str],
        location_map: dict[str, RecordLocation],
        sink_keys: Optional[set[str]] = None,
    ) -> tuple[dict[str, Any], SparseFetchStats]:
        """Fetch Top-K indexer-selected blocks from RAM pool or coalesced SSD pread."""
        sinks = sink_keys or set()
        results: dict[str, Any] = {}
        missing_keys: list[str] = []
        missing_locs: list[RecordLocation] = []
        ram_hits = 0

        for key in selected_keys:
            cached = self.ram_pool.get(key)
            if cached is not None:
                results[key] = cached
                ram_hits += 1
            elif key in location_map:
                missing_keys.append(key)
                missing_locs.append(location_map[key])

        io_sec = 0.0
        bytes_read = 0
        if missing_locs:
            t0 = time.perf_counter()
            records = self.store.read_records_batch(missing_locs, verify_crc=False)
            io_sec = time.perf_counter() - t0
            for key, loc, rec in zip(missing_keys, missing_locs, records):
                bytes_read += loc.total_bytes
                obj = self._decode(rec)
                nbytes = int(getattr(obj, "nbytes", len(rec.payload)))
                self.ram_pool.put(key, obj, nbytes=nbytes, is_sink=(key in sinks))
                results[key] = obj

        stats = SparseFetchStats(
            requested_blocks=len(selected_keys),
            ram_hits=ram_hits,
            ssd_fetches=len(missing_locs),
            bytes_read=bytes_read,
            io_seconds=io_sec,
        )
        return results, stats
