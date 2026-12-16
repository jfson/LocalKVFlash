"""Tiered Hot-RAM <-> Cold-SSD Cache Scheduler with Exact-LRU and pressure guard."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from localkvflash.config import LFConfig, QuotaResolution, resolve_ssd_quota
from localkvflash.core.codecs import (
    CodecRegistry,
    LayerStateBundle,
    assemble_kv_layer_fast,
    pack_bundles,
    unpack_bundles_zerocopy,
)
from localkvflash.core.fingerprint import chain_block_hashes, hash_checkpoint_id
from localkvflash.core.hardware import (
    HardwareProfile,
    MemoryPressureLevel,
    get_memory_pressure,
    probe_disk,
    probe_hardware,
)
from localkvflash.core.radix_index import PrefixMatch, RadixIndex
from localkvflash.core.slab_store import RecordLocation, RecordType, SlabStore


def estimate_cache_bytes(prompt_cache: Sequence[Any]) -> int:
    """Recursively estimate resident memory bytes of a prompt_cache list."""
    total = 0

    def _walk(obj: Any) -> None:
        nonlocal total
        if obj is None:
            return
        if hasattr(obj, "nbytes"):
            total += int(obj.nbytes)
            return
        if isinstance(obj, (list, tuple)):
            for x in obj:
                _walk(x)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
            return
        if hasattr(obj, "caches"):
            _walk(obj.caches)
            return
        if hasattr(obj, "keys") and hasattr(obj, "values"):
            _walk(obj.keys)
            _walk(obj.values)
            return
        if hasattr(obj, "state"):
            _walk(obj.state)

    for lc in prompt_cache:
        _walk(lc)
    return total


@dataclass
class HotSessionEntry:
    session_id: str
    model_fp: str
    token_ids: list[int]
    prompt_cache: list[Any]
    ram_bytes: int
    persisted_block_ids: list[str] = field(default_factory=list)
    latest_ckpt_id: Optional[str] = None
    pinned: bool = False
    title: str = ""
    last_access_ts: float = field(default_factory=time.time)


@dataclass(frozen=True)
class RestoreResult:
    source: str  # "ram" | "ssd" | "miss"
    matched_tokens: int
    prompt_cache: Optional[list[Any]]
    io_seconds: float = 0.0
    decode_seconds: float = 0.0
    bytes_read: int = 0
    blocks_read: int = 0
    checkpoint_read: bool = False


@dataclass(frozen=True)
class PersistResult:
    new_blocks_written: int
    checkpoint_written: bool
    bytes_written: int
    kv_bytes_total: int
    state_bytes_total: int
    elapsed_seconds: float


class TieredCacheScheduler:
    """Coordinates Hot RAM pool, Exact-LRU eviction, background flushing, and SSD slab store."""

    def __init__(
        self,
        config: LFConfig,
        codec_registry: Optional[CodecRegistry] = None,
        on_ram_evict: Optional[Callable[[], None]] = None,
        as_mlx: bool = True,
    ) -> None:
        self.config = config
        self.as_mlx = as_mlx
        self.cache_dir = config.resolved_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.hardware: HardwareProfile = probe_hardware(self.cache_dir)
        self.codecs = codec_registry or CodecRegistry()
        self.index = RadixIndex(self.cache_dir)
        self.store = SlabStore(
            cache_dir=self.cache_dir,
            slab_size_mb=config.ssd.slab_size_mb,
            direct_io=config.ssd.direct_io,
            io_workers=config.ssd.io_workers,
        )
        self._on_ram_evict = on_ram_evict

        self._lock = threading.RLock()
        self._inference_lock = threading.Lock()
        self._hot_pool: OrderedDict[str, HotSessionEntry] = OrderedDict()
        self._bg_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lkvf-flush")
        self._bg_futures: list[Future[Any]] = []
        self._last_activity_ts: float = time.time()
        self._stop_idle_evt = threading.Event()
        self._idle_thread: Optional[threading.Thread] = None

        # Recover cleanly if a previous ephemeral run terminated abruptly
        self._ephemeral_marker = self.cache_dir / ".ephemeral.lock"
        if self._ephemeral_marker.exists():
            self.index.clear_all_cache_records()
            self.prune_unreferenced_slabs()
            try:
                self._ephemeral_marker.unlink()
            except OSError:
                pass
        if str(self.config.ssd.lifecycle).lower() == "ephemeral":
            try:
                self._ephemeral_marker.write_text(str(time.time()), encoding="utf-8")
            except OSError:
                pass

        # Background idle RAM reclaim watcher
        if int(self.config.memory.idle_ram_reclaim_seconds) > 0:
            self._idle_thread = threading.Thread(
                target=self._idle_reclaim_loop, name="lkvf-idle-reclaim", daemon=True
            )
            self._idle_thread.start()

    def _idle_reclaim_loop(self) -> None:
        ttl = max(5, int(self.config.memory.idle_ram_reclaim_seconds))
        while not self._stop_idle_evt.wait(timeout=min(15.0, ttl / 2.0)):
            if (time.time() - self._last_activity_ts) < ttl:
                continue
            with self._lock:
                has_hot = bool(self._hot_pool)
            if not has_hot:
                continue
            if self._inference_lock.acquire(blocking=False):
                try:
                    self.reclaim_all_hot_ram(persist=True)
                finally:
                    self._inference_lock.release()

    def touch_activity(self) -> None:
        self._last_activity_ts = time.time()

    def reclaim_all_hot_ram(self, persist: bool = True) -> int:
        """Flush and release all hot RAM sessions back to OS/Metal (zero idle RAM overhead)."""
        with self._lock:
            sids = list(self._hot_pool.keys())
        count = 0
        for sid in sids:
            if self.evict_hot_session(sid, persist=persist):
                count += 1
        return count

    @property
    def inference_lock(self) -> threading.Lock:
        """Session-level lock serializing active GPU inference against in-place mutations."""
        return self._inference_lock

    def hot_budget_bytes(self) -> int:
        base = int(self.hardware.total_ram_bytes * self.config.effective_hot_cache_ratio())
        if self.config.memory.evict_on_pressure:
            lvl = get_memory_pressure()
            if lvl == MemoryPressureLevel.CRITICAL:
                return 0
            if lvl == MemoryPressureLevel.WARN:
                return max(1, base // 2)
        return max(1, base)

    def current_hot_ram_bytes(self) -> int:
        with self._lock:
            return sum(e.ram_bytes for e in self._hot_pool.values())

    def resolve_quota(self) -> QuotaResolution:
        disk = probe_disk(self.cache_dir)
        return resolve_ssd_quota(
            cfg=self.config.ssd,
            disk=disk,
            current_used_bytes=self.store.total_disk_bytes(),
        )

    def get_hot_session(self, session_id: str) -> Optional[HotSessionEntry]:
        with self._lock:
            entry = self._hot_pool.get(session_id)
            if entry is not None:
                entry.last_access_ts = time.time()
                self._hot_pool.move_to_end(session_id)
            return entry

    def register_hot_session(
        self,
        session_id: str,
        model_fp: str,
        token_ids: Sequence[int],
        prompt_cache: list[Any],
        title: str = "",
        pinned: Optional[bool] = None,
    ) -> HotSessionEntry:
        """Register or update an active session in Hot RAM Pool and enforce memory watermark."""
        ram_bytes = estimate_cache_bytes(prompt_cache)
        with self._lock:
            existing = self._hot_pool.get(session_id)
            pin_flag = (
                pinned
                if pinned is not None
                else (existing.pinned if existing is not None else False)
            )
            entry = HotSessionEntry(
                session_id=session_id,
                model_fp=model_fp,
                token_ids=list(token_ids),
                prompt_cache=prompt_cache,
                ram_bytes=ram_bytes,
                persisted_block_ids=list(existing.persisted_block_ids) if existing else [],
                latest_ckpt_id=existing.latest_ckpt_id if existing else None,
                pinned=pin_flag,
                title=title or (existing.title if existing else session_id),
                last_access_ts=time.time(),
            )
            self._hot_pool[session_id] = entry
            self._hot_pool.move_to_end(session_id)

        self.enforce_memory_budget(protect_session_id=session_id)
        return entry

    def persist_session(
        self,
        session_id: str,
        boundary_kind: str = "turn_end",
        quant_mode: Optional[str] = None,
        gc_old_checkpoints: bool = True,
    ) -> PersistResult:
        """Flush all newly filled immutable 256-tok KV blocks + exact semantic checkpoint to SSD."""
        t0 = time.perf_counter()
        entry = self.get_hot_session(session_id)
        if entry is None:
            raise KeyError(f"Session {session_id!r} is not in hot RAM pool")

        quota = self.resolve_quota()
        if quota.effective_limit_bytes <= 0:
            return PersistResult(0, False, 0, 0, 0, time.perf_counter() - t0)

        qmode = quant_mode or self.config.effective_kv_quantization()
        block_tokens = self.config.ssd.block_tokens
        blocks, tail_tokens = chain_block_hashes(
            token_ids=entry.token_ids,
            block_tokens=block_tokens,
            model_fingerprint=entry.model_fp,
        )

        prompt_cache = entry.prompt_cache
        has_stateful = self.codecs.has_non_truncatable_layers(prompt_cache)

        new_blocks_written = 0
        bytes_written = 0
        block_ids: list[str] = []
        parent_id = "ROOT"
        kv_bytes_total = 0

        # 1. Persist every newly completed immutable 256-token KV block (globally deduplicated)
        for blk_id, start, end in blocks:
            block_ids.append(blk_id)
            existing_blk = self.index.get_kv_block(blk_id)
            if existing_blk is not None:
                kv_bytes_total += existing_blk.location.total_bytes
                parent_id = blk_id
                continue

            layer_bundles: list[LayerStateBundle] = []
            for l_idx, lc in enumerate(prompt_cache):
                if not self.codecs.is_cache_truncatable(lc):
                    continue
                codec = self.codecs.resolve(lc)
                bundle = codec.export_state(
                    layer_idx=l_idx,
                    cache_obj=lc,
                    quant_mode=qmode,
                    token_slice=(start, end),
                )
                layer_bundles.append(bundle)

            if layer_bundles:
                manifest, payload = pack_bundles(layer_bundles)
                self._enforce_ssd_quota(len(payload) + 8192)
                loc = self.store.append_record(
                    channel="kv",
                    record_id=blk_id,
                    model_fp=entry.model_fp,
                    record_type=RecordType.KV_BLOCK,
                    token_start=start,
                    token_count=end - start,
                    manifest=manifest,
                    payload=payload,
                )
                self.index.put_kv_block(
                    block_id=blk_id,
                    model_fp=entry.model_fp,
                    parent_id=parent_id,
                    token_count=end - start,
                    location=loc,
                    pinned=entry.pinned,
                )
                new_blocks_written += 1
                bytes_written += loc.total_bytes
                kv_bytes_total += loc.total_bytes
            parent_id = blk_id

        # 2. Persist semantic Checkpoint: all non-truncatable layers (SSM/PLE/SWA) + exact tail KV
        prefix_block_id = block_ids[-1] if block_ids else "ROOT"
        full_tokens_covered = len(blocks) * block_tokens
        need_ckpt = has_stateful or len(tail_tokens) > 0
        ckpt_written = False
        ckpt_id: Optional[str] = None
        state_bytes_total = 0

        if need_ckpt and len(entry.token_ids) > 0:
            ckpt_id = hash_checkpoint_id(
                prefix_block_hash=prefix_block_id,
                tail_token_ids=tail_tokens,
                total_tokens=len(entry.token_ids),
                model_fingerprint=entry.model_fp,
            )
            existing_ckpt = self.index.get_checkpoint(ckpt_id)
            if existing_ckpt is not None:
                state_bytes_total = existing_ckpt.location.total_bytes
            else:
                ckpt_bundles: list[LayerStateBundle] = []
                for l_idx, lc in enumerate(prompt_cache):
                    codec = self.codecs.resolve(lc)
                    if not self.codecs.is_cache_truncatable(lc):
                        ckpt_bundles.append(
                            codec.export_state(layer_idx=l_idx, cache_obj=lc, quant_mode="none")
                        )
                    elif len(tail_tokens) > 0:
                        # Store exact tail slice [full_tokens_covered : len(token_ids)] for 100% restart hit
                        ckpt_bundles.append(
                            codec.export_state(
                                layer_idx=l_idx,
                                cache_obj=lc,
                                quant_mode=qmode,
                                token_slice=(full_tokens_covered, len(entry.token_ids)),
                            )
                        )
                if ckpt_bundles:
                    manifest, payload = pack_bundles(ckpt_bundles)
                    manifest["tail_start"] = full_tokens_covered
                    manifest["total_tokens"] = len(entry.token_ids)
                    self._enforce_ssd_quota(len(payload) + 8192)
                    loc = self.store.append_record(
                        channel="st",
                        record_id=ckpt_id,
                        model_fp=entry.model_fp,
                        record_type=RecordType.STATE_CHECKPOINT,
                        token_start=full_tokens_covered,
                        token_count=len(tail_tokens),
                        manifest=manifest,
                        payload=payload,
                    )
                    self.index.put_checkpoint(
                        ckpt_id=ckpt_id,
                        model_fp=entry.model_fp,
                        prefix_block_id=prefix_block_id,
                        total_tokens=len(entry.token_ids),
                        tail_token_ids=tail_tokens,
                        boundary_kind=boundary_kind,
                        session_id=session_id,
                        location=loc,
                        pinned=entry.pinned,
                    )
                    ckpt_written = True
                    bytes_written += loc.total_bytes
                    state_bytes_total = loc.total_bytes

            if gc_old_checkpoints and ckpt_id is not None and boundary_kind != "system_prompt":
                self.index.gc_superseded_checkpoints(session_id=session_id, keep_ckpt_id=ckpt_id)

        with self._lock:
            entry.persisted_block_ids = block_ids
            entry.latest_ckpt_id = ckpt_id

        self.index.upsert_session(
            session_id=session_id,
            model_fp=entry.model_fp,
            total_tokens=len(entry.token_ids),
            latest_ckpt_id=ckpt_id,
            block_ids=block_ids,
            tail_token_ids=tail_tokens,
            kv_bytes=kv_bytes_total,
            state_bytes=state_bytes_total,
            location="ram",
            title=entry.title,
            pinned=entry.pinned,
        )

        return PersistResult(
            new_blocks_written=new_blocks_written,
            checkpoint_written=ckpt_written,
            bytes_written=bytes_written,
            kv_bytes_total=kv_bytes_total,
            state_bytes_total=state_bytes_total,
            elapsed_seconds=time.perf_counter() - t0,
        )

    def persist_session_async(
        self,
        session_id: str,
        boundary_kind: str = "turn_end",
        quant_mode: Optional[str] = None,
    ) -> Future[PersistResult]:
        """Schedule background persistence on the dedicated I/O worker."""
        fut = self._bg_pool.submit(
            self.persist_session,
            session_id,
            boundary_kind,
            quant_mode,
        )
        self._bg_futures = [f for f in self._bg_futures if not f.done()]
        self._bg_futures.append(fut)
        return fut

    def wait_background_flushes(self) -> None:
        for f in list(self._bg_futures):
            f.result()
        self._bg_futures.clear()

    def restore_prefix(
        self,
        session_id: str,
        model_fp: str,
        token_ids: Sequence[int],
        make_empty_cache_fn: Callable[[], list[Any]],
        requires_checkpoint: Optional[bool] = None,
    ) -> RestoreResult:
        """Restore longest matching prefix from Hot RAM Pool or Cold SSD Slabs."""
        # 1. Hot RAM hit check for exact session continuation
        hot = self.get_hot_session(session_id)
        if hot is not None and hot.model_fp == model_fp:
            if (
                len(hot.token_ids) > 0
                and len(hot.token_ids) <= len(token_ids)
                and list(token_ids[: len(hot.token_ids)]) == hot.token_ids
            ):
                self.index.record_stat("ram_hits", 1.0)
                self.index.record_stat("saved_prefill_tokens", float(len(hot.token_ids)))
                return RestoreResult(
                    source="ram",
                    matched_tokens=len(hot.token_ids),
                    prompt_cache=hot.prompt_cache,
                )

        # 2. Cold SSD Radix & Checkpoint lookup
        empty_cache = make_empty_cache_fn()
        need_ckpt = (
            requires_checkpoint
            if requires_checkpoint is not None
            else self.codecs.has_non_truncatable_layers(empty_cache)
        )
        match: PrefixMatch = self.index.match_prefix(
            model_fp=model_fp,
            token_ids=token_ids,
            block_tokens=self.config.ssd.block_tokens,
            requires_checkpoint=need_ckpt,
        )
        if match.matched_tokens == 0:
            self.index.record_stat("cache_misses", 1.0)
            return RestoreResult(source="miss", matched_tokens=0, prompt_cache=empty_cache)

        # 3. Coalesced concurrent batch pread from SlabStore
        locs: list[RecordLocation] = [b.location for b in match.matched_blocks]
        if match.checkpoint is not None:
            locs.append(match.checkpoint.location)

        t_io0 = time.perf_counter()
        records = self.store.read_records_batch(locs, verify_crc=True, concurrent=True)
        io_sec = time.perf_counter() - t_io0
        bytes_read = sum(loc.total_bytes for loc in locs)

        # 4. Zero-copy unpack & pre-allocated fast assembly per layer (Phase 2B)
        t_dec0 = time.perf_counter()
        n_blocks = len(match.matched_blocks)
        block_records = records[:n_blocks]
        ckpt_record = records[n_blocks] if match.checkpoint is not None else None

        per_layer_kv_bundles: dict[int, list[LayerStateBundle]] = {}
        for rec in block_records:
            bundles = unpack_bundles_zerocopy(rec.manifest, rec.payload)
            for bundle in bundles:
                per_layer_kv_bundles.setdefault(bundle.layer_idx, []).append(bundle)

        # Apply checkpoint (non-truncatable states + optional tail KV slice)
        if ckpt_record is not None:
            ckpt_bundles = unpack_bundles_zerocopy(ckpt_record.manifest, ckpt_record.payload)
            for bundle in ckpt_bundles:
                if bundle.can_truncate:
                    per_layer_kv_bundles.setdefault(bundle.layer_idx, []).append(bundle)
                else:
                    codec = self.codecs.get_by_name(bundle.codec_name)
                    empty_cache[bundle.layer_idx] = codec.import_state(
                        bundle, target_cache=empty_cache[bundle.layer_idx], as_mlx=self.as_mlx
                    )

        # Assemble all truncatable KV layers in one pre-allocated contiguous pass (no mx.concatenate!)
        for l_idx, b_list in per_layer_kv_bundles.items():
            empty_cache[l_idx] = assemble_kv_layer_fast(
                bundles=b_list,
                registry=self.codecs,
                target_template=empty_cache[l_idx],
                as_mlx=self.as_mlx,
            )

        dec_sec = time.perf_counter() - t_dec0

        self.index.record_stat("ssd_hits", 1.0)
        self.index.record_stat("saved_prefill_tokens", float(match.matched_tokens))
        self.index.record_stat("ssd_bytes_read", float(bytes_read))

        # Promote restored session into Hot RAM pool
        self.register_hot_session(
            session_id=session_id,
            model_fp=model_fp,
            token_ids=token_ids[: match.matched_tokens],
            prompt_cache=empty_cache,
        )

        return RestoreResult(
            source="ssd",
            matched_tokens=match.matched_tokens,
            prompt_cache=empty_cache,
            io_seconds=io_sec,
            decode_seconds=dec_sec,
            bytes_read=bytes_read,
            blocks_read=n_blocks,
            checkpoint_read=(ckpt_record is not None),
        )

    def evict_hot_session(self, session_id: str, persist: bool = True) -> bool:
        """Move a session out of Hot RAM pool (persisting to SSD first) and reclaim Metal memory."""
        with self._lock:
            entry = self._hot_pool.get(session_id)
            if entry is None:
                return False

        if persist and len(entry.token_ids) > 0:
            self.persist_session(session_id, boundary_kind="evict")

        with self._lock:
            removed = self._hot_pool.pop(session_id, None)

        if removed is not None:
            sess = self.index.get_session(session_id)
            if sess is not None:
                self.index.upsert_session(
                    session_id=session_id,
                    model_fp=sess.model_fp,
                    total_tokens=sess.total_tokens,
                    latest_ckpt_id=sess.latest_ckpt_id,
                    block_ids=sess.block_ids,
                    tail_token_ids=sess.tail_token_ids,
                    kv_bytes=sess.kv_bytes,
                    state_bytes=sess.state_bytes,
                    location="ssd",
                    title=sess.title,
                    pinned=sess.pinned,
                )
            # Drop reference before invoking MLX Metal cache clear
            del removed
            if self._on_ram_evict is not None:
                self._on_ram_evict()
            return True
        return False

    def enforce_memory_budget(self, protect_session_id: Optional[str] = None) -> list[str]:
        """Evict coldest hot sessions to SSD until Hot RAM usage is within watermark."""
        budget = self.hot_budget_bytes()
        evicted: list[str] = []

        while True:
            with self._lock:
                used = sum(e.ram_bytes for e in self._hot_pool.values())
                if used <= budget:
                    break
                # Pick coldest eligible session (LRU head)
                victim_id: Optional[str] = None
                for sid in self._hot_pool.keys():
                    if sid != protect_session_id:
                        victim_id = sid
                        break
                if victim_id is None:
                    break
            if self.evict_hot_session(victim_id, persist=True):
                evicted.append(victim_id)
            else:
                break

        return evicted

    def evict_all_hot(self, persist: bool = True) -> int:
        """Evict all hot RAM sessions (optionally persisting to SSD first) to reclaim 100% cache RAM."""
        with self._lock:
            sids = list(self._hot_pool.keys())
        count = 0
        for sid in sids:
            if self.evict_hot_session(sid, persist=persist):
                count += 1
        return count

    def evict_other_hot_sessions(
        self, keep_session_id: Optional[str] = None, persist: bool = True
    ) -> int:
        """Flush and evict all hot RAM sessions except ``keep_session_id`` (P2 memory guard)."""
        with self._lock:
            sids = [sid for sid in self._hot_pool.keys() if sid != keep_session_id]
        count = 0
        for sid in sids:
            if self.evict_hot_session(sid, persist=persist):
                count += 1
        return count

    def prepare_for_prefill(
        self,
        session_id: str,
        incoming_prefill_tokens: int,
        *,
        long_prefill_threshold: int = 2048,
    ) -> dict[str, Any]:
        """Proactively reclaim idle hot RAM before large prefills or under OS memory pressure (P2).

        Prevents multi-session hot KV caches from pushing unified memory into macOS swap
        when an Agent sends a 16K–64K prompt with large Metal temporary activations.
        """
        lvl = get_memory_pressure()
        should_reclaim = (
            (self.config.memory.evict_on_pressure and lvl != MemoryPressureLevel.NORMAL)
            or incoming_prefill_tokens >= long_prefill_threshold
        )
        evicted = 0
        if should_reclaim:
            evicted = self.evict_other_hot_sessions(keep_session_id=session_id, persist=True)
            if self._on_ram_evict is not None:
                self._on_ram_evict()
        return {
            "pressure": lvl.value,
            "evicted_sessions": evicted,
            "reclaimed": should_reclaim,
        }

    def post_turn_pressure_guard(self, session_id: str, *, persisted: bool) -> int:
        """After a turn completes under WARN/CRITICAL pressure, release RAM back to OS/Metal."""
        if not self.config.memory.evict_on_pressure:
            return 0
        lvl = get_memory_pressure()
        if lvl == MemoryPressureLevel.NORMAL:
            return 0
        evicted = self.evict_other_hot_sessions(keep_session_id=session_id, persist=True)
        if lvl == MemoryPressureLevel.CRITICAL and persisted:
            # Session is already safely persisted on SSD; release its Hot RAM too.
            if self.evict_hot_session(session_id, persist=False):
                evicted += 1
        if self._on_ram_evict is not None:
            self._on_ram_evict()
        return evicted

    def _enforce_ssd_quota(self, incoming_bytes: int) -> int:
        """Ensure physical SSD usage never exceeds dynamic effective limit; auto-compacts if fragmented."""
        quota = self.resolve_quota()
        disk_used = self.store.total_disk_bytes()
        if disk_used + incoming_bytes <= quota.effective_limit_bytes:
            return 0
        need = (disk_used + incoming_bytes) - quota.effective_limit_bytes
        self.index.evict_lru_records(need)
        freed = self.prune_unreferenced_slabs()

        # If evicted records were scattered across partially-live slabs, auto-compact to guarantee hard cap
        if self.store.total_disk_bytes() + incoming_bytes > quota.effective_limit_bytes:
            _, compacted_freed = self.compact_slabs(dead_ratio_threshold=0.25)
            freed += compacted_freed
        return freed

    def prune_unreferenced_slabs(self) -> int:
        """Delete any slab files that no longer have live references in SQLite index."""
        referenced = set(self.index.find_referenced_slabs())
        freed = 0
        for slab_id, _ in self.store.list_slabs():
            if slab_id not in referenced:
                freed += self.store.delete_slab(slab_id)
        return freed

    def compact_slabs(self, dead_ratio_threshold: float = 0.50) -> tuple[int, int]:
        """Compact fragmented slabs whose dead space exceeds `dead_ratio_threshold`.

        Migrates remaining live records to fresh slabs, updates SQLite pointers, and unlinks old slabs.
        Returns: (compacted_slab_count, net_bytes_reclaimed).
        """
        live_map = self.index.live_bytes_by_slab()
        compacted = 0
        reclaimed = 0

        for slab_id, file_size in list(self.store.list_slabs()):
            if file_size <= 0:
                continue
            live_b = live_map.get(slab_id, 0)
            if live_b == 0:
                reclaimed += self.store.delete_slab(slab_id)
                compacted += 1
                continue
            dead_ratio = 1.0 - (live_b / file_size)
            if dead_ratio < dead_ratio_threshold:
                continue

            blocks, ckpts = self.index.get_records_in_slab(slab_id)
            channel = slab_id.split("_", 1)[0]
            # Force new slab allocation if this slab is currently active
            with self.store._lock:
                cur = self.store._active_slabs.get(channel)
                if cur is not None and cur[0] == slab_id:
                    del self.store._active_slabs[channel]

            migrated_bytes = 0
            for blk in blocks:
                rec = self.store.read_record(blk.location, verify_crc=True)
                new_loc = self.store.append_record(
                    channel="kv",
                    record_id=blk.block_id,
                    model_fp=blk.model_fp,
                    record_type=RecordType.KV_BLOCK,
                    token_start=rec.token_start,
                    token_count=rec.token_count,
                    manifest=rec.manifest,
                    payload=rec.payload,
                )
                self.index.relocate_kv_block(blk.block_id, new_loc)
                migrated_bytes += new_loc.total_bytes

            for ck in ckpts:
                rec = self.store.read_record(ck.location, verify_crc=True)
                new_loc = self.store.append_record(
                    channel="st",
                    record_id=ck.ckpt_id,
                    model_fp=ck.model_fp,
                    record_type=RecordType.STATE_CHECKPOINT,
                    token_start=rec.token_start,
                    token_count=rec.token_count,
                    manifest=rec.manifest,
                    payload=rec.payload,
                )
                self.index.relocate_checkpoint(ck.ckpt_id, new_loc)
                migrated_bytes += new_loc.total_bytes

            deleted_bytes = self.store.delete_slab(slab_id)
            reclaimed += max(0, deleted_bytes - migrated_bytes)
            compacted += 1

        return compacted, reclaimed

    def status_snapshot(self) -> dict[str, Any]:
        """Return a structured status dictionary for CLI / HTTP / WebUI."""
        quota = self.resolve_quota()
        kv_live, st_live = self.index.live_ssd_bytes()
        stats = self.index.get_stats()
        ram_hits = stats.get("ram_hits", 0.0)
        ssd_hits = stats.get("ssd_hits", 0.0)
        misses = stats.get("cache_misses", 0.0)
        total_req = ram_hits + ssd_hits + misses
        hit_rate = ((ram_hits + ssd_hits) / total_req) if total_req > 0 else 0.0

        with self._lock:
            hot_count = len(self._hot_pool)
            hot_bytes = sum(e.ram_bytes for e in self._hot_pool.values())

        return {
            "ram_total_bytes": self.hardware.total_ram_bytes,
            "ram_hot_used_bytes": hot_bytes,
            "ram_hot_budget_bytes": self.hot_budget_bytes(),
            "ram_hot_sessions": hot_count,
            "memory_pressure": get_memory_pressure().name,
            "ssd_cache_dir": str(self.cache_dir),
            "ssd_disk_used_bytes": self.store.total_disk_bytes(),
            "ssd_live_kv_bytes": kv_live,
            "ssd_live_state_bytes": st_live,
            "ssd_pinned_bytes": self.index.pinned_ssd_bytes(),
            "ssd_quota_mode": quota.mode,
            "ssd_quota_base_bytes": quota.soft_base_bytes,
            "ssd_quota_effective_bytes": quota.effective_limit_bytes,
            "ssd_quota_max_safe_bytes": quota.max_safe_limit_bytes,
            "ssd_quota_min_floor_bytes": getattr(quota, "min_floor_bytes", 12 * (1024**3)),
            "ssd_quota_max_pct": int(round(self.config.ssd.max_quota_ratio * 100)),
            "ssd_lifecycle": self.config.ssd.lifecycle,
            "ssd_disk_free_bytes": quota.disk_free_bytes,
            "ssd_reserve_bytes": quota.reserve_bytes,
            "ssd_direct_io_active": self.store.direct_io_active,
            "slab_count": len(self.store.list_slabs()),
            "ram_hits": int(ram_hits),
            "ssd_hits": int(ssd_hits),
            "cache_misses": int(misses),
            "hit_rate": hit_rate,
            "saved_prefill_tokens": int(stats.get("saved_prefill_tokens", 0.0)),
            "ssd_bytes_read": int(stats.get("ssd_bytes_read", 0.0)),
        }

    def cleanup_on_exit(self, lifecycle_override: Optional[str] = None) -> int:
        """Apply zero-footprint SSD cleanup policy on process shutdown; returns bytes freed."""
        mode = (lifecycle_override or self.config.ssd.lifecycle or "pin_only").strip().lower()
        freed = 0
        if mode == "ephemeral":
            self.index.clear_all_cache_records()
            freed += self.prune_unreferenced_slabs()
            # Remove any remaining slab files cleanly
            for slab_id, _ in list(self.store.list_slabs()):
                freed += self.store.delete_slab(slab_id)
        elif mode == "pin_only":
            self.index.clear_unpinned_all()
            freed += self.prune_unreferenced_slabs()
            _, c_freed = self.compact_slabs(dead_ratio_threshold=0.35)
            freed += c_freed
        if self._ephemeral_marker.exists():
            try:
                self._ephemeral_marker.unlink()
            except OSError:
                pass
        return freed

    def close(self, run_lifecycle_cleanup: bool = False) -> None:
        self._stop_idle_evt.set()
        self.wait_background_flushes()
        if run_lifecycle_cleanup:
            self.cleanup_on_exit()
        self._bg_pool.shutdown(wait=True)
        self.store.close()
        self.index.close()
        if run_lifecycle_cleanup and (self.config.ssd.lifecycle or "").strip().lower() == "ephemeral":
            from pathlib import Path as _Path

            for suffix in ("", "-wal", "-shm"):
                p = _Path(f"{self.index.db_path}{suffix}")
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
