"""Tests for 4 KiB page-aligned SlabStore, CRC verification, and coalesced concurrent pread."""

import os
import platform
from pathlib import Path

import pytest

from localkvflash.core.slab_store import PAGE_SIZE, RecordType, SlabStore


def test_slab_4k_alignment_and_batch_read(tmp_path: Path):
    store = SlabStore(cache_dir=tmp_path, slab_size_mb=4, direct_io=True, io_workers=4)
    try:
        locs = []
        payloads = []
        fp = "a" * 64
        for i in range(12):
            rec_id = f"{i:064x}"
            payload = os.urandom(37_123 + i * 111)  # intentionally unaligned sizes
            payloads.append(payload)
            loc = store.append_record(
                channel="kv",
                record_id=rec_id,
                model_fp=fp,
                record_type=RecordType.KV_BLOCK,
                token_start=i * 256,
                token_count=256,
                manifest={"idx": i, "tag": "test"},
                payload=payload,
            )
            assert loc.offset % PAGE_SIZE == 0
            assert loc.total_bytes % PAGE_SIZE == 0
            locs.append(loc)

        if platform.system() == "Darwin":
            assert store.direct_io_active

        # Read out-of-order batch and ensure input order & payload integrity are preserved
        shuffled_indices = [11, 0, 5, 2, 9, 1, 8, 3, 7, 4, 10, 6]
        batch_locs = [locs[i] for i in shuffled_indices]
        recs = store.read_records_batch(batch_locs, verify_crc=True, concurrent=True)
        assert len(recs) == len(shuffled_indices)
        for orig_idx, rec in zip(shuffled_indices, recs):
            assert rec.manifest["idx"] == orig_idx
            assert rec.token_start == orig_idx * 256
            assert rec.payload == payloads[orig_idx]
    finally:
        store.close()


def test_slab_crc_corruption_detected(tmp_path: Path):
    store = SlabStore(cache_dir=tmp_path, slab_size_mb=4, direct_io=False)
    try:
        loc = store.append_record(
            channel="st",
            record_id="b" * 64,
            model_fp="c" * 64,
            record_type=RecordType.STATE_CHECKPOINT,
            token_start=0,
            token_count=100,
            manifest={"ok": True},
            payload=b"hello-world" * 1024,
        )
        # Corrupt one byte inside the payload page
        slab_file = tmp_path / "slabs" / f"{loc.slab_id}.lkvf"
        data = bytearray(slab_file.read_bytes())
        data[PAGE_SIZE * 2 + 10] ^= 0xFF
        slab_file.write_bytes(bytes(data))

        with pytest.raises(ValueError, match="CRC32 mismatch"):
            store.read_record(loc, verify_crc=True)
    finally:
        store.close()


def test_slab_rollover_and_delete(tmp_path: Path):
    # Force rollover with 4 MiB slab limit and ~2.2 MiB records
    store = SlabStore(cache_dir=tmp_path, slab_size_mb=4, direct_io=False)
    try:
        big = b"\x5a" * (2_200_000)
        loc1 = store.append_record("kv", "1" * 64, "f" * 64, RecordType.KV_BLOCK, 0, 256, {}, big)
        loc2 = store.append_record("kv", "2" * 64, "f" * 64, RecordType.KV_BLOCK, 256, 256, {}, big)
        assert loc1.slab_id != loc2.slab_id
        assert len(store.list_slabs()) == 2

        freed = store.delete_slab(loc1.slab_id)
        assert freed >= len(big)
        assert len(store.list_slabs()) == 1
    finally:
        store.close()
