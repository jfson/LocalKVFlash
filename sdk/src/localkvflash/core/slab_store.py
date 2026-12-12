"""4 KiB page-aligned Slab/Pack storage engine with macOS F_NOCACHE and coalesced concurrent pread."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Optional, Sequence

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

PAGE_SIZE = 4096
MAGIC = b"LKVF"
FORMAT_VERSION = 1

# Header layout packed into the first 104 bytes of a 4 KiB-aligned header page:
#   4s  magic ("LKVF")
#   H   version (1)
#   B   record_type (1=KV_BLOCK, 2=STATE_CHECKPOINT, 3=TAIL_KV)
#   B   flags (reserved)
#   I   manifest_len (unpadded JSON bytes)
#   Q   payload_len (unpadded raw payload bytes)
#   I   header_crc32 (CRC32 over header bytes with this field zeroed)
#   I   payload_crc32 (CRC32 over manifest_bytes + payload_bytes)
#   32s record_id_bytes (SHA256 digest)
#   32s model_fp_bytes (SHA256 digest)
#   Q   token_start
#   I   token_count
_HEADER_STRUCT = struct.Struct("<4sHBBIQII32s32sQI")
assert _HEADER_STRUCT.size <= PAGE_SIZE

# macOS F_NOCACHE constant (from <sys/fcntl.h>)
_DARWIN_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48) if fcntl is not None else 48
_POSIX_FADV_DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", 4)
_WIN_IO_LOCK = threading.Lock()


class RecordType(IntEnum):
    KV_BLOCK = 1
    STATE_CHECKPOINT = 2
    TAIL_KV = 3


@dataclass(frozen=True)
class RecordLocation:
    slab_id: str
    channel: str
    offset: int
    total_bytes: int


@dataclass(frozen=True)
class SlabRecord:
    record_id: str
    model_fp: str
    record_type: RecordType
    token_start: int
    token_count: int
    manifest: dict
    payload: bytes


def align_up(n: int, alignment: int = PAGE_SIZE) -> int:
    rem = n % alignment
    return n if rem == 0 else n + (alignment - rem)


def _enable_direct_io(fd: int) -> bool:
    """Bypass OS Unified Buffer Cache on macOS (F_NOCACHE) and Linux (posix_fadvise)."""
    sys_name = platform.system()
    if sys_name == "Darwin" and fcntl is not None:
        try:
            fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
            return True
        except OSError:
            return False
    if sys_name == "Linux" and hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, 0, 0, _POSIX_FADV_DONTNEED)
            return True
        except OSError:
            return False
    return False


def _advise_dontneed(fd: int, offset: int, length: int) -> None:
    """Drop page-cache pages on Linux after aligned I/O so RAM stays clean."""
    if platform.system() == "Linux" and hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, offset, length, _POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _pread_all(fd: int, length: int, offset: int) -> bytes:
    """Read exact `length` bytes at `offset` using thread-safe positional pread."""
    if hasattr(os, "pread"):
        chunks: list[bytes] = []
        remaining = length
        cur = offset
        while remaining > 0:
            chunk = os.pread(fd, remaining, cur)
            if not chunk:
                raise EOFError(f"Unexpected EOF reading {length} bytes at offset {offset}")
            chunks.append(chunk)
            remaining -= len(chunk)
            cur += len(chunk)
        _advise_dontneed(fd, offset, length)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)
    # Windows thread-safe fallback
    with _WIN_IO_LOCK:
        os.lseek(fd, offset, os.SEEK_SET)
        data = os.read(fd, length)
    if len(data) != length:
        raise EOFError(f"Short read: expected {length}, got {len(data)}")
    return data


def _pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> None:
    """Write all bytes at `offset` using positional pwrite."""
    mv = memoryview(data)
    written = 0
    total = len(mv)
    if hasattr(os, "pwrite"):
        while written < total:
            n = os.pwrite(fd, mv[written:], offset + written)
            if n <= 0:
                raise OSError("pwrite returned 0")
            written += n
        _advise_dontneed(fd, offset, total)
    else:
        with _WIN_IO_LOCK:
            os.lseek(fd, offset, os.SEEK_SET)
            while written < total:
                n = os.write(fd, mv[written:])
                if n <= 0:
                    raise OSError("write returned 0")
                written += n


def _hex_to_32b(hex_str: str) -> bytes:
    try:
        raw = bytes.fromhex(hex_str)
        if len(raw) == 32:
            return raw
    except ValueError:
        pass
    return hex_str.encode("utf-8")[:32].ljust(32, b"\x00")


def encode_record(
    record_id: str,
    model_fp: str,
    record_type: RecordType,
    token_start: int,
    token_count: int,
    manifest: dict,
    payload: bytes | memoryview,
) -> bytes:
    """Serialize a single 4 KiB page-aligned record ready for slab append."""
    manifest_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_bytes = bytes(payload) if not isinstance(payload, bytes) else payload

    payload_crc = zlib.crc32(manifest_bytes)
    payload_crc = zlib.crc32(payload_bytes, payload_crc) & 0xFFFFFFFF

    rec_id_b = _hex_to_32b(record_id)
    fp_b = _hex_to_32b(model_fp)

    # First pack with header_crc32=0 to compute header CRC
    hdr_zero = _HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        int(record_type),
        0,
        len(manifest_bytes),
        len(payload_bytes),
        0,
        payload_crc,
        rec_id_b,
        fp_b,
        token_start,
        token_count,
    )
    header_crc = zlib.crc32(hdr_zero) & 0xFFFFFFFF
    hdr = _HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        int(record_type),
        0,
        len(manifest_bytes),
        len(payload_bytes),
        header_crc,
        payload_crc,
        rec_id_b,
        fp_b,
        token_start,
        token_count,
    )

    hdr_pad = PAGE_SIZE - len(hdr)
    man_aligned = align_up(len(manifest_bytes), PAGE_SIZE)
    man_pad = man_aligned - len(manifest_bytes)
    pay_aligned = align_up(len(payload_bytes), PAGE_SIZE)
    pay_pad = pay_aligned - len(payload_bytes)

    total_len = PAGE_SIZE + man_aligned + pay_aligned
    buf = bytearray(total_len)
    pos = 0
    buf[pos : pos + len(hdr)] = hdr
    pos += len(hdr) + hdr_pad
    buf[pos : pos + len(manifest_bytes)] = manifest_bytes
    pos += len(manifest_bytes) + man_pad
    buf[pos : pos + len(payload_bytes)] = payload_bytes
    return bytes(buf)


def decode_record(raw: bytes | memoryview, verify_crc: bool = True) -> SlabRecord:
    """Decode and CRC-verify a 4 KiB-aligned slab record."""
    mv = memoryview(raw)
    if len(mv) < PAGE_SIZE:
        raise ValueError(f"Record truncated: {len(mv)} < {PAGE_SIZE}")

    (
        magic,
        version,
        rec_type,
        flags,
        manifest_len,
        payload_len,
        header_crc,
        payload_crc,
        rec_id_b,
        fp_b,
        token_start,
        token_count,
    ) = _HEADER_STRUCT.unpack_from(mv, 0)

    if magic != MAGIC:
        raise ValueError(f"Invalid record magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported record format version: {version}")

    if verify_crc:
        hdr_zero = _HEADER_STRUCT.pack(
            magic,
            version,
            rec_type,
            flags,
            manifest_len,
            payload_len,
            0,
            payload_crc,
            rec_id_b,
            fp_b,
            token_start,
            token_count,
        )
        actual_hdr_crc = zlib.crc32(hdr_zero) & 0xFFFFFFFF
        if actual_hdr_crc != header_crc:
            raise ValueError(
                f"Header CRC32 mismatch: expected {header_crc:#x}, got {actual_hdr_crc:#x}"
            )

    man_aligned = align_up(manifest_len, PAGE_SIZE)
    pay_aligned = align_up(payload_len, PAGE_SIZE)
    needed = PAGE_SIZE + man_aligned + pay_aligned
    if len(mv) < needed:
        raise ValueError(f"Record payload truncated: {len(mv)} < {needed}")

    manifest_raw = bytes(mv[PAGE_SIZE : PAGE_SIZE + manifest_len])
    payload_start = PAGE_SIZE + man_aligned
    payload_raw = bytes(mv[payload_start : payload_start + payload_len])

    if verify_crc:
        crc = zlib.crc32(manifest_raw)
        crc = zlib.crc32(payload_raw, crc) & 0xFFFFFFFF
        if crc != payload_crc:
            raise ValueError(
                f"Payload CRC32 mismatch: expected {payload_crc:#x}, got {crc:#x}"
            )

    manifest = json.loads(manifest_raw.decode("utf-8"))
    return SlabRecord(
        record_id=rec_id_b.hex(),
        model_fp=fp_b.hex(),
        record_type=RecordType(rec_type),
        token_start=token_start,
        token_count=token_count,
        manifest=manifest,
        payload=payload_raw,
    )


class SlabStore:
    """Append-only 4 KiB-aligned Slab container manager with coalesced concurrent pread."""

    def __init__(
        self,
        cache_dir: Path,
        slab_size_mb: int = 256,
        direct_io: bool = True,
        io_workers: int = 4,
        coalesce_max_bytes: int = 8 * 1024 * 1024,
        coalesce_gap_bytes: int = 64 * 1024,
    ) -> None:
        self.cache_dir = cache_dir.expanduser().resolve()
        self.slabs_dir = self.cache_dir / "slabs"
        self.slabs_dir.mkdir(parents=True, exist_ok=True)
        self.slab_max_bytes = max(4 * 1024 * 1024, slab_size_mb * 1024 * 1024)
        self.direct_io = direct_io
        self.io_workers = max(1, io_workers)
        self.coalesce_max_bytes = coalesce_max_bytes
        self.coalesce_gap_bytes = coalesce_gap_bytes

        self._lock = threading.RLock()
        self._active_slabs: dict[str, tuple[str, int]] = {}  # channel -> (slab_id, write_offset)
        self._fd_cache: dict[str, int] = {}
        self._direct_io_active: bool = False
        self._pool = ThreadPoolExecutor(max_workers=self.io_workers, thread_name_prefix="lkvf-io")
        self._scan_existing_slabs()

    @property
    def direct_io_active(self) -> bool:
        return self._direct_io_active

    def _slab_path(self, slab_id: str) -> Path:
        return self.slabs_dir / f"{slab_id}.lkvf"

    def _scan_existing_slabs(self) -> None:
        """Recover latest appendable slab per channel on restart."""
        for channel in ("kv", "st"):
            candidates = sorted(self.slabs_dir.glob(f"{channel}_*.lkvf"))
            if candidates:
                latest = candidates[-1]
                sz = align_up(latest.stat().st_size, PAGE_SIZE)
                if sz < self.slab_max_bytes:
                    self._active_slabs[channel] = (latest.stem, sz)

    def _next_slab_id(self, channel: str) -> str:
        existing = sorted(self.slabs_dir.glob(f"{channel}_*.lkvf"))
        if not existing:
            return f"{channel}_000001"
        last_num = int(existing[-1].stem.split("_")[1])
        return f"{channel}_{last_num + 1:06d}"

    def _get_fd(self, slab_id: str, create: bool = False) -> int:
        with self._lock:
            fd = self._fd_cache.get(slab_id)
            if fd is not None:
                return fd
            path = self._slab_path(slab_id)
            flags = os.O_RDWR | (os.O_CREAT if create else 0)
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY  # Windows binary mode
            fd = os.open(str(path), flags, 0o644)
            if self.direct_io:
                if _enable_direct_io(fd):
                    self._direct_io_active = True
            self._fd_cache[slab_id] = fd
            return fd

    def append_record(
        self,
        channel: str,
        record_id: str,
        model_fp: str,
        record_type: RecordType,
        token_start: int,
        token_count: int,
        manifest: dict,
        payload: bytes | memoryview,
    ) -> RecordLocation:
        """Append a 4 KiB-aligned record into the active slab for `channel`."""
        encoded = encode_record(
            record_id=record_id,
            model_fp=model_fp,
            record_type=record_type,
            token_start=token_start,
            token_count=token_count,
            manifest=manifest,
            payload=payload,
        )
        total_len = len(encoded)
        assert total_len % PAGE_SIZE == 0

        with self._lock:
            cur = self._active_slabs.get(channel)
            if cur is None or (cur[1] > 0 and cur[1] + total_len > self.slab_max_bytes):
                slab_id = self._next_slab_id(channel)
                offset = 0
            else:
                slab_id, offset = cur

            fd = self._get_fd(slab_id, create=True)
            _pwrite_all(fd, encoded, offset)
            self._active_slabs[channel] = (slab_id, offset + total_len)

        return RecordLocation(
            slab_id=slab_id,
            channel=channel,
            offset=offset,
            total_bytes=total_len,
        )

    def read_record(self, loc: RecordLocation, verify_crc: bool = True) -> SlabRecord:
        """Read and decode a single record from its slab."""
        fd = self._get_fd(loc.slab_id, create=False)
        raw = _pread_all(fd, loc.total_bytes, loc.offset)
        return decode_record(raw, verify_crc=verify_crc)

    def read_records_batch(
        self,
        locations: Sequence[RecordLocation],
        verify_crc: bool = True,
        concurrent: bool = True,
    ) -> list[SlabRecord]:
        """Coalesced concurrent batch read preserving input order.

        Groups nearby records in the same slab into contiguous 2~8 MiB pread spans,
        dispatches spans across io_workers, and slices/verifies each record cleanly.
        """
        if not locations:
            return []
        if len(locations) == 1 or not concurrent:
            return [self.read_record(loc, verify_crc=verify_crc) for loc in locations]

        # Group indices by slab_id, sorted by file offset for span coalescing
        by_slab: dict[str, list[tuple[int, RecordLocation]]] = {}
        for idx, loc in enumerate(locations):
            by_slab.setdefault(loc.slab_id, []).append((idx, loc))

        spans: list[tuple[str, int, int, list[tuple[int, RecordLocation]]]] = []
        for slab_id, items in by_slab.items():
            items.sort(key=lambda x: x[1].offset)
            span_start = items[0][1].offset
            span_end = span_start + items[0][1].total_bytes
            span_items = [items[0]]

            for idx, loc in items[1:]:
                loc_end = loc.offset + loc.total_bytes
                gap = loc.offset - span_end
                new_len = max(span_end, loc_end) - span_start
                if gap <= self.coalesce_gap_bytes and new_len <= self.coalesce_max_bytes:
                    span_end = max(span_end, loc_end)
                    span_items.append((idx, loc))
                else:
                    spans.append((slab_id, span_start, span_end - span_start, span_items))
                    span_start = loc.offset
                    span_end = loc_end
                    span_items = [(idx, loc)]
            spans.append((slab_id, span_start, span_end - span_start, span_items))

        results: list[Optional[SlabRecord]] = [None] * len(locations)

        def _fetch_span(
            span: tuple[str, int, int, list[tuple[int, RecordLocation]]]
        ) -> list[tuple[int, SlabRecord]]:
            slab_id, start_off, span_len, span_items = span
            fd = self._get_fd(slab_id, create=False)
            raw_span = _pread_all(fd, span_len, start_off)
            mv = memoryview(raw_span)
            out: list[tuple[int, SlabRecord]] = []
            for idx, loc in span_items:
                rel = loc.offset - start_off
                rec = decode_record(mv[rel : rel + loc.total_bytes], verify_crc=verify_crc)
                out.append((idx, rec))
            return out

        futures = [self._pool.submit(_fetch_span, sp) for sp in spans]
        for fut in futures:
            for idx, rec in fut.result():
                results[idx] = rec

        return [r for r in results if r is not None]

    def delete_slab(self, slab_id: str) -> int:
        """Close and unlink a slab file, returning freed bytes."""
        with self._lock:
            fd = self._fd_cache.pop(slab_id, None)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            for ch, cur in list(self._active_slabs.items()):
                if cur[0] == slab_id:
                    del self._active_slabs[ch]
            path = self._slab_path(slab_id)
            freed = path.stat().st_size if path.exists() else 0
            if path.exists():
                path.unlink()
            return freed

    def total_disk_bytes(self) -> int:
        total = 0
        if self.slabs_dir.exists():
            for p in self.slabs_dir.glob("*.lkvf"):
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def list_slabs(self) -> list[tuple[str, int]]:
        out: list[tuple[str, int]] = []
        if self.slabs_dir.exists():
            for p in sorted(self.slabs_dir.glob("*.lkvf")):
                out.append((p.stem, p.stat().st_size))
        return out

    def sync(self) -> None:
        with self._lock:
            for fd in self._fd_cache.values():
                try:
                    os.fsync(fd)
                except OSError:
                    pass

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        with self._lock:
            for fd in self._fd_cache.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fd_cache.clear()
