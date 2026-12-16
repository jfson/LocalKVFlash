"""SQLite WAL Radix Prefix Block & Semantic State Checkpoint Index."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from localkvflash.core.fingerprint import chain_block_hashes, hash_checkpoint_id
from localkvflash.core.slab_store import RecordLocation


@dataclass(frozen=True)
class IndexedBlock:
    block_id: str
    model_fp: str
    parent_id: str
    token_count: int
    location: RecordLocation
    last_access_ts: float
    pinned: bool


@dataclass(frozen=True)
class IndexedCheckpoint:
    ckpt_id: str
    model_fp: str
    prefix_block_id: str
    total_tokens: int
    tail_token_ids: tuple[int, ...]
    boundary_kind: str  # system_prompt | turn_end | guard | evict
    session_id: str
    location: RecordLocation
    last_access_ts: float
    pinned: bool


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    model_fp: str
    title: str
    total_tokens: int
    latest_ckpt_id: Optional[str]
    block_ids: tuple[str, ...]
    tail_token_ids: tuple[int, ...]
    kv_bytes: int
    state_bytes: int
    pinned: bool
    location: str  # ram | ssd
    created_ts: float
    last_access_ts: float


@dataclass(frozen=True)
class PrefixMatch:
    matched_blocks: tuple[IndexedBlock, ...]
    checkpoint: Optional[IndexedCheckpoint]
    matched_tokens: int


class RadixIndex:
    """Persistent SQLite WAL index for 256-token KV blocks, semantic checkpoints, and sessions."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir.expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "index.sqlite"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=OFF;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS kv_blocks (
                    block_id TEXT PRIMARY KEY,
                    model_fp TEXT NOT NULL,
                    parent_id TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    slab_id TEXT NOT NULL,
                    offset_bytes INTEGER NOT NULL,
                    total_bytes INTEGER NOT NULL,
                    last_access_ts REAL NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_kv_blocks_model_lru
                    ON kv_blocks(model_fp, pinned, last_access_ts);
                CREATE INDEX IF NOT EXISTS idx_kv_blocks_slab
                    ON kv_blocks(slab_id);

                CREATE TABLE IF NOT EXISTS checkpoints (
                    ckpt_id TEXT PRIMARY KEY,
                    model_fp TEXT NOT NULL,
                    prefix_block_id TEXT NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    tail_tokens_json TEXT NOT NULL,
                    boundary_kind TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    slab_id TEXT NOT NULL,
                    offset_bytes INTEGER NOT NULL,
                    total_bytes INTEGER NOT NULL,
                    last_access_ts REAL NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_ckpt_lookup
                    ON checkpoints(model_fp, prefix_block_id, total_tokens DESC);
                CREATE INDEX IF NOT EXISTS idx_ckpt_session
                    ON checkpoints(session_id, boundary_kind);
                CREATE INDEX IF NOT EXISTS idx_ckpt_slab
                    ON checkpoints(slab_id);

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    model_fp TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    latest_ckpt_id TEXT,
                    block_ids_json TEXT NOT NULL DEFAULT '[]',
                    tail_tokens_json TEXT NOT NULL DEFAULT '[]',
                    kv_bytes INTEGER NOT NULL DEFAULT 0,
                    state_bytes INTEGER NOT NULL DEFAULT 0,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    location TEXT NOT NULL DEFAULT 'ram',
                    created_ts REAL NOT NULL,
                    last_access_ts REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_lru
                    ON sessions(pinned, last_access_ts);

                CREATE TABLE IF NOT EXISTS stats (
                    key TEXT PRIMARY KEY,
                    value REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS session_messages (
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    PRIMARY KEY (session_id, seq)
                );
                CREATE INDEX IF NOT EXISTS idx_session_messages_sid
                    ON session_messages(session_id, seq ASC);

                CREATE TABLE IF NOT EXISTS model_probes (
                    model_fp TEXT PRIMARY KEY,
                    report_json TEXT NOT NULL,
                    created_ts REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def put_kv_block(
        self,
        block_id: str,
        model_fp: str,
        parent_id: str,
        token_count: int,
        location: RecordLocation,
        pinned: bool = False,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kv_blocks
                    (block_id, model_fp, parent_id, token_count, slab_id, offset_bytes, total_bytes, last_access_ts, pinned)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(block_id) DO UPDATE SET
                    last_access_ts = excluded.last_access_ts,
                    pinned = MAX(kv_blocks.pinned, excluded.pinned)
                """,
                (
                    block_id,
                    model_fp,
                    parent_id,
                    token_count,
                    location.slab_id,
                    location.offset,
                    location.total_bytes,
                    now,
                    1 if pinned else 0,
                ),
            )
            self._conn.commit()

    def has_kv_block(self, block_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM kv_blocks WHERE block_id = ?", (block_id,)
            ).fetchone()
            return row is not None

    def get_kv_block(self, block_id: str) -> Optional[IndexedBlock]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM kv_blocks WHERE block_id = ?", (block_id,)
            ).fetchone()
            if row is None:
                return None
            return self._row_to_block(row)

    def put_checkpoint(
        self,
        ckpt_id: str,
        model_fp: str,
        prefix_block_id: str,
        total_tokens: int,
        tail_token_ids: Sequence[int],
        boundary_kind: str,
        session_id: str,
        location: RecordLocation,
        pinned: bool = False,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO checkpoints
                    (ckpt_id, model_fp, prefix_block_id, total_tokens, tail_tokens_json,
                     boundary_kind, session_id, slab_id, offset_bytes, total_bytes, last_access_ts, pinned)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ckpt_id) DO UPDATE SET
                    boundary_kind = CASE
                        WHEN checkpoints.boundary_kind = 'system_prompt' THEN 'system_prompt'
                        ELSE excluded.boundary_kind
                    END,
                    last_access_ts = excluded.last_access_ts,
                    pinned = MAX(checkpoints.pinned, excluded.pinned)
                """,
                (
                    ckpt_id,
                    model_fp,
                    prefix_block_id,
                    total_tokens,
                    json.dumps(list(tail_token_ids)),
                    boundary_kind,
                    session_id,
                    location.slab_id,
                    location.offset,
                    location.total_bytes,
                    now,
                    1 if pinned else 0,
                ),
            )
            self._conn.commit()

    def get_checkpoint(self, ckpt_id: str) -> Optional[IndexedCheckpoint]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE ckpt_id = ?", (ckpt_id,)
            ).fetchone()
            return self._row_to_ckpt(row) if row is not None else None

    def match_prefix(
        self,
        model_fp: str,
        token_ids: Sequence[int],
        block_tokens: int,
        requires_checkpoint: bool = False,
        media_hashes: Optional[Sequence[str]] = None,
    ) -> PrefixMatch:
        """Find longest matching KV block chain (and deepest valid State Checkpoint if hybrid)."""
        if not token_ids:
            return PrefixMatch(matched_blocks=(), checkpoint=None, matched_tokens=0)

        chain, _ = chain_block_hashes(
            token_ids=token_ids,
            block_tokens=block_tokens,
            model_fingerprint=model_fp,
            media_hashes=media_hashes,
        )

        with self._lock:
            matched_blocks: list[IndexedBlock] = []
            for blk_id, _, _ in chain:
                row = self._conn.execute(
                    "SELECT * FROM kv_blocks WHERE block_id = ? AND model_fp = ?",
                    (blk_id, model_fp),
                ).fetchone()
                if row is None:
                    break
                matched_blocks.append(self._row_to_block(row))

            now = time.time()

            if not requires_checkpoint:
                # Pure KV model: also check if an exact tail checkpoint exists beyond full blocks
                prefix_id = matched_blocks[-1].block_id if matched_blocks else "ROOT"
                matched_len = len(matched_blocks) * block_tokens
                best_ckpt = self._find_deepest_matching_checkpoint(
                    model_fp=model_fp,
                    prefix_block_id=prefix_id,
                    remaining_tokens=token_ids[matched_len:],
                    base_tokens=matched_len,
                )
                if best_ckpt is not None:
                    self._touch_blocks_and_ckpt(matched_blocks, best_ckpt, now)
                    return PrefixMatch(
                        matched_blocks=tuple(matched_blocks),
                        checkpoint=best_ckpt,
                        matched_tokens=best_ckpt.total_tokens,
                    )
                if matched_blocks:
                    self._touch_blocks_and_ckpt(matched_blocks, None, now)
                return PrefixMatch(
                    matched_blocks=tuple(matched_blocks),
                    checkpoint=None,
                    matched_tokens=matched_len,
                )

            # Hybrid / stateful model: walk backwards from deepest matched block to ROOT
            # to find the deepest semantic checkpoint whose tail tokens match `token_ids`.
            for depth in range(len(matched_blocks), -1, -1):
                prefix_id = matched_blocks[depth - 1].block_id if depth > 0 else "ROOT"
                base_tokens = depth * block_tokens
                remaining = token_ids[base_tokens:]
                ckpt = self._find_deepest_matching_checkpoint(
                    model_fp=model_fp,
                    prefix_block_id=prefix_id,
                    remaining_tokens=remaining,
                    base_tokens=base_tokens,
                )
                if ckpt is not None:
                    used_blocks = matched_blocks[:depth]
                    self._touch_blocks_and_ckpt(used_blocks, ckpt, now)
                    return PrefixMatch(
                        matched_blocks=tuple(used_blocks),
                        checkpoint=ckpt,
                        matched_tokens=ckpt.total_tokens,
                    )

            # Standalone full-state checkpoint fallback (GGUF / llama.cpp or pure-SSM models
            # that have 0 truncatable KV blocks and anchor checkpoints directly on block hashes).
            if not matched_blocks and chain:
                for depth in range(len(chain), 0, -1):
                    prefix_id = chain[depth - 1][0]
                    base_tokens = depth * block_tokens
                    remaining = token_ids[base_tokens:]
                    ckpt = self._find_deepest_matching_checkpoint(
                        model_fp=model_fp,
                        prefix_block_id=prefix_id,
                        remaining_tokens=remaining,
                        base_tokens=base_tokens,
                    )
                    if ckpt is not None:
                        self._touch_blocks_and_ckpt([], ckpt, now)
                        return PrefixMatch(
                            matched_blocks=(),
                            checkpoint=ckpt,
                            matched_tokens=ckpt.total_tokens,
                        )

            return PrefixMatch(matched_blocks=(), checkpoint=None, matched_tokens=0)

    def _find_deepest_matching_checkpoint(
        self,
        model_fp: str,
        prefix_block_id: str,
        remaining_tokens: Sequence[int],
        base_tokens: int,
    ) -> Optional[IndexedCheckpoint]:
        # Fast path: exact match on full remaining tail (covers turn-end / restart 100% hit)
        if len(remaining_tokens) < 4096:
            exact_id = hash_checkpoint_id(
                prefix_block_hash=prefix_block_id,
                tail_token_ids=remaining_tokens,
                total_tokens=base_tokens + len(remaining_tokens),
                model_fingerprint=model_fp,
            )
            row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE ckpt_id = ? AND model_fp = ?",
                (exact_id, model_fp),
            ).fetchone()
            if row is not None:
                return self._row_to_ckpt(row)

        # General path: check all checkpoints anchored at `prefix_block_id`, deepest first
        rows = self._conn.execute(
            """
            SELECT * FROM checkpoints
            WHERE model_fp = ? AND prefix_block_id = ? AND total_tokens <= ?
            ORDER BY total_tokens DESC
            """,
            (model_fp, prefix_block_id, base_tokens + len(remaining_tokens)),
        ).fetchall()
        for row in rows:
            tail = json.loads(row["tail_tokens_json"])
            tlen = len(tail)
            if tlen <= len(remaining_tokens) and list(remaining_tokens[:tlen]) == tail:
                return self._row_to_ckpt(row)
        return None

    def _touch_blocks_and_ckpt(
        self,
        blocks: Sequence[IndexedBlock],
        ckpt: Optional[IndexedCheckpoint],
        now: float,
    ) -> None:
        if blocks:
            self._conn.executemany(
                "UPDATE kv_blocks SET last_access_ts = ? WHERE block_id = ?",
                [(now, b.block_id) for b in blocks],
            )
        if ckpt is not None:
            self._conn.execute(
                "UPDATE checkpoints SET last_access_ts = ? WHERE ckpt_id = ?",
                (now, ckpt.ckpt_id),
            )
        self._conn.commit()

    def gc_superseded_checkpoints(self, session_id: str, keep_ckpt_id: str) -> int:
        """Delete obsolete intermediate guard/turn checkpoints for a linearly advancing session.

        Always preserves `system_prompt` boundaries, pinned checkpoints, and `keep_ckpt_id`.
        """
        with self._lock:
            cur = self._conn.execute(
                """
                DELETE FROM checkpoints
                WHERE session_id = ?
                  AND ckpt_id != ?
                  AND pinned = 0
                  AND boundary_kind NOT IN ('system_prompt', 'prefix_guard')
                """,
                (session_id, keep_ckpt_id),
            )
            self._conn.commit()
            return cur.rowcount

    def upsert_session(
        self,
        session_id: str,
        model_fp: str,
        total_tokens: int,
        latest_ckpt_id: Optional[str],
        block_ids: Sequence[str],
        tail_token_ids: Sequence[int],
        kv_bytes: int,
        state_bytes: int,
        location: str,
        title: str = "",
        pinned: Optional[bool] = None,
    ) -> None:
        now = time.time()
        with self._lock:
            existing = self._conn.execute(
                "SELECT pinned, created_ts, title FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            created_ts = existing["created_ts"] if existing else now
            pin_val = (
                (1 if pinned else 0)
                if pinned is not None
                else (existing["pinned"] if existing else 0)
            )
            title_val = title or (existing["title"] if existing else session_id)
            self._conn.execute(
                """
                INSERT INTO sessions
                    (session_id, model_fp, title, total_tokens, latest_ckpt_id,
                     block_ids_json, tail_tokens_json, kv_bytes, state_bytes,
                     pinned, location, created_ts, last_access_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    model_fp = excluded.model_fp,
                    title = excluded.title,
                    total_tokens = excluded.total_tokens,
                    latest_ckpt_id = excluded.latest_ckpt_id,
                    block_ids_json = excluded.block_ids_json,
                    tail_tokens_json = excluded.tail_tokens_json,
                    kv_bytes = excluded.kv_bytes,
                    state_bytes = excluded.state_bytes,
                    pinned = excluded.pinned,
                    location = excluded.location,
                    last_access_ts = excluded.last_access_ts
                """,
                (
                    session_id,
                    model_fp,
                    title_val,
                    total_tokens,
                    latest_ckpt_id,
                    json.dumps(list(block_ids)),
                    json.dumps(list(tail_token_ids)),
                    kv_bytes,
                    state_bytes,
                    pin_val,
                    location,
                    created_ts,
                    now,
                ),
            )
            self._conn.commit()

    def set_session_pinned(self, session_id: str, pinned: bool) -> bool:
        pin_int = 1 if pinned else 0
        with self._lock:
            row = self._conn.execute(
                "SELECT latest_ckpt_id, block_ids_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return False
            self._conn.execute(
                "UPDATE sessions SET pinned = ? WHERE session_id = ?", (pin_int, session_id)
            )
            block_ids = json.loads(row["block_ids_json"])
            if block_ids:
                self._conn.executemany(
                    "UPDATE kv_blocks SET pinned = ? WHERE block_id = ?",
                    [(pin_int, bid) for bid in block_ids],
                )
            if row["latest_ckpt_id"]:
                self._conn.execute(
                    "UPDATE checkpoints SET pinned = ? WHERE ckpt_id = ?",
                    (pin_int, row["latest_ckpt_id"]),
                )
            self._conn.commit()
            return True

    def list_sessions(self, model_fp: Optional[str] = None) -> list[SessionRecord]:
        with self._lock:
            if model_fp:
                rows = self._conn.execute(
                    "SELECT * FROM sessions WHERE model_fp = ? ORDER BY last_access_ts DESC",
                    (model_fp,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM sessions ORDER BY last_access_ts DESC"
                ).fetchall()
            return [self._row_to_session(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[SessionRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return self._row_to_session(row) if row is not None else None

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self._conn.execute(
                "DELETE FROM checkpoints WHERE session_id = ? AND pinned = 0", (session_id,)
            )
            self._conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def append_message(self, session_id: str, role: str, content: str) -> int:
        """Append one chat message to a session's persistent history; returns assigned seq."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), -1) FROM session_messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_seq = int(row[0]) + 1
            self._conn.execute(
                """
                INSERT INTO session_messages (session_id, seq, role, content, created_ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, next_seq, role, content, now),
            )
            self._conn.commit()
            return next_seq

    def replace_messages(self, session_id: str, messages: Sequence[dict[str, str]]) -> None:
        """Atomically persist the ordered message list for `session_id`."""
        now = time.time()
        with self._lock:
            self._conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            self._conn.executemany(
                """
                INSERT INTO session_messages (session_id, seq, role, content, created_ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (session_id, idx, str(m.get("role", "user")), str(m.get("content", "")), now)
                    for idx, m in enumerate(messages)
                ],
            )
            self._conn.commit()

    def get_messages(self, session_id: str) -> list[dict[str, str]]:
        """Load persisted conversation messages for `session_id` in chronological order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content FROM session_messages WHERE session_id = ? ORDER BY seq ASC",
                (session_id,),
            ).fetchall()
            return [{"role": str(r["role"]), "content": str(r["content"])} for r in rows]

    def clear_messages(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            self._conn.commit()

    def put_model_probe(self, model_fp: str, report: dict) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO model_probes (model_fp, report_json, created_ts)
                VALUES (?, ?, ?)
                """,
                (model_fp, json.dumps(report, ensure_ascii=False), time.time()),
            )
            self._conn.commit()

    def get_model_probe(self, model_fp: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT report_json FROM model_probes WHERE model_fp = ?", (model_fp,)
            ).fetchone()
            return json.loads(row["report_json"]) if row is not None else None

    def clear_unpinned_all(self) -> int:
        """Delete all unpinned sessions, messages, checkpoints, and kv_blocks (for pin_only exit)."""
        with self._lock:
            unpinned_sids = [
                r["session_id"]
                for r in self._conn.execute("SELECT session_id FROM sessions WHERE pinned = 0").fetchall()
            ]
            for sid in unpinned_sids:
                self._conn.execute("DELETE FROM session_messages WHERE session_id = ?", (sid,))
            cur = self._conn.execute("DELETE FROM sessions WHERE pinned = 0")
            self._conn.execute("DELETE FROM checkpoints WHERE pinned = 0")
            self._conn.execute("DELETE FROM kv_blocks WHERE pinned = 0")
            self._conn.commit()
            return cur.rowcount

    def clear_all_cache_records(self) -> None:
        """Clear all sessions, messages, checkpoints, and kv_blocks (for ephemeral zero-footprint exit)."""
        with self._lock:
            self._conn.execute("DELETE FROM sessions")
            self._conn.execute("DELETE FROM session_messages")
            self._conn.execute("DELETE FROM checkpoints")
            self._conn.execute("DELETE FROM kv_blocks")
            self._conn.commit()

    def evict_lru_records(self, bytes_to_free: int) -> tuple[int, list[str]]:
        """Evict oldest unpinned checkpoints and kv_blocks from index; returns (freed_bytes, empty_slab_ids)."""
        freed = 0
        with self._lock:
            # 1. Evict oldest unpinned checkpoints first
            ckpts = self._conn.execute(
                """
                SELECT ckpt_id, total_bytes FROM checkpoints
                WHERE pinned = 0 ORDER BY last_access_ts ASC
                """
            ).fetchall()
            for r in ckpts:
                if freed >= bytes_to_free:
                    break
                self._conn.execute("DELETE FROM checkpoints WHERE ckpt_id = ?", (r["ckpt_id"],))
                freed += int(r["total_bytes"])

            # 2. Evict oldest unpinned KV blocks
            if freed < bytes_to_free:
                blks = self._conn.execute(
                    """
                    SELECT block_id, total_bytes FROM kv_blocks
                    WHERE pinned = 0 ORDER BY last_access_ts ASC
                    """
                ).fetchall()
                for r in blks:
                    if freed >= bytes_to_free:
                        break
                    self._conn.execute("DELETE FROM kv_blocks WHERE block_id = ?", (r["block_id"],))
                    freed += int(r["total_bytes"])

            self._conn.commit()
        return freed, self.find_referenced_slabs()

    def find_referenced_slabs(self) -> list[str]:
        with self._lock:
            s1 = {r[0] for r in self._conn.execute("SELECT DISTINCT slab_id FROM kv_blocks")}
            s2 = {r[0] for r in self._conn.execute("SELECT DISTINCT slab_id FROM checkpoints")}
            return sorted(s1 | s2)

    def live_bytes_by_slab(self) -> dict[str, int]:
        """Return mapping slab_id -> live indexed bytes across kv_blocks & checkpoints."""
        out: dict[str, int] = {}
        with self._lock:
            for tbl in ("kv_blocks", "checkpoints"):
                rows = self._conn.execute(
                    f"SELECT slab_id, COALESCE(SUM(total_bytes), 0) AS sz FROM {tbl} GROUP BY slab_id"
                ).fetchall()
                for r in rows:
                    out[r["slab_id"]] = out.get(r["slab_id"], 0) + int(r["sz"])
        return out

    def get_records_in_slab(self, slab_id: str) -> tuple[list[IndexedBlock], list[IndexedCheckpoint]]:
        """List all live kv_blocks and checkpoints currently residing in `slab_id`."""
        with self._lock:
            b_rows = self._conn.execute(
                "SELECT * FROM kv_blocks WHERE slab_id = ? ORDER BY offset_bytes ASC", (slab_id,)
            ).fetchall()
            c_rows = self._conn.execute(
                "SELECT * FROM checkpoints WHERE slab_id = ? ORDER BY offset_bytes ASC", (slab_id,)
            ).fetchall()
            return [self._row_to_block(r) for r in b_rows], [self._row_to_ckpt(r) for r in c_rows]

    def relocate_kv_block(self, block_id: str, new_loc: RecordLocation) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE kv_blocks SET slab_id = ?, offset_bytes = ?, total_bytes = ? WHERE block_id = ?",
                (new_loc.slab_id, new_loc.offset, new_loc.total_bytes, block_id),
            )
            self._conn.commit()

    def relocate_checkpoint(self, ckpt_id: str, new_loc: RecordLocation) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE checkpoints SET slab_id = ?, offset_bytes = ?, total_bytes = ? WHERE ckpt_id = ?",
                (new_loc.slab_id, new_loc.offset, new_loc.total_bytes, ckpt_id),
            )
            self._conn.commit()

    def live_ssd_bytes(self) -> tuple[int, int]:
        """Return (live_kv_bytes, live_checkpoint_bytes) currently indexed."""
        with self._lock:
            kv_b = self._conn.execute("SELECT COALESCE(SUM(total_bytes), 0) FROM kv_blocks").fetchone()[0]
            st_b = self._conn.execute("SELECT COALESCE(SUM(total_bytes), 0) FROM checkpoints").fetchone()[0]
            return int(kv_b), int(st_b)

    def pinned_ssd_bytes(self) -> int:
        with self._lock:
            kv_b = self._conn.execute(
                "SELECT COALESCE(SUM(total_bytes), 0) FROM kv_blocks WHERE pinned = 1"
            ).fetchone()[0]
            st_b = self._conn.execute(
                "SELECT COALESCE(SUM(total_bytes), 0) FROM checkpoints WHERE pinned = 1"
            ).fetchone()[0]
            return int(kv_b) + int(st_b)

    def record_stat(self, key: str, delta: float) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO stats (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = stats.value + excluded.value
                """,
                (key, delta),
            )
            self._conn.commit()

    def get_stats(self) -> dict[str, float]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM stats").fetchall()
            return {r["key"]: float(r["value"]) for r in rows}

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_block(row: sqlite3.Row) -> IndexedBlock:
        return IndexedBlock(
            block_id=row["block_id"],
            model_fp=row["model_fp"],
            parent_id=row["parent_id"],
            token_count=int(row["token_count"]),
            location=RecordLocation(
                slab_id=row["slab_id"],
                channel="kv",
                offset=int(row["offset_bytes"]),
                total_bytes=int(row["total_bytes"]),
            ),
            last_access_ts=float(row["last_access_ts"]),
            pinned=bool(row["pinned"]),
        )

    @staticmethod
    def _row_to_ckpt(row: sqlite3.Row) -> IndexedCheckpoint:
        return IndexedCheckpoint(
            ckpt_id=row["ckpt_id"],
            model_fp=row["model_fp"],
            prefix_block_id=row["prefix_block_id"],
            total_tokens=int(row["total_tokens"]),
            tail_token_ids=tuple(json.loads(row["tail_tokens_json"])),
            boundary_kind=row["boundary_kind"],
            session_id=row["session_id"],
            location=RecordLocation(
                slab_id=row["slab_id"],
                channel="st",
                offset=int(row["offset_bytes"]),
                total_bytes=int(row["total_bytes"]),
            ),
            last_access_ts=float(row["last_access_ts"]),
            pinned=bool(row["pinned"]),
        )

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            session_id=row["session_id"],
            model_fp=row["model_fp"],
            title=row["title"],
            total_tokens=int(row["total_tokens"]),
            latest_ckpt_id=row["latest_ckpt_id"],
            block_ids=tuple(json.loads(row["block_ids_json"])),
            tail_token_ids=tuple(json.loads(row["tail_tokens_json"])),
            kv_bytes=int(row["kv_bytes"]),
            state_bytes=int(row["state_bytes"]),
            pinned=bool(row["pinned"]),
            location=row["location"],
            created_ts=float(row["created_ts"]),
            last_access_ts=float(row["last_access_ts"]),
        )
