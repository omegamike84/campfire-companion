"""Tests for Phase 16 Wave 16.2: encrypted append-only delta WAL & 50k-memory scale."""

from __future__ import annotations

import logging
import os
import stat
import statistics
import time
from pathlib import Path

import pytest

from campfire_companion.memory import (
    _NONCE_LEN,
    _WAL_FRAME_LEN_STRUCT,
    _WAL_MAGIC,
    EncryptedMemoryStore,
    MemoryStoreError,
    load_or_create_memory_key,
)


def _open_store(
    tmp_path: Path,
    *,
    max_total_memories: int | None = None,
    wal_compact_threshold: int = 500,
) -> tuple[EncryptedMemoryStore, Path, Path, bytes]:
    mem_path = tmp_path / "companion.mem.enc"
    wal_path = tmp_path / "companion.mem.enc.wal.enc"
    key = load_or_create_memory_key(tmp_path / "memory.key")
    store = EncryptedMemoryStore(
        mem_path,
        key,
        max_total_memories=max_total_memories,
        wal_compact_threshold=wal_compact_threshold,
    )
    return store, mem_path, wal_path, key


def _parse_wal_frames(raw: bytes) -> tuple[bytes, list[bytes]]:
    assert raw.startswith(_WAL_MAGIC)
    offset = len(_WAL_MAGIC)
    frames: list[bytes] = []
    while offset < len(raw):
        (ct_len,) = _WAL_FRAME_LEN_STRUCT.unpack_from(raw, offset)
        end = offset + _WAL_FRAME_LEN_STRUCT.size + _NONCE_LEN + ct_len
        frames.append(raw[offset:end])
        offset = end
    assert offset == len(raw)
    return raw[: len(_WAL_MAGIC)], frames


def test_wal_replay_durability_remember_forget_purge(tmp_path: Path) -> None:
    store, mem_path, wal_path, key = _open_store(tmp_path, wal_compact_threshold=100)

    # Cold-start write creates only .wal.enc (O(delta), no full snapshot yet).
    store.remember(channel_id="ch-1", user_id="alice", content="cold start alpha note")
    assert not mem_path.exists()
    assert wal_path.exists()
    if os.name == "posix":
        assert stat.S_IMODE(wal_path.stat().st_mode) == 0o600

    # Simulate ungraceful crash: close raw sqlite conn without compacting.
    store._conn.close()

    reopened = EncryptedMemoryStore(mem_path, key, wal_compact_threshold=100)
    assert len(reopened.recall("alpha note", channel_id="ch-1", user_id="alice")) == 1

    # Compact to establish base .mem.enc, then apply remember + forget + purge via WAL.
    reopened.compact()
    assert mem_path.exists()
    assert not wal_path.exists()
    base_bytes = mem_path.read_bytes()

    reopened.remember(channel_id="ch-1", user_id="alice", content="survivor cedar trail")
    reopened.remember(channel_id="ch-1", user_id="alice", content="forgetme willow brook")
    reopened.remember(channel_id="ch-2", user_id="alice", content="forgetme second channel")
    reopened.remember(channel_id="ch-1", user_id="bob", content="bob keeps pinecone cabin")
    reopened.remember(channel_id="ch-1", user_id="mallory", content="mallory banned ch1")
    reopened.remember(channel_id="ch-2", user_id="mallory", content="mallory banned ch2")

    # Channel-scoped forget appends ONE delete_ids frame (does not rewrite .mem.enc).
    deleted = reopened.forget_user_memories("alice", channel_id="ch-1", persist=True)
    assert deleted == 3
    assert mem_path.read_bytes() == base_bytes
    assert wal_path.exists()
    assert reopened._wal_frame_count == 7

    # Simulate crash and confirm delete_ids WAL replay before testing ban purge compaction.
    reopened._conn.close()
    replayed = EncryptedMemoryStore(mem_path, key, wal_compact_threshold=100)
    assert replayed.recall("alpha note", channel_id="ch-1", user_id="alice") == []
    assert replayed.recall("survivor cedar", channel_id="ch-1", user_id="alice") == []
    assert replayed.recall("forgetme willow", channel_id="ch-1", user_id="alice") == []
    assert len(replayed.recall("second channel", channel_id="ch-2", user_id="alice")) == 1
    assert len(replayed.recall("pinecone cabin", channel_id="ch-1", user_id="bob")) == 1
    assert len(replayed.recall("banned", channel_id="ch-1", user_id="mallory")) == 1
    assert len(replayed.recall("banned", channel_id="ch-2", user_id="mallory")) == 1
    assert replayed.count() == 4

    # Ban purge compacts immediately into .mem.enc and leaves NO .wal.enc file behind.
    purged = replayed.purge_banned_user("mallory", persist=True)
    assert purged == 2
    assert not wal_path.exists()
    assert mem_path.exists()
    assert mem_path.read_bytes() != base_bytes
    assert replayed._wal_frame_count == 0
    assert replayed._wal_seq == 0
    serialized_after_purge = replayed._conn.serialize()
    assert b"mallory banned ch1" not in serialized_after_purge
    assert b"mallory banned ch2" not in serialized_after_purge
    replayed._conn.close()

    recovered = EncryptedMemoryStore(mem_path, key, wal_compact_threshold=100)
    try:
        assert recovered.recall("alpha note", channel_id="ch-1", user_id="alice") == []
        assert recovered.recall("survivor cedar", channel_id="ch-1", user_id="alice") == []
        assert recovered.recall("forgetme willow", channel_id="ch-1", user_id="alice") == []
        assert len(recovered.recall("second channel", channel_id="ch-2", user_id="alice")) == 1
        assert len(recovered.recall("pinecone cabin", channel_id="ch-1", user_id="bob")) == 1
        assert recovered.recall("banned", channel_id="ch-1", user_id="mallory") == []
        assert recovered.recall("banned", channel_id="ch-2", user_id="mallory") == []
        assert recovered.count() == 2
    finally:
        recovered.close()


def test_wal_replay_cap_eviction_and_zero_plaintext(tmp_path: Path) -> None:
    store, mem_path, wal_path, key = _open_store(
        tmp_path, max_total_memories=3, wal_compact_threshold=100
    )
    now = 1_700_000_000.0
    secrets_list = [
        "aurora_borealis_01",
        "obsidian_lantern_02",
        "cobalt_compass_03",
        "vermilion_anchor_04",
    ]
    store.remember(channel_id="ch-1", user_id="u", content=secrets_list[0], now=now)
    store.compact()
    for idx, marker in enumerate(secrets_list[1:], start=1):
        store.remember(channel_id="ch-1", user_id="u", content=marker, now=now + idx)

    # Zero plaintext in BOTH .mem.enc and .wal.enc
    mem_raw = mem_path.read_bytes()
    wal_raw = wal_path.read_bytes()
    assert b"SQLite format 3" not in mem_raw
    assert b"SQLite format 3" not in wal_raw
    for marker in secrets_list:
        assert marker.encode("utf-8") not in mem_raw
        assert marker.encode("utf-8") not in wal_raw
    assert b"aurora_borealis" not in wal_raw
    assert b"vermilion_anchor" not in wal_raw
    if os.name == "posix":
        assert stat.S_IMODE(mem_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(wal_path.stat().st_mode) == 0o600

    # Simulate crash and verify cap eviction replayed identically.
    store._conn.close()
    reopened = EncryptedMemoryStore(mem_path, key, max_total_memories=3)
    try:
        assert reopened.count() == 3
        assert reopened.recall(secrets_list[0], channel_id="ch-1") == []
        for marker in secrets_list[1:]:
            assert len(reopened.recall(marker, channel_id="ch-1")) == 1
    finally:
        reopened.close()


def test_wal_tamper_detection_fails_closed(tmp_path: Path) -> None:
    store, mem_path, wal_path, key = _open_store(tmp_path, wal_compact_threshold=100)
    store.remember(channel_id="ch-1", user_id="alice", content="base record zero")
    store.compact()
    store.remember(channel_id="ch-1", user_id="alice", content="wal record one")
    store.remember(channel_id="ch-1", user_id="alice", content="wal record two")
    store.remember(channel_id="ch-1", user_id="alice", content="wal record three")
    store._conn.close()

    good_wal = wal_path.read_bytes()
    header, frames = _parse_wal_frames(good_wal)
    assert len(frames) == 3

    # 1. Flip 1 byte in ciphertext of frame 1
    flipped_ct = bytearray(good_wal)
    flipped_ct[len(header) + _WAL_FRAME_LEN_STRUCT.size + _NONCE_LEN + 2] ^= 0x01
    wal_path.write_bytes(bytes(flipped_ct))
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, key)

    # 2. Flip 1 byte in nonce of frame 2
    flipped_nonce = bytearray(good_wal)
    frame2_start = len(header) + len(frames[0])
    flipped_nonce[frame2_start + _WAL_FRAME_LEN_STRUCT.size + 1] ^= 0x04
    wal_path.write_bytes(bytes(flipped_nonce))
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, key)

    # 3. Modify header magic
    bad_magic = b"CFWAL9\x00\x00" + good_wal[len(header) :]
    wal_path.write_bytes(bad_magic)
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, key)

    # 4. Truncated header (< 8 bytes)
    wal_path.write_bytes(header[:5])
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, key)

    # 5. Drop middle frame (sequence gap: 1, 3)
    wal_path.write_bytes(header + frames[0] + frames[2])
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, key)

    # 6. Reorder frames (2, 1, 3)
    wal_path.write_bytes(header + frames[1] + frames[0] + frames[2])
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, key)

    # 7. Duplicate frame (1, 1)
    wal_path.write_bytes(header + frames[0] + frames[0])
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, key)

    # 8. Truncate trailing frame by 1 byte
    wal_path.write_bytes(good_wal[:-1])
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, key)

    # 9. Truncate inside 4-byte length prefix
    wal_path.write_bytes(header + frames[0] + frames[1][:2])
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, key)

    # 10. Invalid ciphertext length (< 16-byte GCM tag)
    wal_path.write_bytes(header + _WAL_FRAME_LEN_STRUCT.pack(8) + b"\x00" * (12 + 8))
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, key)

    # 11. Wrong key fails closed
    wal_path.write_bytes(good_wal)
    wrong_key = bytes([0x55] * 32)
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, wrong_key)


def test_sleep_compact_and_auto_compaction(tmp_path: Path) -> None:
    store, mem_path, wal_path, key = _open_store(tmp_path, wal_compact_threshold=4)
    now = 1_700_000_000.0
    try:
        store.remember(channel_id="ch-1", user_id="alice", content="first note alpha", now=now)
        store.remember(channel_id="ch-1", user_id="alice", content="second note beta", now=now)
        store.remember(channel_id="ch-1", user_id="alice", content="third note gamma", now=now)
        assert wal_path.exists()
        assert store._wal_frame_count == 3

        # 4th write hits threshold -> auto-compacts into .mem.enc and unlinks .wal.enc
        store.remember(channel_id="ch-1", user_id="alice", content="fourth note delta", now=now)
        assert mem_path.exists()
        assert not wal_path.exists()
        assert store._wal_frame_count == 0
        assert store._wal_seq == 0

        # Recall marks access_dirty (best-effort in-RAM) without leaving is_dirty stuck.
        assert len(store.recall("alpha", channel_id="ch-1")) == 1
        assert store.is_dirty is False
        assert store._access_dirty is True
        base_bytes = mem_path.read_bytes()
        store.remember(channel_id="ch-1", user_id="alice", content="fifth note epsilon", now=now)
        assert wal_path.exists()
        assert mem_path.read_bytes() == base_bytes
        assert store.is_dirty is False

        # sleep() folds WAL and access_count updates into .mem.enc and unlinks .wal.enc
        store.sleep(now=now + 60.0)
        assert not wal_path.exists()
        assert store._wal_frame_count == 0
        assert store._wal_seq == 0
        assert store._access_dirty is False
    finally:
        store.close()

    reopened = EncryptedMemoryStore(mem_path, key)
    try:
        for tok in ["alpha", "beta", "gamma", "delta", "epsilon"]:
            assert len(reopened.recall(tok, channel_id="ch-1", user_id="alice")) == 1
    finally:
        reopened.close()


def test_50k_memory_wal_vs_snapshot_benchmark(tmp_path: Path) -> None:
    store, mem_path, wal_path, key = _open_store(
        tmp_path, max_total_memories=60_000, wal_compact_threshold=500
    )
    now = 1_700_000_000.0
    total_seed = 50_000

    # Seed 50,000 rows directly into in-memory SQLite + FTS5 for fast test setup.
    mem_rows = []
    fts_rows = []
    for i in range(total_seed):
        mid = f"seed-{i:06d}"
        ch = f"ch-{i % 10}"
        uid = f"u-{i % 50}"
        content = f"Campfire archive note {i} discussing cedar trails and lantern gear"
        norm = f"archive campfire cedar discussing gear lantern note trails {i}"
        mem_rows.append((mid, ch, uid, content, norm, 1.0, 0, now - i, now - i, None))
        fts_rows.append((mid, ch, uid, content))

    store._conn.executemany(
        """
        INSERT INTO memories
            (id, channel_id, user_id, content, norm_tokens, strength, access_count,
             created_at, updated_at, expires_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        mem_rows,
    )
    store._conn.executemany(
        "INSERT INTO memories_fts (id, channel_id, user_id, content) VALUES (?, ?, ?, ?)",
        fts_rows,
    )
    store._conn.commit()
    assert store.count() == total_seed

    # Measure full snapshot compact() latency.
    compact_times_ms: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        store.compact()
        compact_times_ms.append((time.perf_counter() - t0) * 1000.0)
    compact_median_ms = statistics.median(compact_times_ms)
    base_size = mem_path.stat().st_size

    # Measure O(delta) WAL remember() latency (including fsync).
    wal_times_ms: list[float] = []
    for j in range(25):
        t0 = time.perf_counter()
        store.remember(
            channel_id="ch-1",
            user_id="u-1",
            content=f"benchmark_delta_token_{j} fast encrypted append",
            now=now + j,
            persist=True,
        )
        wal_times_ms.append((time.perf_counter() - t0) * 1000.0)
    wal_median_ms = statistics.median(wal_times_ms)
    wal_size = wal_path.stat().st_size

    print(
        f"\n[50k Benchmark] base={base_size / (1024 * 1024):.2f} MiB, "
        f"wal(25 frames)={wal_size} B, "
        f"WAL median={wal_median_ms:.3f} ms, "
        f"compact median={compact_median_ms:.2f} ms, "
        f"speedup={compact_median_ms / max(wal_median_ms, 1e-6):.1f}x"
    )

    assert wal_median_ms < 5.0
    assert compact_median_ms > wal_median_ms * 10.0

    # Verify WAL replay on top of the 50k base snapshot works accurately.
    store._conn.close()
    reopened = EncryptedMemoryStore(mem_path, key, max_total_memories=60_000)
    try:
        assert reopened.count() == total_seed + 25
        hits = reopened.recall("benchmark_delta_token_24", channel_id="ch-1", user_id="u-1")
        assert len(hits) == 1
        assert "benchmark_delta_token_24" in hits[0].content
    finally:
        reopened.close()


def test_close_after_sleep_unpersisted_and_remember_persists_all(tmp_path: Path) -> None:
    store, mem_path, wal_path, key = _open_store(tmp_path, wal_compact_threshold=100)
    now = 1_700_000_000.0
    store.remember(
        channel_id="ch-1",
        user_id="alice",
        content="expired ephemeral note",
        ttl_seconds=5,
        now=now,
    )
    store.remember(channel_id="ch-1", user_id="alice", content="survivor cedar note", now=now)
    store.compact()

    stats = store.sleep(now=now + 60.0, persist=False)
    assert stats["pruned_expired"] == 1
    assert store.is_dirty is True
    assert store._unlogged_structural_dirty is True

    store.remember(
        channel_id="ch-1",
        user_id="alice",
        content="post sleep persistent note",
        now=now + 61.0,
        persist=True,
    )
    assert store.is_dirty is False
    assert store._unlogged_structural_dirty is False
    assert not wal_path.exists()

    store.close()

    reopened = EncryptedMemoryStore(mem_path, key)
    try:
        assert reopened.count() == 2
        assert reopened.recall("expired ephemeral", channel_id="ch-1", user_id="alice") == []
        assert len(reopened.recall("survivor cedar", channel_id="ch-1", user_id="alice")) == 1
        assert len(reopened.recall("post sleep", channel_id="ch-1", user_id="alice")) == 1
    finally:
        reopened.close()


def test_recall_then_remember_clean_dirty_state_and_access_flush(tmp_path: Path) -> None:
    store, mem_path, wal_path, key = _open_store(tmp_path, wal_compact_threshold=100)
    now = 1_700_000_000.0
    first_id = store.remember(
        channel_id="ch-1", user_id="alice", content="alpha compass bearing", now=now
    )
    store.compact()
    base_bytes = mem_path.read_bytes()

    hits = store.recall("alpha compass", channel_id="ch-1", user_id="alice", now=now)
    assert len(hits) == 1
    assert store.is_dirty is False
    assert store._access_dirty is True

    store.remember(
        channel_id="ch-1", user_id="alice", content="beta lantern oil", now=now + 1, persist=True
    )
    assert wal_path.exists()
    assert mem_path.read_bytes() == base_bytes
    assert store.is_dirty is False
    assert store._access_dirty is True

    store.close()
    assert not wal_path.exists()

    reopened = EncryptedMemoryStore(mem_path, key)
    try:
        row = reopened._conn.execute(
            "SELECT access_count FROM memories WHERE id = ?", (first_id,)
        ).fetchone()
        assert row is not None and int(row["access_count"]) == 1
        assert len(reopened.recall("beta lantern", channel_id="ch-1", user_id="alice")) == 1
    finally:
        reopened.close()


def test_update_access_wal_frame_replay(tmp_path: Path) -> None:
    store, mem_path, wal_path, key = _open_store(tmp_path, wal_compact_threshold=100)
    mem_id = store.remember(channel_id="ch-1", user_id="alice", content="replay access counter")
    store.compact()
    store._append_wal_frame({"op": "update_access", "ids": [mem_id]})
    store._conn.close()

    reopened = EncryptedMemoryStore(mem_path, key)
    try:
        row = reopened._conn.execute(
            "SELECT access_count FROM memories WHERE id = ?", (mem_id,)
        ).fetchone()
        assert row is not None and int(row["access_count"]) == 1
    finally:
        reopened.close()


def test_keyfile_permission_warning_and_wal_parent_fsync(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name != "posix":
        pytest.skip("POSIX permission & dir fsync semantics")

    key_path = tmp_path / "loose.key"
    _ = load_or_create_memory_key(key_path)
    os.chmod(key_path, 0o644)
    with caplog.at_level(logging.WARNING, logger="campfire_companion.memory"):
        key = load_or_create_memory_key(key_path)
    assert any("0644" in rec.message for rec in caplog.records)

    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def tracking_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", tracking_fsync)
    mem_path = tmp_path / "fsync.mem.enc"
    store = EncryptedMemoryStore(mem_path, key, wal_compact_threshold=100)
    try:
        # Creating a brand-new .wal.enc fsyncs both the file fd and parent directory fd (>= 2).
        store.remember(channel_id="ch-1", user_id="alice", content="first wal write")
        assert len(fsync_calls) >= 2
        # Second append to existing .wal.enc fsyncs only the file fd (1 call).
        fsync_calls.clear()
        store.remember(channel_id="ch-1", user_id="alice", content="second wal write")
        assert len(fsync_calls) == 1
    finally:
        store.close()
