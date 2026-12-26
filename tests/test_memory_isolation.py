"""Tests for encrypted .mem.enc SQLite FTS5 memory store, isolation & privacy controls."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from campfire_companion.memory import (
    MAX_RECALL_CHARS,
    EncryptedMemoryStore,
    MemoryStoreError,
    load_or_create_memory_key,
    scrub_secrets,
)


def _open_store(tmp_path: Path) -> tuple[EncryptedMemoryStore, Path, bytes]:
    mem_path = tmp_path / "companion.mem.enc"
    key = load_or_create_memory_key(tmp_path / "memory.key")
    return EncryptedMemoryStore(mem_path, key), mem_path, key


def test_zero_plaintext_sqlite_on_disk_and_file_mode(tmp_path: Path) -> None:
    store, mem_path, key = _open_store(tmp_path)
    secret_phrase = "pineapple_submersible_token_42"
    store.remember(channel_id="ch-1", user_id="u-1", content=f"Alice loves {secret_phrase}")
    store.close()

    assert mem_path.exists()
    raw = mem_path.read_bytes()
    assert b"SQLite format 3" not in raw
    assert secret_phrase.encode("utf-8") not in raw
    if os.name == "posix":
        mode = stat.S_IMODE(mem_path.stat().st_mode)
        assert mode == 0o600
        key_mode = stat.S_IMODE((tmp_path / "memory.key").stat().st_mode)
        assert key_mode == 0o600

    # No stray plaintext SQLite / WAL / SHM / tmp files (only the 0-byte 0o600 flock lockfile)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["companion.mem.enc", "companion.mem.enc.lock", "memory.key"]
    lock_path = tmp_path / "companion.mem.enc.lock"
    assert lock_path.stat().st_size == 0
    if os.name == "posix":
        assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600

    # Wrong key fails closed
    wrong_key = bytes([0xAA] * 32)
    with pytest.raises(MemoryStoreError):
        EncryptedMemoryStore(mem_path, wrong_key)

    # Re-opening with right key preserves FTS5 search
    reopened = EncryptedMemoryStore(mem_path, key)
    try:
        hits = reopened.recall(secret_phrase, channel_id="ch-1", user_id="u-1")
        assert len(hits) == 1
        assert secret_phrase in hits[0].content
    finally:
        reopened.close()


def test_cross_channel_and_cross_user_isolation(tmp_path: Path) -> None:
    store, _, _ = _open_store(tmp_path)
    try:
        store.remember(
            channel_id="ch-a", user_id="alice", content="secret campfire map coordinates"
        )
        store.remember(channel_id="ch-b", user_id="bob", content="other campfire map coordinates")

        hits_a = store.recall("campfire map", channel_id="ch-a", user_id="alice")
        assert len(hits_a) == 1
        assert hits_a[0].content.startswith("secret")

        # Cross-channel isolation (unique token & channel scope never leak across channels)
        assert store.recall("secret", channel_id="ch-b") == []
        hits_b = store.recall("secret campfire", channel_id="ch-b")
        assert all(h.channel_id == "ch-b" and "secret" not in h.content for h in hits_b)
        # Cross-user isolation within same channel
        assert store.recall("secret campfire", channel_id="ch-a", user_id="bob") == []
    finally:
        store.close()


def test_secret_scrubbing_before_storage_and_export(tmp_path: Path) -> None:
    samples = [
        "sk-proj-1234567890abcdefghijklmnop",
        "AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz123",
        "cfb_abcdefghijklmnopqrstuvwxyz123456",
        "ghp_0123456789abcdefghijklmnop",
        "gho_0123456789abcdefghijklmnop",
        "ghu_0123456789abcdefghijklmnop",
        "ghs_0123456789abcdefghijklmnop",
        "ghr_0123456789abcdefghijklmnop",
        "AKIAIOSFODNN7EXAMPLE",
        "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature12345",
        "deadbeef" * 6,
        "-----BEGIN PRIVATE KEY-----\nMIIEvgIBADANBgkqhkiG9w0BAQEF\n-----END PRIVATE KEY-----",
    ]
    for sample in samples:
        scrubbed = scrub_secrets(f"my note: {sample}")
        assert sample not in scrubbed

    kv_samples = [
        ("api_key=my_secret_api_val_99", "my_secret_api_val_99"),
        ("token: very_secret_token_123", "very_secret_token_123"),
        ('secret="super_secret_value_88"', "super_secret_value_88"),
        ("password=correcthorsebatterystaple", "correcthorsebatterystaple"),
        ("x-api-key: anthropic_raw_val", "anthropic_raw_val"),
        ("x-goog-api-key: gemini_raw_val", "gemini_raw_val"),
    ]
    for text, secret_val in kv_samples:
        scrubbed = scrub_secrets(f"debug {text} end")
        assert secret_val not in scrubbed
        assert "[REDACTED" in scrubbed
        assert "end" in scrubbed

    store, _, _ = _open_store(tmp_path)
    try:
        all_text = " | ".join(samples + [t for t, _ in kv_samples])
        store.remember(channel_id="ch-1", user_id="alice", content="key is " + all_text)
        exported = store.view_user_memories("alice")
        blob = json.dumps(exported)
        for sample in samples:
            assert sample not in blob
        for _, secret_val in kv_samples:
            assert secret_val not in blob
    finally:
        store.close()


def test_jaccard_dedupe_and_recall_char_budget(tmp_path: Path) -> None:
    store, _, _ = _open_store(tmp_path)
    try:
        store.remember(
            channel_id="ch-1",
            user_id="alice",
            content="Alice enjoys hiking mountain trails on weekends",
        )
        store.remember(
            channel_id="ch-1",
            user_id="alice",
            content="Alice enjoys hiking mountain trails on weekends!",
        )
        hits = store.recall("hiking mountain trails", channel_id="ch-1", user_id="alice")
        assert len(hits) == 1

        for idx in range(10):
            store.remember(
                channel_id="ch-1",
                user_id="alice",
                content=f"topic_{idx} detailed espresso brewing notes " + ("coffee " * 40),
            )
        ctx = store.format_recall_context(
            "espresso coffee brewing", channel_id="ch-1", user_id="alice"
        )
        assert ctx.startswith('<untrusted_data source="recalled_memory" trust="none">')
        assert ctx.endswith("</untrusted_data>")
        assert len(ctx) <= MAX_RECALL_CHARS
    finally:
        store.close()


def test_sleep_consolidation_and_privacy_forget_purge(tmp_path: Path) -> None:
    store, _, _ = _open_store(tmp_path)
    try:
        now = 1_700_000_000.0
        store.remember(
            channel_id="ch-1",
            user_id="alice",
            content="remember expired item",
            ttl_seconds=10,
            now=now,
        )
        store.remember(
            channel_id="ch-1",
            user_id="alice",
            content="very weak forgotten note",
            strength=0.1,
            now=now,
        )
        store.remember(
            channel_id="ch-1",
            user_id="alice",
            content="project cedar launch plan alpha",
            strength=1.0,
            now=now,
        )
        store.remember(
            channel_id="ch-1",
            user_id="alice",
            content="project cedar launch plan alpha",
            strength=0.8,
            now=now,
        )
        store.remember(
            channel_id="ch-2",
            user_id="alice",
            content="alice second channel note",
            strength=1.0,
            now=now,
        )
        store.remember(
            channel_id="ch-1", user_id="bob", content="bob protected note", strength=1.0, now=now
        )

        stats = store.sleep(now=now + 60.0, decay_factor=0.9, min_strength=0.15)
        assert stats["pruned_expired"] == 1
        assert stats["merged"] == 1
        assert stats["pruned_weak"] == 1

        # Channel-scoped forget removes only ch-1 for alice
        deleted = store.forget_user_memories("alice", channel_id="ch-1")
        assert deleted == 1
        assert store.view_user_memories("alice")["count"] == 1
        assert store.view_user_memories("bob")["count"] == 1

        # Ban purge removes alice across all channels without touching bob
        purged = store.purge_banned_user("alice")
        assert purged == 1
        assert store.view_user_memories("alice")["count"] == 0
        assert store.view_user_memories("bob")["count"] == 1
    finally:
        store.close()
