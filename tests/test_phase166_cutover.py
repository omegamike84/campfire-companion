"""Phase 16.6 tests: external-content FTS5 migration, offloaded sleep & bot event forwarding."""

from __future__ import annotations

import asyncio
import os
import sqlite3
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from campfire_companion.memory import _MAGIC, _NONCE_LEN, EncryptedMemoryStore


def test_external_content_fts5_schema_and_legacy_migration(tmp_path: Path) -> None:
    key = os.urandom(32)
    mem_path = tmp_path / "companion.mem.enc"

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE memories (
            id TEXT PRIMARY KEY,
            channel_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            content TEXT NOT NULL,
            norm_tokens TEXT NOT NULL,
            strength REAL NOT NULL DEFAULT 1.0,
            access_count INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            expires_at REAL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE memories_fts USING fts5(
            id UNINDEXED,
            channel_id UNINDEXED,
            user_id UNINDEXED,
            content
        )
        """
    )
    conn.execute(
        """
        INSERT INTO memories (id, channel_id, user_id, content, norm_tokens, strength,
                              access_count, created_at, updated_at, expires_at)
        VALUES ('m1', 'ch1', 'u1', 'alpha beta gamma', 'alpha beta gamma', 1.0, 0, 1.0, 1.0, NULL)
        """
    )
    conn.execute(
        "INSERT INTO memories_fts (id, channel_id, user_id, content) "
        "VALUES ('m1', 'ch1', 'u1', 'alpha beta gamma')"
    )
    conn.commit()
    raw = conn.serialize()
    conn.close()

    nonce = os.urandom(_NONCE_LEN)
    ct = AESGCM(key).encrypt(nonce, raw, _MAGIC)
    mem_path.write_bytes(_MAGIC + nonce + ct)

    store = EncryptedMemoryStore(mem_path, key)
    try:
        sql_row = store._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'memories_fts'"
        ).fetchone()
        assert sql_row is not None
        assert "content='memories'" in str(sql_row[0]).lower()

        hits = store.recall("beta", channel_id="ch1", user_id="u1")
        assert len(hits) == 1
        assert hits[0].id == "m1"

        m2 = store.remember(channel_id="ch1", user_id="u1", content="delta epsilon zeta")
        assert len(store.recall("epsilon", channel_id="ch1")) == 1
        assert store.forget_user_memories("u1", channel_id="ch1", compact_now=True) == 2
        assert store.recall("alpha", channel_id="ch1") == []
        assert store.recall("epsilon", channel_id="ch1") == []
        assert m2
    finally:
        store.close()


@pytest.mark.asyncio
async def test_sleep_offload_runs_cleanly(tmp_path: Path) -> None:
    store = EncryptedMemoryStore(tmp_path / "m.mem.enc", os.urandom(32))
    try:
        store.remember(channel_id="c1", user_id="u1", content="camping lantern batteries")
        stats = await asyncio.to_thread(store.sleep, persist=False)
        await store.save_async()
        assert isinstance(stats, dict)
        assert store.count() == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_runner_forwards_treekem_and_migration_events(tmp_path: Path) -> None:
    from campfire_sdk import CampfireClient, crypto

    from campfire_companion.runner import CompanionRunner

    stew_kps = [crypto.sig_keygen() for _ in range(3)]
    stewards = [
        {
            "steward_sig_fp": crypto.sig_fingerprint_sha384(kp.public_key).hex(),
            "steward_sig_pub": crypto.b64_encode(kp.public_key),
        }
        for kp in stew_kps
    ]
    cid = crypto.compute_community_id(2, [s["steward_sig_fp"] for s in stewards])
    new_srv = crypto.sig_keygen()
    new_fp = crypto.sig_fingerprint_sha384(new_srv.public_key).hex()
    payload = crypto.build_migration_cert_payload(
        community_id=cid,
        old_domain="old.example",
        new_domain="new.example",
        new_api_base_url="https://new.example",
        new_server_sig_pub=new_srv.public_key,
        new_server_sig_fp=new_fp,
        monotonic_seq=1,
        threshold=2,
        issued_at=1766880000,
        reason="cutover",
    )
    cert_m1 = {
        **payload,
        "quorum_sigs": [crypto.sign_migration_cert(payload, stew_kps[0].private_key)],
    }
    cert_m = {
        **payload,
        "quorum_sigs": [
            crypto.sign_migration_cert(payload, stew_kps[0].private_key),
            crypto.sign_migration_cert(payload, stew_kps[1].private_key),
        ],
    }

    client = CampfireClient(
        "https://old.example",
        access_token="tok",
        user_id="01950000-0000-7000-8000-00000000u001",
        device_id="01950000-0000-7000-8000-00000000dev1",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
    )
    client.pin_community_root({"community_id": cid, "quorum_threshold": 2, "stewards": stewards})
    mem = EncryptedMemoryStore(tmp_path / "r.mem.enc", os.urandom(32))
    runner = CompanionRunner(client, mem)
    try:
        await runner.handle_event(
            {"type": "treekem_commit", "payload": {"channel_id": "ch1", "epoch": 2}}
        )
        await runner.handle_event(
            {"type": "community_migration_announced", "payload": {"cert": cert_m1}}
        )
        assert client.base_url == "https://old.example"
        await runner.handle_event(
            {"type": "community_migration_announced", "payload": {"cert": cert_m}}
        )
        assert client.base_url == "https://new.example"
    finally:
        await client.close()
        mem.close()
