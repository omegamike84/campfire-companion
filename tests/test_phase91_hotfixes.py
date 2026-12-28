"""Phase 9.1 Wave 1C regression tests (Items 8 & 9)."""

from __future__ import annotations

import asyncio
import fcntl
import json
import secrets
import threading
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from campfire_sdk import crypto
from campfire_sdk.client import CampfireClient
from campfire_sdk.models import DeviceKey, build_text_envelope

from campfire_companion import memory as memory_mod
from campfire_companion import providers as providers_mod
from campfire_companion.memory import (
    MAX_TOTAL_MEMORIES,
    EncryptedMemoryStore,
    load_or_create_memory_key,
    scrub_secrets,
)
from campfire_companion.providers import (
    MAX_RESPONSE_BYTES,
    ProviderConfig,
    ProviderError,
    generate_reply,
)
from campfire_companion.runner import CompanionRunner, CompanionRuntimeConfig
from campfire_companion.ssrf import (
    SsrfValidationError,
    async_validate_and_resolve_endpoint,
    async_validate_provider_endpoint_url,
    validate_and_resolve_endpoint,
)


def _make_signed_text_event(
    *,
    channel_id: str,
    epoch: int,
    cek: bytes,
    author_id: str,
    sender_device_id: str,
    sender_sig_priv: bytes,
    text: str,
) -> dict:
    msg_id = str(uuid4())
    enc = crypto.encrypt_message(
        cek=cek,
        channel_id=channel_id,
        obj_uuid=msg_id,
        author_id=author_id,
        epoch=epoch,
        plaintext=build_text_envelope(text).to_bytes(),
    )
    sig = crypto.sign_message(sender_sig_priv, enc.aad, enc.nonce, enc.ciphertext)
    return {
        "type": "message_created",
        "payload": {
            "id": msg_id,
            "channel_id": channel_id,
            "author_id": author_id,
            "sender_device_id": sender_device_id,
            "epoch": epoch,
            "reply_to_id": None,
            "message_type": "default",
            "nonce": crypto.b64_encode(enc.nonce),
            "ciphertext": crypto.b64_encode(enc.ciphertext),
            "sender_sig": crypto.b64_encode(sig),
        },
    }


def _setup_client_with_peer(
    server_handler,
) -> tuple[CampfireClient, str, str, str, str, bytes, bytes]:
    channel_id = str(uuid4())
    bot_id = str(uuid4())
    bot_device_id = str(uuid4())
    alice_id = str(uuid4())
    alice_device_id = str(uuid4())
    cek = b"\x55" * 32

    bot_sig_kp = crypto.sig_keygen()
    bot_kem_kp = crypto.kem_keygen()
    alice_sig_kp = crypto.sig_keygen()
    alice_kem_kp = crypto.kem_keygen()
    alice_self_sig = crypto.sign_device_self_sig(
        alice_sig_kp.private_key,
        alice_device_id,
        alice_sig_kp.public_key,
        alice_kem_kp.public_key,
    )
    client = CampfireClient(
        "https://campfire.example.org",
        bot_token="cfb_test_token_phase91_123456",
        device_id=bot_device_id,
        user_id=bot_id,
        sig_keypair=bot_sig_kp,
        kem_keypair=bot_kem_kp,
        transport=httpx.MockTransport(server_handler),
    )
    client.set_channel_cek(channel_id, 1, cek)
    client._device_key_cache[alice_device_id.lower()] = DeviceKey(
        user_id=alice_id,
        username="alice",
        device_id=alice_device_id,
        ik_sig_pub=alice_sig_kp.public_key,
        dk_kem_pub=alice_kem_kp.public_key,
        device_self_sig=alice_self_sig,
        fingerprint_sha384=crypto.sig_fingerprint_sha384(alice_sig_kp.public_key).hex(),
    )
    return client, channel_id, bot_id, alice_id, alice_device_id, cek, alice_sig_kp.private_key


# ---------------------------------------------------------------------------
# Item 8a: Full IPv6 SSRF unwrapping, %zone_id rejection, async DNS to_thread
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        # NAT64 well-known (64:ff9b::/96)
        "https://[64:ff9b::127.0.0.1]/v1",
        "https://[64:ff9b::169.254.169.254]/latest/meta-data",
        "https://[64:ff9b::93.184.216.34]/v1",
        # NAT64 local-use (64:ff9b:1::/48)
        "https://[64:ff9b:1::1]/v1",
        "https://[64:ff9b:1:2::7f00:1]/v1",
        # Teredo (2001:0000::/32)
        "https://[2001:0000:4136:e378:8000:63bf:3fff:fdd2]/v1",
        "https://[2001::1]/v1",
        # 6to4 (2002::/16)
        "https://[2002:7f00:0001::1]/v1",
        "https://[2002:a9fe:a9fe::1]/latest/meta-data",
        "https://[2002:5db8:d822::1]/v1",
        # Zone identifiers
        "https://[fe80::1%eth0]/v1",
        "https://[fe80::1%25eth0]/v1",
        "https://[::1%lo]/v1",
    ],
)
def test_ssrf_blocks_ipv6_transition_and_zone_ids(bad_url: str) -> None:
    with pytest.raises(SsrfValidationError):
        validate_and_resolve_endpoint(bad_url, provider_kind="openai", resolve_dns=False)

    # Remains blocked even for allowlisted Ollama hosts!
    with pytest.raises(SsrfValidationError):
        validate_and_resolve_endpoint(
            bad_url,
            provider_kind="ollama",
            allow_local_endpoint=True,
            ollama_allowlist=(
                "64:ff9b::127.0.0.1",
                "64:ff9b:1::1",
                "2001::1",
                "2002:7f00:0001::1",
                "fe80::1%eth0",
            ),
            resolve_dns=False,
        )


@pytest.mark.parametrize(
    "bad_ip",
    [
        "64:ff9b::127.0.0.1",
        "64:ff9b:1::7f00:1",
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
        "2002:7f00:0001::1",
        "2002:a9fe:a9fe::1",
        "fe80::1%eth0",
    ],
)
def test_ssrf_blocks_ipv6_transition_and_zone_dns_answers(bad_ip: str) -> None:
    with pytest.raises(SsrfValidationError):
        validate_and_resolve_endpoint(
            "https://evil.example.com/v1",
            provider_kind="openai",
            dns_resolver=lambda _h, _p, _ip=bad_ip: [_ip],
        )


@pytest.mark.asyncio
async def test_async_ssrf_uses_to_thread_for_dns() -> None:
    loop_thread_id = threading.get_ident()
    resolver_thread_ids: list[int] = []

    def tracking_resolver(_host: str, _port: int) -> list[str]:
        resolver_thread_ids.append(threading.get_ident())
        return ["93.184.216.34"]

    url, ips = await async_validate_and_resolve_endpoint(
        "https://api.openai.com/v1",
        provider_kind="openai",
        dns_resolver=tracking_resolver,
    )
    assert url == "https://api.openai.com/v1"
    assert ips == ("93.184.216.34",)
    assert len(resolver_thread_ids) == 1
    assert resolver_thread_ids[0] != loop_thread_id

    norm = await async_validate_provider_endpoint_url(
        "https://api.openai.com/v1",
        provider_kind="openai",
        dns_resolver=tracking_resolver,
    )
    assert norm == "https://api.openai.com/v1"

    with pytest.raises(SsrfValidationError):
        await async_validate_and_resolve_endpoint(
            "https://evil.example.com/v1",
            provider_kind="openai",
            dns_resolver=lambda _h, _p: ["64:ff9b::10.0.0.1"],
        )


# ---------------------------------------------------------------------------
# Item 8b: 1 MiB streaming response cap & _PinnedDnsTransport aclose in finally
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_provider_aborts_oversized_content_length_and_streaming_body() -> None:
    assert MAX_RESPONSE_BYTES == 1_048_576
    cfg = ProviderConfig(provider_kind="openai", model_name="gpt-4o-mini", api_key="sk-test-123456")

    # 1. Declared Content-Length > 1 MiB aborts before reading stream chunks
    chunk_pulled = False

    class OversizedDeclaredStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal chunk_pulled
            chunk_pulled = True
            yield b"x" * 16

    def declared_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-length": str(MAX_RESPONSE_BYTES + 1)},
            stream=OversizedDeclaredStream(),
        )

    with pytest.raises(ProviderError, match="exceeded maximum allowed size"):
        await generate_reply(
            cfg,
            system_prompt="SYS",
            messages=[{"role": "user", "content": "hi"}],
            transport=httpx.MockTransport(declared_handler),
            dns_resolver=lambda _h, _p: ["93.184.216.34"],
        )
    assert chunk_pulled is False

    # 2. Chunked stream (no Content-Length) exceeding 1 MiB aborts mid-stream
    chunks_yielded = 0

    class HugeChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal chunks_yielded
            for _ in range(16):
                chunks_yielded += 1
                yield b"a" * (128 * 1024)  # 128 KiB per chunk; exceeds 1 MiB on 9th chunk

    def chunked_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=HugeChunkedStream())

    with pytest.raises(ProviderError, match="exceeded maximum allowed size"):
        await generate_reply(
            cfg,
            system_prompt="SYS",
            messages=[{"role": "user", "content": "hi"}],
            transport=httpx.MockTransport(chunked_handler),
            dns_resolver=lambda _h, _p: ["93.184.216.34"],
        )
    # Aborted immediately on the chunk that pushed buffer past 1 MiB (9 * 128 KiB)
    assert chunks_yielded == 9


@pytest.mark.asyncio
async def test_pinned_dns_transport_aclose_called_on_success_and_errors(monkeypatch) -> None:
    events: list[str] = []
    mode = {"kind": "ok"}

    class SpyPinnedTransport(httpx.AsyncBaseTransport):
        def __init__(self, expected_host: str, pinned_ips: tuple[str, ...]) -> None:
            self.expected_host = expected_host
            self.pinned_ips = pinned_ips

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if mode["kind"] == "ok":
                return httpx.Response(
                    200,
                    json={
                        "model": "gpt-4o-mini",
                        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                    },
                )
            if mode["kind"] == "oversize":

                class BigStream(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        yield b"z" * (MAX_RESPONSE_BYTES + 10)

                return httpx.Response(200, stream=BigStream())
            raise httpx.ConnectError("boom", request=request)

        async def aclose(self) -> None:
            events.append(f"aclose:{mode['kind']}")

    monkeypatch.setattr(providers_mod, "_PinnedDnsTransport", SpyPinnedTransport)
    cfg = ProviderConfig(provider_kind="openai", model_name="gpt-4o-mini", api_key="sk-test-123456")

    # Success path
    mode["kind"] = "ok"
    reply = await generate_reply(
        cfg,
        system_prompt="SYS",
        messages=[{"role": "user", "content": "hi"}],
        dns_resolver=lambda _h, _p: ["93.184.216.34"],
    )
    assert reply.text == "ok"
    assert "aclose:ok" in events

    # Oversize abort path
    mode["kind"] = "oversize"
    with pytest.raises(ProviderError, match="exceeded maximum allowed size"):
        await generate_reply(
            cfg,
            system_prompt="SYS",
            messages=[{"role": "user", "content": "hi"}],
            dns_resolver=lambda _h, _p: ["93.184.216.34"],
        )
    assert "aclose:oversize" in events

    # Transport error path
    mode["kind"] = "error"
    with pytest.raises(ProviderError, match="Provider transport error"):
        await generate_reply(
            cfg,
            system_prompt="SYS",
            messages=[{"role": "user", "content": "hi"}],
            dns_resolver=lambda _h, _p: ["93.184.216.34"],
        )
    assert "aclose:error" in events


# ---------------------------------------------------------------------------
# Item 8c: BIP-39 mnemonic & 43-char base64url reset token scrubbing
# ---------------------------------------------------------------------------


def test_scrub_secrets_redacts_bip39_and_reset_tokens_without_prose_false_positives() -> None:
    # Unlabeled 24-word BIP-39 mnemonic
    mnemonic_24 = (
        "abandon ability able about above absent absorb abstract "
        "absurd abuse access accident account accuse achieve acid "
        "acoustic acquire across act action actor actress actual"
    )
    scrubbed_24 = scrub_secrets(f"save this: {mnemonic_24}.")
    assert "abandon ability able" not in scrubbed_24
    assert "[REDACTED_MNEMONIC]" in scrubbed_24

    # Labeled 24-word repeated test vector
    repeated_24 = " ".join(["abandon"] * 23 + ["art"])
    scrubbed_rep = scrub_secrets(f"recovery phrase: {repeated_24}")
    assert "abandon abandon abandon" not in scrubbed_rep
    assert "[REDACTED_MNEMONIC]" in scrubbed_rep

    # Labeled 12-word recovery phrase
    mnemonic_12 = (
        "legal winner thank year wave sausage worth useful legal winner thank yellow"
    )
    scrubbed_12 = scrub_secrets(f"my seed phrase is {mnemonic_12}")
    assert "sausage worth useful" not in scrubbed_12
    assert "[REDACTED_MNEMONIC]" in scrubbed_12

    # 43-char base64url reset token (standalone + URL path)
    tok = ""
    while not (
        any(c.islower() for c in tok)
        and any(c.isupper() for c in tok)
        and any(c.isdigit() for c in tok)
    ):
        tok = secrets.token_urlsafe(32)
    assert len(tok) == 43
    assert tok not in scrub_secrets(f"here is {tok} keep safe")
    assert "[REDACTED_TOKEN]" in scrub_secrets(f"here is {tok} keep safe")

    alpha_43 = "AbCdEfGhIjKlMnOpQrStUvWxYzAbCdEfGhIjKlMnOpQ"
    assert len(alpha_43) == 43
    reset_url = f"campfire://reset-password/example.org/{alpha_43}"
    assert alpha_43 not in scrub_secrets(reset_url)
    assert "[REDACTED_TOKEN]" in scrub_secrets(reset_url)

    # Negative tests: normal English prose MUST NOT be redacted!
    normal_samples = [
        (
            "we went hiking along the mountain trail yesterday and saw three deer "
            "near the quiet creek before sunset while sharing warm roasted coffee together"
        ),
        (
            "developers usually enjoy writing clean modular python code because "
            "automated tests catch subtle bugs early before users ever notice weird failures"
        ),
        "coffee beans arrive monday morning please store sealed bags inside pantry shelf",
        "backup Server Notes Meeting Minutes Discussed Release Schedule For Next Quarter Easily",
        "order id 550e8400-e29b-41d4-a716-446655440000 was shipped today",
        "see https://example.org/docs/getting-started-with-campfire-configuration",
    ]
    for sample in normal_samples:
        assert scrub_secrets(sample) == sample


# ---------------------------------------------------------------------------
# Item 9a: Non-blocking WS prompt dispatch, Semaphore(4), per-channel order, shutdown cancel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ws_prompt_dispatch_semaphore_ordering_and_shutdown_cancel(
    tmp_path: Path, monkeypatch
) -> None:
    sent_order: list[tuple[str, str]] = []
    in_flight = 0
    max_in_flight = 0
    release_all = asyncio.Event()
    started_four = asyncio.Event()

    def server_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/api/v1/bots/me":
            return httpx.Response(200, json={"username": "sage"})
        if req.method == "GET" and req.url.path == "/api/v1/bots/me/ai-config":
            return httpx.Response(
                200,
                json={
                    "bot_user_id": bot_id,
                    "enabled": True,
                    "provider_kind": "openai",
                    "model_name": "gpt-4o-mini",
                    "user_cooldown_seconds": 0,
                    "memory_enabled": True,
                    "allowed_actions": [],
                },
            )
        if req.method == "GET" and req.url.path == "/api/v1/bots/me/memory-requests":
            return httpx.Response(200, json=[])
        if req.method == "POST" and req.url.path == "/api/v1/bots/me/ai-usage":
            return httpx.Response(200, json={"budget_exceeded": False})
        if req.method == "POST" and req.url.path.endswith("/messages"):
            body = json.loads(req.content.decode("utf-8"))
            ch = req.url.path.split("/")[-2]
            sent_order.append((ch, body["id"]))
            return httpx.Response(201, json={"id": body["id"]})
        return httpx.Response(200, json={})

    client, ch1, bot_id, alice_id, alice_dev, cek, alice_priv = _setup_client_with_peer(
        server_handler
    )
    # Prepare 5 additional channels so we test > Semaphore(4) concurrency
    channels = [ch1, *(str(uuid4()) for _ in range(5))]
    for ch in channels:
        client.set_channel_cek(ch, 1, cek)

    async def slow_provider(req: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if in_flight == 4:
            started_four.set()
        try:
            await release_all.wait()
            payload = json.loads(req.content.decode("utf-8"))
            user_content = payload["messages"][1]["content"]
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "message": {"content": f"reply:{user_content[-20:]}"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"total_tokens": 5},
                },
            )
        finally:
            in_flight -= 1

    mem_key = load_or_create_memory_key(tmp_path / "memory.key")
    memory = EncryptedMemoryStore(tmp_path / "companion.mem.enc", mem_key)
    runner = CompanionRunner(
        client,
        memory,
        bot_username="sage",
        provider_transport=httpx.MockTransport(slow_provider),
        dns_resolver=lambda _h, _p: ["93.184.216.34"],
        memory_save_debounce_seconds=0.05,
        initial_config=CompanionRuntimeConfig(
            bot_user_id=bot_id,
            enabled=True,
            provider_kind="openai",
            model_name="gpt-4o-mini",
            user_cooldown_seconds=0,
            memory_enabled=True,
        ),
    )

    try:
        # Dispatch 6 distinct channels non-blockingly (wait_for_prompts=False)
        for idx, ch in enumerate(channels):
            ev = _make_signed_text_event(
                channel_id=ch,
                epoch=1,
                cek=cek,
                author_id=alice_id,
                sender_device_id=alice_dev,
                sender_sig_priv=alice_priv,
                text=f"@sage msg-{idx}",
            )
            await asyncio.wait_for(runner.handle_event(ev, wait_for_prompts=False), timeout=0.5)

        await asyncio.wait_for(started_four.wait(), timeout=2.0)
        assert max_in_flight == 4
        assert len(runner._prompt_tasks) == 6

        release_all.set()
        await asyncio.gather(*list(runner._prompt_tasks))
        assert len(sent_order) == 6
        assert runner._channel_locks == {}
        assert runner._channel_lock_refs == {}

        # Per-channel strict FIFO ordering test
        ch_order: list[str] = []
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        async def ordered_provider(req: httpx.Request) -> httpx.Response:
            txt = json.loads(req.content.decode("utf-8"))["messages"][1]["content"]
            user_section = txt.split("User message", 1)[-1]
            marker = "FIRST" if "FIRST_PROMPT" in user_section else "SECOND"
            ch_order.append(f"start:{marker}")
            if marker == "FIRST":
                first_entered.set()
                await release_first.wait()
            ch_order.append(f"end:{marker}")
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"content": marker}, "finish_reason": "stop"}],
                    "usage": {"total_tokens": 3},
                },
            )

        runner._provider_transport = httpx.MockTransport(ordered_provider)
        ev1 = _make_signed_text_event(
            channel_id=ch1,
            epoch=1,
            cek=cek,
            author_id=alice_id,
            sender_device_id=alice_dev,
            sender_sig_priv=alice_priv,
            text="@sage FIRST_PROMPT",
        )
        ev2 = _make_signed_text_event(
            channel_id=ch1,
            epoch=1,
            cek=cek,
            author_id=alice_id,
            sender_device_id=alice_dev,
            sender_sig_priv=alice_priv,
            text="@sage SECOND_PROMPT",
        )
        await runner.handle_event(ev1, wait_for_prompts=False)
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)
        await runner.handle_event(ev2, wait_for_prompts=False)
        await asyncio.sleep(0.05)
        # SECOND MUST NOT have started while FIRST holds channel lock
        assert ch_order == ["start:FIRST"]
        release_first.set()
        await asyncio.gather(*list(runner._prompt_tasks))
        assert ch_order == ["start:FIRST", "end:FIRST", "start:SECOND", "end:SECOND"]

        # Graceful shutdown cancels in-flight prompt tasks cleanly AND flushes dirty memory
        blocked_event = asyncio.Event()

        async def blocking_provider(_req: httpx.Request) -> httpx.Response:
            await blocked_event.wait()
            return httpx.Response(200, json={})

        runner._provider_transport = httpx.MockTransport(blocking_provider)
        mem_path = tmp_path / "companion.mem.enc"
        mem_path.unlink(missing_ok=True)
        runner.memory_save_debounce_seconds = 60.0

        async def fake_listen_ws(*_args, **_kwargs):
            yield _make_signed_text_event(
                channel_id=ch1,
                epoch=1,
                cek=cek,
                author_id=alice_id,
                sender_device_id=alice_dev,
                sender_sig_priv=alice_priv,
                text="@sage SHUTDOWN_UNFLUSHED_NOTE",
            )
            await asyncio.sleep(0.05)
            runner.stop()

        async def noop_ensure(**_kwargs):
            return None

        monkeypatch.setattr(client, "listen_ws", fake_listen_ws)
        monkeypatch.setattr(client, "ensure_bot_device_registered", noop_ensure)
        monkeypatch.setattr(runner.bot, "sync_commands", lambda: asyncio.sleep(0))

        await asyncio.wait_for(runner.run(), timeout=3.0)
        assert len(runner._prompt_tasks) == 0
        # Note was durably persisted immediately via O(delta) .wal.enc despite 60s debounce
        wal_path = mem_path.with_name(f"{mem_path.name}.wal.enc")
        assert wal_path.exists() or mem_path.exists()
        reopened = EncryptedMemoryStore(mem_path, mem_key)
        try:
            hits = reopened.recall("SHUTDOWN_UNFLUSHED_NOTE", channel_id=ch1, user_id=alice_id)
            assert len(hits) == 1
        finally:
            reopened.close()
    finally:
        await client.close()
        memory.close()


# ---------------------------------------------------------------------------
# Item 9b: MAX_TOTAL_MEMORIES deterministic eviction, flock locking, debounce
# ---------------------------------------------------------------------------


def test_memory_cap_deterministic_oldest_eviction(tmp_path: Path) -> None:
    assert MAX_TOTAL_MEMORIES == 10_000
    key = load_or_create_memory_key(tmp_path / "memory.key")
    store = EncryptedMemoryStore(tmp_path / "cap.mem.enc", key, max_total_memories=5)
    try:
        # Insert 8 entries; first two share the same timestamp to verify rowid tie-break
        tokens = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
        timestamps = [100.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0]
        for tok, ts in zip(tokens, timestamps, strict=True):
            store.remember(
                channel_id="ch-1",
                user_id="alice",
                content=f"{tok}camp",
                now=ts,
                persist=False,
            )
        assert store.count() == 5
        # Oldest 3 (alpha, bravo, charlie) evicted from BOTH memories and memories_fts
        for tok in tokens[:3]:
            assert store.recall(f"{tok}camp", channel_id="ch-1") == []
        for tok in tokens[3:]:
            hits = store.recall(f"{tok}camp", channel_id="ch-1")
            assert len(hits) == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_memory_flock_locking_and_debounced_async_save(tmp_path: Path, monkeypatch) -> None:
    flock_ops: list[int] = []
    real_flock = fcntl.flock

    def spy_flock(fd: int, op: int) -> None:
        flock_ops.append(op)
        real_flock(fd, op)

    monkeypatch.setattr(memory_mod.fcntl, "flock", spy_flock)

    key = load_or_create_memory_key(tmp_path / "memory.key")
    mem_path = tmp_path / "locked.mem.enc"
    lock_path = tmp_path / "locked.mem.enc.lock"

    store = EncryptedMemoryStore(mem_path, key)
    try:
        # Async save runs off-thread and acquires LOCK_EX + LOCK_UN
        store.remember(channel_id="ch-1", user_id="alice", content="async persisted", persist=False)
        assert store.is_dirty is True
        assert not mem_path.exists()

        await store.save_async()
        assert store.is_dirty is False
        assert mem_path.exists()
        assert lock_path.exists()
        assert fcntl.LOCK_EX in flock_ops
        assert fcntl.LOCK_UN in flock_ops

        # Synchronous flush() persists dirty state
        store.remember(channel_id="ch-1", user_id="alice", content="flushed note", persist=False)
        assert store.is_dirty is True
        store.flush()
        assert store.is_dirty is False

        # Re-open acquires LOCK_SH + LOCK_UN
        flock_ops.clear()
        reopened = EncryptedMemoryStore(mem_path, key)
        try:
            assert fcntl.LOCK_SH in flock_ops
            assert fcntl.LOCK_UN in flock_ops
            assert len(reopened.recall("flushed note", channel_id="ch-1")) == 1
        finally:
            reopened.close()

        # Debounce coalesces rapid writes into a single save_async call
        save_calls = 0
        real_save_async = store.save_async

        async def counting_save_async():
            nonlocal save_calls
            save_calls += 1
            await real_save_async()

        monkeypatch.setattr(store, "save_async", counting_save_async)
        dummy_client = MagicMock()
        runner = CompanionRunner(
            dummy_client,
            store,
            memory_save_debounce_seconds=0.05,
        )
        for i in range(5):
            store.remember(
                channel_id="ch-1", user_id="alice", content=f"burst_item_{i}", persist=False
            )
            runner._schedule_memory_save()
        await asyncio.sleep(0.15)
        assert save_calls == 1
        assert store.is_dirty is False
    finally:
        store.close()
