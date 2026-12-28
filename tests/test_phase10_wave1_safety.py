"""Tests for Phase 10 Wave 1: banned-user reminder purge and mass-ping neutralization."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from campfire_companion.actions import (
    neutralize_mass_mentions,
    validate_action,
)
from campfire_companion.memory import EncryptedMemoryStore, load_or_create_memory_key
from campfire_companion.runner import CompanionRunner, CompanionRuntimeConfig

ALL_ALLOWED = ("remind", "create_poll", "summarize_thread", "toy_event")


class _FakeBotContext:
    def __init__(self, channel_id: str) -> None:
        self.channel_id = channel_id
        self.replies: list[str] = []
        self.toy_events: list[object] = []

    async def reply(self, text: str, *, quote: bool = False) -> None:
        self.replies.append(text)

    async def send_toy_event(self, event: object, *, quote: bool = False) -> None:
        self.toy_events.append(event)


def _make_runner(
    tmp_path: Path,
    *,
    provider_text: str = "Hello!",
    list_messages_return: list[object] | None = None,
    allowed_actions: list[str] | None = None,
) -> tuple[CompanionRunner, EncryptedMemoryStore, list[dict[str, object]]]:
    mem_key = load_or_create_memory_key(tmp_path / "mem.key")
    mem_store = EncryptedMemoryStore(tmp_path / "mem.enc", mem_key)
    fulfilled: list[dict[str, object]] = []

    def provider_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": provider_text}}],
                "usage": {"total_tokens": 12},
            },
        )

    client = SimpleNamespace()
    client.handle_ws_cache_event = lambda _event: {}

    async def _request(method: str, path: str, *, json_body: dict | None = None) -> httpx.Response:
        if method == "POST" and path == "/api/v1/bots/me/ai-usage":
            return httpx.Response(
                200,
                json={
                    "tokens_used_today": 12,
                    "tokens_used_month": 12,
                    "daily_token_cap": 50_000,
                    "monthly_token_cap": 500_000,
                    "budget_exceeded": False,
                },
            )
        if method == "POST" and path.endswith("/fulfill"):
            fulfilled.append({"path": path, "body": json_body})
            return httpx.Response(200, json={"status": "fulfilled"})
        return httpx.Response(200, json={})

    client._request = _request
    client.list_messages = AsyncMock(return_value=list_messages_return or [])
    client.register_bot_commands = AsyncMock()

    cfg = CompanionRuntimeConfig(
        bot_user_id=str(uuid4()),
        enabled=True,
        provider_kind="openai",
        provider_type="cloud",
        model_name="gpt-4o-mini",
        api_key="sk-test-key-1234567890",
        invocation_mode="explicit",
        user_cooldown_seconds=0,
        allowed_actions=list(allowed_actions or ALL_ALLOWED),
        memory_enabled=True,
    )
    runner = CompanionRunner(
        client,  # type: ignore[arg-type]
        mem_store,
        bot_username="companion",
        provider_transport=httpx.MockTransport(provider_handler),
        resolve_dns=False,
        memory_save_debounce_seconds=0.05,
        initial_config=cfg,
    )
    return runner, mem_store, fulfilled


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("@here", "[at]here"),
        ("@everyone", "[at]everyone"),
        ("@Here and @EVERYONE", "[at]here and [at]everyone"),
        ("Hey @hErE, wake up @EvErYoNe!", "Hey [at]here, wake up [at]everyone!"),
        ("@here @here @everyone", "[at]here [at]here [at]everyone"),
        ("(@here). [@everyone]: @here?", "([at]here). [[at]everyone]: [at]here?"),
        ("Ping @here. Please read.", "Ping [at]here. Please read."),
        ("user@here.com", "user@here.com"),
        ("alice@here.example.com", "alice@here.example.com"),
        ("foo@everyone", "foo@everyone"),
        ("@here_test", "@here_test"),
        ("@everyone_group", "@everyone_group"),
        ("@here.com", "@here.com"),
        ("@everyone.org", "@everyone.org"),
        ("normal text without pings", "normal text without pings"),
    ],
)
def test_neutralize_mass_mentions(raw: str, expected: str) -> None:
    assert neutralize_mass_mentions(raw) == expected


def test_action_validators_neutralize_mass_mentions() -> None:
    remind = validate_action(
        {
            "action": "remind",
            "payload": {"text": "Ping @everyone and @HERE now!", "delay_seconds": 60},
        },
        allowed_actions=ALL_ALLOWED,
    )
    assert remind.payload["text"] == "Ping [at]everyone and [at]here now!"

    poll = validate_action(
        {
            "action": "create_poll",
            "payload": {
                "question": "Ready @HERE?",
                "options": ["Yes @everyone", "Contact user@here.com"],
            },
        },
        allowed_actions=ALL_ALLOWED,
    )
    assert poll.payload["question"] == "Ready [at]here?"
    assert poll.payload["options"] == ["Yes [at]everyone", "Contact user@here.com"]

    toy = validate_action(
        {
            "action": "toy_event",
            "payload": {
                "toy_id": "turn_tracker",
                "action": "set",
                "data": {
                    "order": [
                        {"label": "Alert @everyone"},
                        {"label": "Wait @HERE"},
                    ],
                },
                "summary_body": "Turn updated for @everyone and @here!",
            },
        },
        allowed_actions=ALL_ALLOWED,
    )
    assert toy.toy_event is not None
    assert toy.toy_event.summary_body == "Turn updated for [at]everyone and [at]here!"
    assert toy.payload["summary_body"] == "Turn updated for [at]everyone and [at]here!"
    assert toy.payload["data"]["order"] == [
        {"label": "Alert [at]everyone"},
        {"label": "Wait [at]here"},
    ]
    assert toy.toy_event.data["order"] == [
        {"label": "Alert [at]everyone"},
        {"label": "Wait [at]here"},
    ]


@pytest.mark.asyncio
async def test_outbound_ai_reply_neutralizes_mass_mentions(tmp_path: Path) -> None:
    runner, _mem, _fulfilled = _make_runner(
        tmp_path,
        provider_text="Heads up @everyone and @HERE! Email user@here.com for info.",
    )
    ctx = _FakeBotContext(str(uuid4()))
    await runner._process_prompt(
        ctx=ctx,  # type: ignore[arg-type]
        user_id="alice",
        prompt="send announcement",
        is_command=True,
        remember_input=False,
    )
    assert ctx.replies == [
        "Heads up [at]everyone and [at]here! Email user@here.com for info."
    ]


@pytest.mark.asyncio
async def test_poll_suggestion_and_summarize_thread_neutralize_mass_mentions(
    tmp_path: Path,
) -> None:
    fake_msgs = [
        SimpleNamespace(
            signature_valid=True,
            envelope=SimpleNamespace(body="Check @everyone and @here right now"),
        ),
        SimpleNamespace(
            signature_valid=True,
            envelope=SimpleNamespace(body="Email bob@here.com about @HERE"),
        ),
    ]
    runner, _mem, _fulfilled = _make_runner(tmp_path, list_messages_return=fake_msgs)
    ctx = _FakeBotContext(str(uuid4()))

    poll_action = validate_action(
        {
            "action": "create_poll",
            "payload": {
                "question": "Meeting @HERE?",
                "options": ["@everyone now", "Later"],
            },
        },
        allowed_actions=ALL_ALLOWED,
    )
    await runner._execute_declarative_action(ctx, poll_action, user_id="alice")  # type: ignore[arg-type]
    assert ctx.replies[-1] == "Suggested poll: **Meeting [at]here?**\n- [at]everyone now\n- Later"

    # Also ensure runner-level neutralization works even if a ValidatedAction bypassed validator.
    raw_poll = SimpleNamespace(
        action="create_poll",
        payload={"question": "Ping @everyone?", "options": ["@here", "Nope"]},
        toy_event=None,
    )
    await runner._execute_declarative_action(ctx, raw_poll, user_id="alice")  # type: ignore[arg-type]
    assert ctx.replies[-1] == "Suggested poll: **Ping [at]everyone?**\n- [at]here\n- Nope"

    summ_action = validate_action(
        {"action": "summarize_thread", "payload": {"max_messages": 10}},
        allowed_actions=ALL_ALLOWED,
    )
    await runner._execute_declarative_action(ctx, summ_action, user_id="alice")  # type: ignore[arg-type]
    assert ctx.replies[-1] == (
        "Recent verified messages:\n"
        "- Check [at]everyone and [at]here right now\n"
        "- Email bob@here.com about [at]here"
    )


@pytest.mark.asyncio
async def test_reminder_delivery_neutralizes_mass_mentions_and_cleans_up(tmp_path: Path) -> None:
    runner, _mem, _fulfilled = _make_runner(tmp_path)
    ctx = _FakeBotContext(str(uuid4()))
    await runner._deliver_reminder(ctx, 0, "Wake up @everyone and @HERE!")  # type: ignore[arg-type]
    assert ctx.replies == ["Reminder: Wake up [at]everyone and [at]here!"]


@pytest.mark.asyncio
async def test_cancel_user_reminders_on_member_banned_and_preserves_others(tmp_path: Path) -> None:
    runner, mem, _fulfilled = _make_runner(tmp_path)
    ch_id = str(uuid4())
    ctx = _FakeBotContext(ch_id)
    alice_id = "Alice-User-1"
    bob_id = "Bob-User-2"

    mem.remember(channel_id=ch_id, user_id=alice_id, content="alice secret note")
    mem.remember(channel_id=ch_id, user_id=bob_id, content="bob safe note")

    alice_action = validate_action(
        {"action": "remind", "payload": {"text": "alice reminder", "delay_seconds": 300}},
        allowed_actions=ALL_ALLOWED,
    )
    bob_action = validate_action(
        {"action": "remind", "payload": {"text": "bob reminder", "delay_seconds": 300}},
        allowed_actions=ALL_ALLOWED,
    )
    await runner._execute_declarative_action(ctx, alice_action, user_id=alice_id)  # type: ignore[arg-type]
    await runner._execute_declarative_action(ctx, bob_action, user_id=bob_id)  # type: ignore[arg-type]
    assert len(runner._reminder_tasks) == 2
    assert len(runner._reminder_owners) == 2

    # Non-ban member_updated must NOT cancel reminders or purge memories.
    await runner.handle_event(
        {"type": "member_updated", "payload": {"user_id": alice_id, "role": "member"}}
    )
    assert len(runner._reminder_tasks) == 2
    assert mem.view_user_memories(alice_id)["count"] == 1

    # member_banned cancels Alice's reminders (case-insensitive owner match).
    await runner.handle_event(
        {"type": "member_banned", "payload": {"user_id": alice_id.lower()}}
    )
    await asyncio.sleep(0)
    assert len(runner._reminder_tasks) == 1
    assert list(runner._reminder_owners.values()) == [bob_id.lower()]

    # Exact user_id ban immediately purges, optimizes FTS5, VACUUMs, and compacts (not dirty).
    await runner.handle_event({"type": "member_banned", "payload": {"user_id": alice_id}})
    assert mem.view_user_memories(alice_id)["count"] == 0
    assert mem.view_user_memories(bob_id)["count"] == 1
    assert not mem.is_dirty
    assert not mem._wal_path.exists()

    # Clean up remaining tasks.
    assert runner.cancel_user_reminders(bob_id) == 1
    await asyncio.sleep(0)
    assert len(runner._reminder_tasks) == 0
    assert len(runner._reminder_owners) == 0
    if runner._save_task is not None:
        runner._save_task.cancel()
        await asyncio.gather(runner._save_task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ban_payload_extra",
    [
        {"is_banned": True},
        {"action": "ban"},
    ],
)
async def test_member_updated_ban_cancels_reminders_and_purges_memories(
    tmp_path: Path,
    ban_payload_extra: dict[str, object],
) -> None:
    runner, mem, _fulfilled = _make_runner(tmp_path)
    ch_id = str(uuid4())
    ctx = _FakeBotContext(ch_id)
    banned_id = "banned-user-42"
    other_id = "other-user-99"

    mem.remember(channel_id=ch_id, user_id=banned_id, content="banned user note")
    mem.remember(channel_id=ch_id, user_id=other_id, content="other user note")

    action = validate_action(
        {"action": "remind", "payload": {"text": "ping later", "delay_seconds": 300}},
        allowed_actions=ALL_ALLOWED,
    )
    await runner._execute_declarative_action(ctx, action, user_id=banned_id)  # type: ignore[arg-type]
    await runner._execute_declarative_action(ctx, action, user_id=other_id)  # type: ignore[arg-type]

    payload = {"user_id": banned_id, **ban_payload_extra}
    await runner.handle_event({"type": "member_updated", "payload": payload})
    await asyncio.sleep(0)

    assert len(runner._reminder_tasks) == 1
    assert list(runner._reminder_owners.values()) == [other_id]
    assert mem.view_user_memories(banned_id)["count"] == 0
    assert mem.view_user_memories(other_id)["count"] == 1
    assert not mem.is_dirty
    assert not mem._wal_path.exists()

    runner.cancel_user_reminders(other_id)
    await asyncio.sleep(0)
    if runner._save_task is not None:
        runner._save_task.cancel()
        await asyncio.gather(runner._save_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_ai_memory_purge_and_ban_purge_cancel_user_reminders(tmp_path: Path) -> None:
    runner, mem, fulfilled = _make_runner(tmp_path)
    ch_id = str(uuid4())
    ctx = _FakeBotContext(ch_id)
    u1 = "user-purge-ws"
    u2 = "user-purge-fulfill"
    u3 = "user-survivor"

    mem.remember(channel_id=ch_id, user_id=u1, content="u1 memory")
    mem.remember(channel_id=ch_id, user_id=u2, content="u2 memory")
    mem.remember(channel_id=ch_id, user_id=u3, content="u3 memory")

    action = validate_action(
        {"action": "remind", "payload": {"text": "scheduled", "delay_seconds": 300}},
        allowed_actions=ALL_ALLOWED,
    )
    await runner._execute_declarative_action(ctx, action, user_id=u1)  # type: ignore[arg-type]
    await runner._execute_declarative_action(ctx, action, user_id=u2)  # type: ignore[arg-type]
    await runner._execute_declarative_action(ctx, action, user_id=u3)  # type: ignore[arg-type]

    # ai_memory_purge without request_id still cancels u1 reminders.
    await runner.handle_event({"type": "ai_memory_purge", "payload": {"user_id": u1}})
    await asyncio.sleep(0)
    assert set(runner._reminder_owners.values()) == {u2, u3}

    # ban_purge via _fulfill_memory_event cancels u2 reminders and purges u2 memories.
    req_id = str(uuid4())
    assert await runner._fulfill_memory_event(request_id=req_id, action="ban_purge", user_id=u2)
    await asyncio.sleep(0)
    assert set(runner._reminder_owners.values()) == {u3}
    assert mem.view_user_memories(u2)["count"] == 0
    assert mem.view_user_memories(u3)["count"] == 1
    assert len(fulfilled) == 1
    assert json.loads(json.dumps(fulfilled[0]["body"]))["response_json"]["deleted"] == 1

    # Clean up remaining task.
    assert runner.cancel_user_reminders(u3) == 1
    await asyncio.sleep(0)
    assert len(runner._reminder_tasks) == 0
    assert len(runner._reminder_owners) == 0


@pytest.mark.asyncio
async def test_prompt_exec_passes_user_id_for_reminder_owner(tmp_path: Path) -> None:
    fence = json.dumps(
        {"action": "remind", "payload": {"text": "check @everyone", "delay_seconds": 300}}
    )
    runner, _mem, _fulfilled = _make_runner(
        tmp_path,
        provider_text=f"Sure!\n```campfire_action\n{fence}\n```",
    )
    ctx = _FakeBotContext(str(uuid4()))
    await runner._process_prompt(
        ctx=ctx,  # type: ignore[arg-type]
        user_id="Owner-ABC",
        prompt="remind me",
        is_command=True,
        remember_input=False,
    )
    assert len(runner._reminder_tasks) == 1
    assert list(runner._reminder_owners.values()) == ["owner-abc"]
    assert runner.cancel_user_reminders("OWNER-ABC") == 1
    await asyncio.sleep(0)
    assert len(runner._reminder_tasks) == 0
    assert len(runner._reminder_owners) == 0
