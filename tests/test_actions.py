"""Tests for declarative schema-validated actions ONLY."""

from __future__ import annotations

import json

import pytest

from campfire_companion.actions import (
    ActionValidationError,
    extract_fenced_action,
    validate_action,
)

ALL_ALLOWED = ("remind", "create_poll", "summarize_thread", "toy_event")


def test_valid_actions_pass() -> None:
    remind = validate_action(
        {"action": "remind", "payload": {"text": "Check the oven", "delay_seconds": 60}},
        allowed_actions=ALL_ALLOWED,
    )
    assert remind.action == "remind"
    assert remind.payload["delay_seconds"] == 60

    poll = validate_action(
        {
            "action": "create_poll",
            "payload": {
                "question": "Friday game night?",
                "options": ["Yes", "No"],
                "allows_multi_select": False,
            },
        },
        allowed_actions=ALL_ALLOWED,
    )
    assert poll.action == "create_poll"
    assert len(poll.payload["options"]) == 2

    summ = validate_action(
        {"action": "summarize_thread", "payload": {"max_messages": 15, "focus": "decisions"}},
        allowed_actions=ALL_ALLOWED,
    )
    assert summ.action == "summarize_thread"
    assert summ.payload["max_messages"] == 15

    toy = validate_action(
        {
            "action": "toy_event",
            "payload": {
                "toy_id": "dice_tray",
                "action": "roll",
                "data": {
                    "roll_id": "00000000-0000-4000-8000-000000000001",
                    "count": 2,
                    "sides": 6,
                    "modifier": 3,
                    "results": [4, 6],
                    "total": 13,
                },
                "summary_body": "Rolled 2d6+3 = 13",
            },
        },
        allowed_actions=ALL_ALLOWED,
    )
    assert toy.action == "toy_event"
    assert toy.toy_event is not None
    assert toy.toy_event.toy_id == "dice_tray"


@pytest.mark.parametrize(
    "bad_action",
    [
        {"action": "shell", "payload": {"cmd": "rm -rf /"}},
        {"action": "eval", "payload": {"code": "1+1"}},
        {"action": "exec", "payload": {"code": "import os"}},
        {"action": "http_request", "payload": {"url": "http://169.254.169.254"}},
        {"action": "unknown_action", "payload": {}},
        {"action": "remind", "payload": {"text": "too soon", "delay_seconds": 1}},
        {"action": "remind", "payload": {"text": "extra", "delay_seconds": 30, "cmd": "ls"}},
        {"action": "remind", "payload": {"text": "bool delay", "delay_seconds": True}},
        {"action": "create_poll", "payload": {"question": "only one", "options": ["A"]}},
        {"action": "summarize_thread", "payload": {"max_messages": 500}},
        {
            "action": "toy_event",
            "payload": {
                "toy_id": "dice_tray",
                "action": "roll",
                "data": {"results": [1, 2], "total": 999},  # mismatched total
            },
        },
        {
            "action": "toy_event",
            "payload": {
                "toy_id": "timer",
                "action": "start",
                "data": {"duration_ms": 100},  # below 10s minimum
            },
        },
        {"action": "remind", "payload": {"text": "A" * 20_000, "delay_seconds": 60}},
    ],
)
def test_rejects_unsafe_unknown_or_malformed_actions(bad_action: dict) -> None:
    with pytest.raises(ActionValidationError):
        validate_action(bad_action, allowed_actions=ALL_ALLOWED)


def test_rejects_action_not_in_agent_allowlist() -> None:
    with pytest.raises(ActionValidationError, match="not enabled"):
        validate_action(
            {"action": "create_poll", "payload": {"question": "Hi?", "options": ["Yes", "No"]}},
            allowed_actions=("remind",),
        )


def test_extract_fenced_action_strips_block() -> None:
    block = json.dumps({"action": "remind", "payload": {"text": "Stand up", "delay_seconds": 60}})
    reply = f"Got it, I'll remind you!\n```campfire_action\n{block}\n```"
    cleaned, action = extract_fenced_action(reply, allowed_actions=ALL_ALLOWED)
    assert cleaned == "Got it, I'll remind you!"
    assert action is not None
    assert action.action == "remind"
