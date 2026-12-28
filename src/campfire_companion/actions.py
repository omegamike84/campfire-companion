"""Declarative, schema-validated actions ONLY.

Strictly ZERO eval/exec/shell/filesystem/arbitrary HTTP execution.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from campfire_sdk.models import ToyEvent

AllowedActionName = Literal["remind", "create_poll", "summarize_thread", "toy_event"]

ALLOWED_ACTIONS: frozenset[str] = frozenset(
    {"remind", "create_poll", "summarize_thread", "toy_event"}
)

MAX_ACTION_PAYLOAD_BYTES = 12_288
MAX_REMIND_TEXT_CHARS = 500
MIN_REMIND_DELAY_SECONDS = 10
MAX_REMIND_DELAY_SECONDS = 604_800  # 7 days
MAX_POLL_QUESTION_CHARS = 300
MAX_POLL_OPTION_CHARS = 100
MIN_POLL_OPTIONS = 2
MAX_POLL_OPTIONS = 10
MIN_SUMMARIZE_MESSAGES = 1
MAX_SUMMARIZE_MESSAGES = 50
MAX_SUMMARIZE_FOCUS_CHARS = 200

_ACTION_FENCE_RE = re.compile(
    r"```campfire_action\s*\n(.*?)\n```",
    re.DOTALL | re.IGNORECASE,
)

# Neutralize @everyone / @here mass pings while preserving emails (e.g. alice@here.com),
# identifiers (e.g. @here_test), and domain-like tokens (e.g. @here.com).
_MASS_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9_])@(everyone|here)(?![A-Za-z0-9_]|\.[A-Za-z0-9_])",
    re.IGNORECASE,
)


def neutralize_mass_mentions(text: str) -> str:
    """Replace literal ``@everyone`` / ``@here`` pings with ``[at]everyone`` / ``[at]here``."""
    return _MASS_MENTION_RE.sub(lambda m: f"[at]{m.group(1).lower()}", text)


def _neutralize_recursive(value: Any) -> Any:
    if isinstance(value, str):
        return neutralize_mass_mentions(value)
    if isinstance(value, dict):
        return {k: _neutralize_recursive(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_neutralize_recursive(item) for item in value]
    return value


class ActionValidationError(ValueError):
    """Raised when an action payload is disallowed, unknown, malformed, or oversized."""


@dataclass(frozen=True, slots=True)
class ValidatedAction:
    action: AllowedActionName
    payload: dict[str, Any]
    toy_event: ToyEvent | None = None


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_no_extra_keys(obj: dict[str, Any], allowed: frozenset[str], label: str) -> None:
    extra = set(obj.keys()) - allowed
    if extra:
        raise ActionValidationError(f"Unexpected field(s) in {label} action: {sorted(extra)}")


def _check_serialized_size(obj: Any) -> None:
    try:
        encoded = json.dumps(
            obj,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ActionValidationError(f"Action payload must be valid finite JSON: {exc}") from exc
    if len(encoded) > MAX_ACTION_PAYLOAD_BYTES:
        raise ActionValidationError(f"Action payload exceeds {MAX_ACTION_PAYLOAD_BYTES} bytes")


def validate_action(
    raw: dict[str, Any] | str,
    *,
    allowed_actions: Iterable[str],
) -> ValidatedAction:
    """Validate a single declarative action against strict schemas and the active allowlist."""
    if isinstance(raw, str):
        if len(raw.encode("utf-8")) > MAX_ACTION_PAYLOAD_BYTES:
            raise ActionValidationError(f"Action payload exceeds {MAX_ACTION_PAYLOAD_BYTES} bytes")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ActionValidationError(f"Action JSON is invalid: {exc}") from exc
    elif isinstance(raw, dict):
        parsed = raw
    else:
        raise ActionValidationError("Action must be a JSON object or JSON string")

    if not isinstance(parsed, dict):
        raise ActionValidationError("Action must decode to a JSON object")

    _check_serialized_size(parsed)
    _check_no_extra_keys(parsed, frozenset({"action", "payload"}), "envelope")

    action_name = parsed.get("action")
    if not isinstance(action_name, str) or not action_name.strip():
        raise ActionValidationError("Action requires a non-empty string 'action' field")
    action_name = action_name.strip()

    if action_name not in ALLOWED_ACTIONS:
        raise ActionValidationError(
            f"Rejected unknown or unsafe action {action_name!r}; "
            f"only {sorted(ALLOWED_ACTIONS)} are permitted"
        )

    active_allowlist = {str(a).strip() for a in allowed_actions}
    if action_name not in active_allowlist:
        raise ActionValidationError(f"Action {action_name!r} is not enabled for this agent")

    payload = parsed.get("payload")
    if not isinstance(payload, dict):
        raise ActionValidationError(f"Action {action_name!r} requires an object 'payload'")

    if action_name == "remind":
        return _validate_remind(payload)
    if action_name == "create_poll":
        return _validate_create_poll(payload)
    if action_name == "summarize_thread":
        return _validate_summarize_thread(payload)
    return _validate_toy_event(payload)


def _validate_remind(payload: dict[str, Any]) -> ValidatedAction:
    _check_no_extra_keys(payload, frozenset({"text", "delay_seconds"}), "remind")
    text = payload.get("text")
    delay = payload.get("delay_seconds")
    if not isinstance(text, str) or not text.strip():
        raise ActionValidationError("remind.text must be a non-empty string")
    text_clean = neutralize_mass_mentions(text.strip())
    if len(text_clean) > MAX_REMIND_TEXT_CHARS:
        raise ActionValidationError(f"remind.text exceeds {MAX_REMIND_TEXT_CHARS} chars")
    if not _is_strict_int(delay) or not (
        MIN_REMIND_DELAY_SECONDS <= delay <= MAX_REMIND_DELAY_SECONDS
    ):
        raise ActionValidationError(
            f"remind.delay_seconds must be an int in "
            f"{MIN_REMIND_DELAY_SECONDS}..{MAX_REMIND_DELAY_SECONDS}"
        )
    return ValidatedAction(
        action="remind",
        payload={"text": text_clean, "delay_seconds": delay},
    )


def _validate_create_poll(payload: dict[str, Any]) -> ValidatedAction:
    _check_no_extra_keys(
        payload,
        frozenset({"question", "options", "allows_multi_select"}),
        "create_poll",
    )
    question = payload.get("question")
    options = payload.get("options")
    multi = payload.get("allows_multi_select", False)

    if not isinstance(question, str) or not question.strip():
        raise ActionValidationError("create_poll.question must be a non-empty string")
    q_clean = neutralize_mass_mentions(question.strip())
    if len(q_clean) > MAX_POLL_QUESTION_CHARS:
        raise ActionValidationError(f"create_poll.question exceeds {MAX_POLL_QUESTION_CHARS} chars")
    if not isinstance(options, list) or not (MIN_POLL_OPTIONS <= len(options) <= MAX_POLL_OPTIONS):
        raise ActionValidationError(
            f"create_poll.options must contain {MIN_POLL_OPTIONS}..{MAX_POLL_OPTIONS} strings"
        )
    cleaned_options: list[str] = []
    for opt in options:
        if not isinstance(opt, str) or not opt.strip():
            raise ActionValidationError("create_poll.options entries must be non-empty strings")
        opt_clean = neutralize_mass_mentions(opt.strip())
        if len(opt_clean) > MAX_POLL_OPTION_CHARS:
            raise ActionValidationError(f"create_poll option exceeds {MAX_POLL_OPTION_CHARS} chars")
        cleaned_options.append(opt_clean)
    if not isinstance(multi, bool):
        raise ActionValidationError("create_poll.allows_multi_select must be a boolean")

    return ValidatedAction(
        action="create_poll",
        payload={
            "question": q_clean,
            "options": cleaned_options,
            "allows_multi_select": multi,
        },
    )


def _validate_summarize_thread(payload: dict[str, Any]) -> ValidatedAction:
    _check_no_extra_keys(payload, frozenset({"max_messages", "focus"}), "summarize_thread")
    max_messages = payload.get("max_messages", 20)
    focus = payload.get("focus")
    if not _is_strict_int(max_messages) or not (
        MIN_SUMMARIZE_MESSAGES <= max_messages <= MAX_SUMMARIZE_MESSAGES
    ):
        raise ActionValidationError(
            f"summarize_thread.max_messages must be an int in "
            f"{MIN_SUMMARIZE_MESSAGES}..{MAX_SUMMARIZE_MESSAGES}"
        )
    clean_focus: str | None = None
    if focus is not None:
        if not isinstance(focus, str):
            raise ActionValidationError("summarize_thread.focus must be a string or null")
        clean_focus = focus.strip()
        if len(clean_focus) > MAX_SUMMARIZE_FOCUS_CHARS:
            raise ActionValidationError(
                f"summarize_thread.focus exceeds {MAX_SUMMARIZE_FOCUS_CHARS} chars"
            )
    result: dict[str, Any] = {"max_messages": max_messages}
    if clean_focus is not None:
        result["focus"] = clean_focus
    return ValidatedAction(action="summarize_thread", payload=result)


def _validate_toy_event(payload: dict[str, Any]) -> ValidatedAction:
    _check_no_extra_keys(
        payload, frozenset({"toy_id", "action", "data", "summary_body"}), "toy_event"
    )
    summary = payload.get("summary_body", "")
    if not isinstance(summary, str):
        raise ActionValidationError("toy_event.summary_body must be a string")
    clean_summary = neutralize_mass_mentions(summary)
    clean_payload = dict(payload)
    clean_payload["summary_body"] = clean_summary
    if isinstance(payload.get("data"), dict):
        clean_payload["data"] = _neutralize_recursive(payload["data"])
    try:
        toy = ToyEvent.from_dict(clean_payload, summary_body=clean_summary)
    except (TypeError, ValueError) as exc:
        raise ActionValidationError(f"Invalid toy_event payload: {exc}") from exc
    return ValidatedAction(
        action="toy_event",
        payload={
            "toy_id": toy.toy_id,
            "action": toy.action,
            "data": dict(toy.data),
            "summary_body": toy.summary_body,
        },
        toy_event=toy,
    )


def extract_fenced_action(
    text: str,
    *,
    allowed_actions: Iterable[str],
) -> tuple[str, ValidatedAction | None]:
    """Extract and validate an optional `````campfire_action`` JSON block from model output."""
    match = _ACTION_FENCE_RE.search(text)
    if match is None:
        return text, None
    raw_block = match.group(1).strip()
    cleaned_text = (text[: match.start()] + text[match.end() :]).strip()
    action = validate_action(raw_block, allowed_actions=allowed_actions)
    return cleaned_text, action
