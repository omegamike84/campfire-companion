"""Invocation gating, per-user cooldowns, and daily/monthly token budget guardrails."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

InvocationMode = Literal["explicit", "passive"]

BUDGET_REACHED_REPLY = (
    "I've reached my configured token budget for this period. "
    "Please try again later or ask a server admin to adjust the limit."
)


def _utc_day_month(now: datetime | None = None) -> tuple[str, str]:
    ts = (now or datetime.now(UTC)).astimezone(UTC)
    return ts.strftime("%Y-%m-%d"), ts.strftime("%Y-%m")


@dataclass(frozen=True, slots=True)
class GuardrailDecision:
    allowed: bool
    reason: str
    reply_text: str | None = None
    retry_after_seconds: float = 0.0


class Guardrails:
    """Enforces explicit invocation, per-user cooldowns, and daily/monthly token caps."""

    def __init__(
        self,
        *,
        bot_username: str,
        invocation_mode: InvocationMode = "explicit",
        daily_token_cap: int = 50_000,
        monthly_token_cap: int = 1_000_000,
        user_cooldown_seconds: int = 10,
        clock: Callable[[], float] | None = None,
        utc_now: Callable[[], datetime] | None = None,
    ) -> None:
        self.bot_username = bot_username.strip().lower()
        self.invocation_mode: InvocationMode = invocation_mode
        self.daily_token_cap = max(0, int(daily_token_cap))
        self.monthly_token_cap = max(0, int(monthly_token_cap))
        self.user_cooldown_seconds = max(0, int(user_cooldown_seconds))
        self._clock = clock or time.monotonic
        self._utc_now = utc_now or (lambda: datetime.now(UTC))

        day, month = _utc_day_month(self._utc_now())
        self.usage_day = day
        self.usage_month = month
        self.tokens_used_today = 0
        self.tokens_used_month = 0
        self._server_budget_exceeded = False
        self._last_user_invoke: dict[str, float] = {}
        self._mention_re = (
            re.compile(rf"(?:^|\s)@{re.escape(self.bot_username)}\b", re.IGNORECASE)
            if self.bot_username
            else None
        )

    def _rollover_if_needed(self) -> None:
        day, month = _utc_day_month(self._utc_now())
        if day != self.usage_day:
            self.usage_day = day
            self.tokens_used_today = 0
            self._server_budget_exceeded = False
        if month != self.usage_month:
            self.usage_month = month
            self.tokens_used_month = 0
            self._server_budget_exceeded = False

    def sync_from_config(
        self,
        *,
        invocation_mode: InvocationMode | None = None,
        daily_token_cap: int | None = None,
        monthly_token_cap: int | None = None,
        user_cooldown_seconds: int | None = None,
        tokens_used_today: int | None = None,
        tokens_used_month: int | None = None,
        usage_day: str | None = None,
        usage_month: str | None = None,
        budget_exceeded: bool | None = None,
    ) -> None:
        if invocation_mode is not None:
            self.invocation_mode = invocation_mode
        if daily_token_cap is not None:
            self.daily_token_cap = max(0, int(daily_token_cap))
        if monthly_token_cap is not None:
            self.monthly_token_cap = max(0, int(monthly_token_cap))
        if user_cooldown_seconds is not None:
            self.user_cooldown_seconds = max(0, int(user_cooldown_seconds))
        if usage_day is not None:
            self.usage_day = usage_day
        if usage_month is not None:
            self.usage_month = usage_month
        if tokens_used_today is not None:
            self.tokens_used_today = max(0, int(tokens_used_today))
        if tokens_used_month is not None:
            self.tokens_used_month = max(0, int(tokens_used_month))
        if budget_exceeded is not None:
            self._server_budget_exceeded = bool(budget_exceeded)

    def sync_usage_response(self, data: dict[str, object]) -> None:
        """Update local usage state from ``POST /api/v1/bots/me/ai-usage`` response."""
        used_today = data.get("tokens_used_today")
        used_month = data.get("tokens_used_month")
        daily_cap = data.get("daily_token_cap")
        monthly_cap = data.get("monthly_token_cap")
        exceeded = data.get("budget_exceeded")
        if isinstance(used_today, int):
            self.tokens_used_today = used_today
        if isinstance(used_month, int):
            self.tokens_used_month = used_month
        if isinstance(daily_cap, int):
            self.daily_token_cap = daily_cap
        if isinstance(monthly_cap, int):
            self.monthly_token_cap = monthly_cap
        if isinstance(exceeded, bool):
            self._server_budget_exceeded = exceeded

    def is_explicitly_invoked(self, text: str, *, is_command: bool = False) -> bool:
        if is_command:
            return True
        stripped = text.strip()
        if not stripped:
            return False
        if stripped.startswith("/ask") and (len(stripped) == 4 or stripped[4].isspace()):
            return True
        return bool(self._mention_re is not None and self._mention_re.search(stripped))

    def should_respond(
        self,
        *,
        user_id: str,
        text: str,
        is_command: bool = False,
        record_cooldown: bool = True,
    ) -> GuardrailDecision:
        """Evaluate invocation mode, budget limits, and per-user cooldown."""
        if self.invocation_mode == "explicit" and not self.is_explicitly_invoked(
            text, is_command=is_command
        ):
            return GuardrailDecision(allowed=False, reason="not_invoked")

        self._rollover_if_needed()
        if (
            self._server_budget_exceeded
            or self.tokens_used_today >= self.daily_token_cap
            or self.tokens_used_month >= self.monthly_token_cap
        ):
            return GuardrailDecision(
                allowed=False,
                reason="budget_exceeded",
                reply_text=BUDGET_REACHED_REPLY,
            )

        if self.user_cooldown_seconds > 0:
            now = self._clock()
            last = self._last_user_invoke.get(user_id)
            if last is not None:
                elapsed = now - last
                if elapsed < self.user_cooldown_seconds:
                    remaining = round(self.user_cooldown_seconds - elapsed, 2)
                    return GuardrailDecision(
                        allowed=False,
                        reason="cooldown",
                        retry_after_seconds=remaining,
                    )
            if record_cooldown:
                self._last_user_invoke[user_id] = now

        return GuardrailDecision(allowed=True, reason="ok")

    def record_local_usage(self, tokens_delta: int) -> bool:
        """Increment local counters and return whether the budget is now exceeded."""
        self._rollover_if_needed()
        delta = max(0, int(tokens_delta))
        self.tokens_used_today += delta
        self.tokens_used_month += delta
        exceeded = (
            self.tokens_used_today >= self.daily_token_cap
            or self.tokens_used_month >= self.monthly_token_cap
        )
        self._server_budget_exceeded = exceeded
        return exceeded
