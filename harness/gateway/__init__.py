"""Model gateway: every request goes through it. Auth, rate limits, team budgets, cache, input guardrails."""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from harness.gateway.guardrails import check_input


class GatewayError(Exception):
    """Request refused at the gateway. Carries the HTTP status to return."""

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status, self.reason = status, reason


@dataclass
class Caller:
    """Who is calling. Resolved from the API key, never from anything in the request body."""
    user: str
    tenant: str
    team: str
    scopes: list[str]
    accounts: list[str]


class RateLimiter:
    """Token bucket per caller. Use Redis or your API gateway in production."""

    def __init__(self, per_minute: int) -> None:
        self.cap, self.buckets = per_minute, {}

    def allow(self, key: str) -> bool:
        now = time.time()
        tokens, last = self.buckets.get(key, (self.cap, now))
        tokens = min(self.cap, tokens + (now - last) * self.cap / 60)
        if tokens < 1:
            self.buckets[key] = (tokens, now)
            return False
        self.buckets[key] = (tokens - 1, now)
        return True


class Gateway:
    """The front door. Nothing reaches the harness or a model without passing here."""

    def __init__(self, settings, obs) -> None:
        self.s, self.obs = settings, obs
        g = settings.policy["gateway"]
        self.max_chars, self.cache_ttl = g["max_input_chars"], g["cache_ttl_seconds"]
        self.limiter = RateLimiter(g["rate_limit_per_minute"])
        self.cache: dict[str, tuple[float, dict]] = {}

    def authenticate(self, api_key: str | None) -> Caller:
        name = self.s.api_keys.get(api_key or "")
        if not name:
            raise GatewayError(401, "invalid or missing API key")
        u = self.s.users[name]
        return Caller(name, u["tenant"], u["team"], list(u["scopes"]), list(u["accounts"]))

    def admit(self, caller: Caller, text: str) -> str:
        """Rate limit, team budget, input guardrails. Returns the cleaned request text."""
        if not self.limiter.allow(caller.user):
            raise GatewayError(429, "rate limit exceeded")
        budget = self.s.team_budgets.get(caller.team, 0)
        if self.obs.team_spend_today(caller.team) >= budget:
            raise GatewayError(402, f"team '{caller.team}' is over its daily AI budget")
        g = check_input(text, self.max_chars)
        if not g.allowed:
            self.obs.audit("gateway_block", user=caller.user, reasons=g.reasons)
            raise GatewayError(400, "; ".join(g.reasons))
        return g.text

    # Cache only read-only answers, per user, so nobody sees an answer built from someone else's access.
    def _key(self, caller: Caller, text: str) -> str:
        return hashlib.sha256(f"{caller.tenant}|{caller.user}|{text.strip().lower()}".encode()).hexdigest()

    def cached(self, caller: Caller, text: str) -> dict | None:
        hit = self.cache.get(self._key(caller, text))
        return hit[1] if hit and time.time() - hit[0] < self.cache_ttl else None

    def store(self, caller: Caller, text: str, result: dict) -> None:
        if result.get("status") == "completed" and not result.get("wrote"):
            self.cache[self._key(caller, text)] = (time.time(), result)
