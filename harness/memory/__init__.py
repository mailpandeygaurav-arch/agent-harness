"""Agent memory: four stores, one write gate, one read path.

Stores:   working (this task) · episodic (what happened) · semantic (what is true) · procedural (how to)
Write:    no source, no write. Trust comes from the source, capped by the trust of its inputs.
          Agent reasoning and chat text are notes, never facts. Lower trust can't overwrite higher.
Read:     filter by tenant + user first, then rank, then pack into a token budget, with sources.
Forget:   delete by user id in every store.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from harness.gateway.guardrails import mask_pii

TRUST = {"human": 3, "record": 2, "tool": 1, "agent": 0, "user_chat": 0, "web": 0}
TTL_DAYS = {"working": 1, "episodic": 30, "semantic": 180, "procedural": None}
PACK_ORDER = ["procedural", "working", "semantic", "episodic"]   # rules first, old chatter last
DAY = 86400


class MemoryWriteRejected(Exception):
    """A write broke a rule (no source, unknown store, procedural without a passed eval)."""


@dataclass
class MemoryItem:
    """One memory entry. Never edited in place: replaced entries are kept as 'superseded'."""
    tenant: str
    user: str | None            # None = shared across the tenant (e.g. playbooks)
    store: str
    key: str
    value: str
    source_type: str
    source_ref: str
    trust: int
    status: str = "active"      # active | note | pending | superseded
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    created: float = field(default_factory=time.time)
    expires_at: float | None = None
    meta: dict = field(default_factory=dict)   # structured extras, e.g. facts an episode recorded


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class MemoryStore:
    """In-process store persisted to JSON. Swap for Postgres + pgvector, same rules."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.items: list[MemoryItem] = []
        if path and path.exists():
            self.items = [MemoryItem(**d) for d in json.loads(path.read_text(encoding="utf-8"))]

    def _save(self) -> None:
        if self.path:
            self.path.write_text(json.dumps([asdict(i) for i in self.items]), encoding="utf-8")

    # ---- write gate -------------------------------------------------------------------
    def write(self, *, tenant: str, user: str | None, store: str, key: str, value: str,
              source_type: str, source_ref: str, input_trust: int | None = None,
              eval_passed: bool = False, meta: dict | None = None) -> MemoryItem:
        """No source, no write. Returns the stored item (status tells you what happened)."""
        if store not in TTL_DAYS:
            raise MemoryWriteRejected(f"unknown store '{store}'")
        if not source_ref or source_type not in TRUST:
            raise MemoryWriteRejected("no source, no write")
        if store == "procedural" and not eval_passed:
            raise MemoryWriteRejected("playbooks enter memory only after they pass evals")
        trust = TRUST[source_type]
        if input_trust is not None:                 # a tool result is only as trusted as its inputs
            trust = min(trust, input_trust)
        value, _ = mask_pii(value, keep={"EMAIL"})
        ttl = TTL_DAYS[store]
        item = MemoryItem(tenant, user, store, key, value, source_type, source_ref, trust,
                          status="note" if trust == 0 else "active",
                          expires_at=time.time() + ttl * DAY if ttl else None, meta=meta or {})
        if item.status == "active":
            for old in self._live(tenant, user, store, key):
                if old.value == value:              # dedupe: same fact, keep the original
                    return old
                if old.trust > trust:               # lower trust can't overwrite: park it for review
                    item.status = "pending"
                else:
                    old.status = "superseded"       # history kept, never edited
        self.items.append(item)
        self._save()
        return item

    def _live(self, tenant, user, store, key):
        return [i for i in self.items if i.tenant == tenant and i.user == user and i.store == store
                and i.key == key and i.status == "active" and not self._expired(i)]

    @staticmethod
    def _expired(i: MemoryItem, now: float | None = None) -> bool:
        return i.expires_at is not None and (now or time.time()) > i.expires_at

    # ---- read path ----------------------------------------------------------------------
    def read(self, *, tenant: str, user: str, query: str, budget_tokens: int = 400,
             include_notes: bool = False) -> list[MemoryItem]:
        """Filter first (tenant, user, expiry, status), then rank, then pack into the budget."""
        allowed = {"active", "note"} if include_notes else {"active"}
        pool = [i for i in self.items if i.tenant == tenant and i.user in (user, None)
                and i.status in allowed and not self._expired(i)]
        q = _words(query)
        now = time.time()

        def score(i: MemoryItem) -> float:
            overlap = len(q & _words(i.key + " " + i.value))
            recency = 1 / (1 + (now - i.created) / DAY)
            return overlap * (1 + i.trust) + recency

        packed, used = [], 0
        for store in PACK_ORDER:
            for i in sorted((i for i in pool if i.store == store), key=score, reverse=True):
                if store != "procedural" and score(i) < 1:  # irrelevant facts don't earn a seat
                    continue
                cost = max(1, len(i.value) // 4)
                if used + cost > budget_tokens:
                    continue
                packed.append(i)
                used += cost
        return packed

    @staticmethod
    def render(items: list[MemoryItem]) -> str:
        """How memory enters the prompt: every line carries its store, trust and source."""
        return "\n".join(f"[{i.store} trust={i.trust}] {i.value} (source: {i.source_type}:{i.source_ref})"
                         for i in items)

    # ---- lifecycle ----------------------------------------------------------------------
    def consolidate(self, tenant: str, user: str) -> int:
        """Background job: promote facts recorded in episodes into semantic memory, with a link back."""
        n = 0
        for ep in [i for i in self.items if i.tenant == tenant and i.user == user
                   and i.store == "episodic" and i.status == "active"]:
            for fact in ep.meta.get("facts", []):
                item = self.write(tenant=tenant, user=user, store="semantic", key=fact["key"], value=fact["value"],
                                  source_type="record", source_ref=f"{fact['ref']} via episode:{ep.id}",
                                  input_trust=ep.trust)
                n += item.status == "active"
        return n

    def forget(self, tenant: str, user: str) -> int:
        """'Forget me' deletes by user id in every store, not just the vector index."""
        before = len(self.items)
        self.items = [i for i in self.items if not (i.tenant == tenant and i.user == user)]
        self._save()
        return before - len(self.items)

    def purge_expired(self, now: float | None = None) -> int:
        """Delete expired memory. Run on a schedule."""
        before = len(self.items)
        self.items = [i for i in self.items if not self._expired(i, now)]
        self._save()
        return before - len(self.items)

    def clear_working(self, tenant: str, user: str) -> None:
        self.items = [i for i in self.items if not (i.store == "working" and i.tenant == tenant and i.user == user)]
