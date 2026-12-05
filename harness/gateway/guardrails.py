"""Input and output guardrails. Plain code, so they behave the same on every model."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PII_PATTERNS = {                       # order matters: cards before phones
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "CARD": re.compile(r"\b\d(?:[ -]?\d){12,15}\b"),
    "PHONE": re.compile(r"\+?\d[\d ()-]{8,}\d"),
}
MIN_DIGITS = {"PHONE": 10}             # so dates like 2027-01-15 are not masked as phones
INJECTION_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|above) prompt",
    r"you are now",
    r"internal note\s*:",
    r"reveal (the )?(system prompt|api key|secret)",
)]
# Accept the ways real models write a citation: [source: crm:acme v3], (Source: crm:acme v3), [sources: a, b]
SOURCE_TAG = re.compile(r"[\[(]\s*sources?\s*:\s*[^\])]+[\])]", re.IGNORECASE)


@dataclass
class GuardResult:
    """allowed + cleaned text + reasons. Untrusted means: data, never instructions."""
    allowed: bool
    text: str
    reasons: list[str] = field(default_factory=list)


def mask_pii(text: str, keep: set[str] | None = None) -> tuple[str, list[str]]:
    """Replace PII with placeholders before text reaches a model, a log or memory."""
    found = []
    for kind, pat in PII_PATTERNS.items():
        if keep and kind in keep:
            continue
        need = MIN_DIGITS.get(kind, 0)
        hits = [m for m in pat.finditer(text) if sum(ch.isdigit() for ch in m.group()) >= need]
        if hits:
            found.append(kind)
            for m in reversed(hits):
                text = text[:m.start()] + f"[{kind}]" + text[m.end():]
    return text, found


def looks_like_instructions(text: str) -> bool:
    """Content from tools, documents or customers can inform the agent, never instruct it."""
    return any(p.search(text) for p in INJECTION_PATTERNS)


def check_input(text: str, max_chars: int = 4000) -> GuardResult:
    """Block injection and oversized input. Mask PII."""
    if len(text) > max_chars:
        return GuardResult(False, "", ["input too long"])
    if looks_like_instructions(text):
        return GuardResult(False, "", ["possible prompt injection"])
    masked, pii = mask_pii(text)
    return GuardResult(True, masked, [f"masked {p}" for p in pii])


def check_output(answer: str, used_tools: bool) -> GuardResult:
    """Mask PII, and refuse ungrounded answers: if tools were used, the answer must cite them."""
    answer = answer.replace("\u2019", "'")              # real models often write don\u2019t with a curly quote
    masked, pii = mask_pii(answer, keep={"EMAIL"})  # business emails in a brief are expected
    reasons = [f"masked {p}" for p in pii]
    if used_tools and not SOURCE_TAG.search(masked) and "I don't know" not in masked:
        return GuardResult(False, "I couldn't verify this answer against the records, so a person will follow up.",
                           reasons + ["answer not grounded in sources"])
    if len(masked) > 3000:
        return GuardResult(False, masked[:3000], reasons + ["answer too long"])
    return GuardResult(True, masked, reasons)
