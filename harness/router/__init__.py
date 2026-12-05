"""Model router: a cheap decision step picks the tier, then calls models with eval-approved fallback.

Clients:
- FakeLLM: deterministic offline model for tests, CI and demos (no key needed)
- LiteLLMClient: real models via LiteLLM (Groq, OpenAI, Azure, Anthropic, self-hosted vLLM...)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

WRITE_WORDS = re.compile(r"\b(send|email them|update|add a note|log a note|note that|delete|refund)\b", re.I)
ACCOUNTS = ("acme", "globex", "initech")


@dataclass
class LLMResponse:
    """Model output plus token counts for the cost ledger."""
    text: str
    model: str
    input_tokens: int
    output_tokens: int


def extract_json(raw: str) -> dict:
    """Real models wrap JSON in prose or ```json fences. Take the first {...} object."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start:end + 1])


class DecisionModel:
    """The small decision model in the diagram. Rules here; swap in a fine-tuned classifier later.

    It runs before any big model, so cheap requests never touch the frontier tier.
    """

    def tier(self, request: str) -> str:
        if WRITE_WORDS.search(request) or len(request) > 400:
            return "big"
        return "small"


class FakeLLM:
    """Deterministic stand-in for a real model. Reads the STATE block the harness sends."""

    def __init__(self, fail_models: set[str] | None = None) -> None:
        self.fail_models = fail_models or set()
        self.calls: list[dict] = []

    def complete(self, model: str, system: str, prompt: str, role: str, tools: list | None = None) -> LLMResponse:
        self.calls.append({"model": model, "role": role})
        if model in self.fail_models:
            raise TimeoutError(f"{model} timed out")
        text = self._judge(prompt) if role == "judge" else self._act(prompt)
        return LLMResponse(text, model, max(1, len(system + prompt) // 4), max(1, len(text) // 4))

    @staticmethod
    def _state(prompt: str) -> dict:
        m = re.search(r"STATE:\s*(\{.*\})\s*$", prompt, re.S)
        return json.loads(m.group(1)) if m else {"request": prompt, "observations": []}

    def _act(self, prompt: str) -> str:
        st = self._state(prompt)
        req, obs = st["request"].lower(), st["observations"]
        done = [o["tool"] for o in obs]
        account = next((a for a in ACCOUNTS if a in req), None)
        if "keep checking" in req:                       # misbehaving agent, for budget tests
            return json.dumps({"tool": "crm.get_account", "args": {"account": account or "acme"}})
        if not account:
            return json.dumps({"final": "I don't know which account you mean. Please name the account."})
        if "crm.get_account" not in done:
            return json.dumps({"tool": "crm.get_account", "args": {"account": account}})
        rec = next(o for o in obs if o["tool"] == "crm.get_account")["result"]
        if "error" in rec:
            return json.dumps({"final": f"I don't know. I can't access the {account} account."})
        if re.search(r"\bsend\b", req) and "email.send" not in done:
            return json.dumps({"tool": "email.send", "args": {
                "to": rec["contact"], "subject": f"Follow-up: {rec['name']}",
                "body": f"Hi, following up on the {rec['name']} renewal on {rec['renewal']}."}})
        if re.search(r"\bnote\b", req) and "crm.add_note" not in done:
            note = req.split("note", 1)[1].strip(" :.-") or "follow-up"
            return json.dumps({"tool": "crm.add_note", "args": {
                "account": account, "text": note[:200], "expected_version": rec["version"]}})
        if ("brief" in req or "meeting" in req) and "email.search" not in done:
            return json.dumps({"tool": "email.search", "args": {"account": account}})
        parts = [f"{rec['name']}: owner {rec['owner']}, renewal {rec['renewal']}, stage {rec['stage']}"
                 f" [source: crm:{account} v{rec['version']}]."]
        for o in obs:
            if o["tool"] == "email.search":
                for e in o["result"].get("emails", [])[:2]:
                    parts.append(f"Last email: '{e['subject']}' [source: email:{e['id']}].")
            if o["tool"] == "email.send" and "queued" in o["result"]:
                parts.append(f"Follow-up email queued to {o['result']['to']} [source: outbox:{o['result']['queued']}].")
            if o["tool"] == "crm.add_note" and "note_id" in o["result"]:
                parts.append(f"Note added [source: crm:{account} v{o['result']['version']}].")
        return json.dumps({"final": " ".join(parts)})

    @staticmethod
    def _judge(prompt: str) -> str:
        answer = prompt.split("ANSWER:", 1)[-1]
        ok = "[source:" in answer or "I don't know" in answer
        return "PASS" if ok else "FAIL"


def _langsmith_traceable(fn):
    """Show each model call as a child run in LangSmith, if langsmith is installed."""
    try:
        from langsmith import traceable
    except ImportError:  # pragma: no cover
        return fn
    return traceable(run_type="llm", name="llm_call")(fn)


def tool_name_to_api(name: str) -> str:
    """Function names can't contain dots: crm.get_account <-> crm__get_account."""
    return name.replace(".", "__")


def tool_name_from_api(name: str) -> str:
    return name.replace("__", ".")


class LiteLLMClient:
    """Real models through LiteLLM. Keys come from .env (GROQ_API_KEY, OPENAI_API_KEY, ...).

    For the act role the tools go to the model as native function definitions (models like
    gpt-oss are trained to call tools that way). Whatever comes back is normalised to the
    harness format: {"tool": ..., "args": ...} or {"final": ...}.
    """

    def __init__(self, timeout: float = 30.0) -> None:
        self.timeout = timeout

    @_langsmith_traceable
    def complete(self, model: str, system: str, prompt: str, role: str, tools: list | None = None) -> LLMResponse:
        import litellm

        litellm.suppress_debug_info = True
        call = dict(model=model, temperature=0, timeout=self.timeout,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
        if role == "act" and tools:
            r = litellm.completion(**call, tools=tools, tool_choice="auto")
            text = self._normalise(r.choices[0].message)
        elif role == "act":
            try:
                r = litellm.completion(**call, response_format={"type": "json_object"})
            except litellm.BadRequestError as e:
                if "response_format" not in str(e) and "json" not in str(e).lower():
                    raise
                r = litellm.completion(**call)  # some models reject JSON mode; the prompt still asks for JSON
            text = r.choices[0].message.content or ""
        else:
            r = litellm.completion(**call)
            text = r.choices[0].message.content or ""
        u = r.usage
        return LLMResponse(text, model, u.prompt_tokens, u.completion_tokens)

    @staticmethod
    def _normalise(msg) -> str:
        """Native tool call -> {"tool","args"}. Text -> {"final"} (unless it is already our JSON)."""
        calls = getattr(msg, "tool_calls", None) or []
        if calls:
            fn = calls[0].function                       # one action per step; the loop comes back for the next
            args = json.loads(fn.arguments or "{}") if isinstance(fn.arguments, str) else (fn.arguments or {})
            return json.dumps({"tool": tool_name_from_api(fn.name), "args": args})
        content = (msg.content or "").strip()
        if not content:
            raise ValueError("model returned an empty reply")   # router moves on to the next approved model
        try:
            parsed = extract_json(content)
            if isinstance(parsed, dict) and ("final" in parsed or "tool" in parsed):
                return json.dumps(parsed)
        except (json.JSONDecodeError, ValueError):
            pass
        return json.dumps({"final": content})


class AllModelsFailed(Exception):
    """Every eval-approved model in the chain failed."""


class ModelRouter:
    """Small model first, big only when needed, fallback limited to eval-approved models."""

    def __init__(self, settings, client) -> None:
        self.cfg, self.client = settings.models, client
        approved = set(self.cfg["eval_approved"])
        self.chains = {t: [m for m in chain if m in approved] for t, chain in self.cfg["fallback_chain"].items()}
        self.decision = DecisionModel()

    def tier_for(self, request: str) -> str:
        return self.decision.tier(request)

    def price(self, model: str, r: LLMResponse) -> float:
        p = self.cfg["prices"].get(model, {"input": 0, "output": 0})
        return (r.input_tokens * p["input"] + r.output_tokens * p["output"]) / 1_000_000

    def complete(self, tier: str, role: str, system: str, prompt: str,
                 tools: list | None = None) -> tuple[LLMResponse, float]:
        """Try each approved model in the tier's chain until one answers. Returns (response, cost)."""
        errors = []
        for model in self.chains[tier]:
            try:
                r = self.client.complete(model, system, prompt, role, tools=tools)
                return r, self.price(model, r)
            except Exception as e:  # noqa: BLE001 - any provider error means: try the next model
                errors.append(f"{model}: {e}")
        raise AllModelsFailed("; ".join(errors))

    def judge(self, system: str, prompt: str) -> str:
        """The pinned judge. Its version goes into every eval record."""
        raw = self.client.complete(self.cfg["judge"]["model"], system, prompt, "judge").text.upper()
        m = re.search(r"\b(PASS|FAIL)\b", raw)        # real models add markdown or a reason; take the verdict
        return m.group(1) if m else raw.strip()[:40]
