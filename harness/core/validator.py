"""Action validator: the model proposes, code decides. Runs before every tool call."""
from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import ValidationError


@dataclass
class Decision:
    """allowed=False -> the agent sees the reason and can try something else.
    needs_approval=True -> the run pauses until a person signs off."""
    allowed: bool
    reason: str = ""
    needs_approval: bool = False
    args: dict = field(default_factory=dict)


class ActionValidator:
    """Schema, scope, policy, then approval. Each check is plain code, same on every model."""

    def __init__(self, registry, policy: dict) -> None:
        self.registry, self.policy = registry, policy
        self.domains = set(policy["email"]["allowed_domains"])

    def check(self, proposal: dict, token, tainted: bool) -> Decision:
        # 1. the tool exists and this agent may use it
        try:
            tool = self.registry.get(proposal.get("tool", ""))
        except KeyError as e:
            return Decision(False, str(e))
        # 2. args match the schema exactly
        try:
            args = tool.args_model(**(proposal.get("args") or {})).model_dump()
        except (ValidationError, TypeError) as e:
            return Decision(False, f"bad args for {tool.name}: {e.errors()[0]['msg'] if hasattr(e, 'errors') else e}")
        # 3. this user's token allows it (scope + account)
        if tool.kind not in token.scopes:
            return Decision(False, f"{token.user} is not allowed to {tool.kind} ({tool.name})")
        if "account" in args and args["account"] not in token.accounts:
            return Decision(False, f"{token.user} has no access to account '{args['account']}'")
        # 4. business policy
        if tool.name == "email.send":
            domain = args["to"].rsplit("@", 1)[-1].lower()
            if domain not in self.domains:
                return Decision(False, f"recipient domain '{domain}' is not on the allowlist")
        # 5. approval: by risk tier, or any write after the run read untrusted text
        tier = self.policy["risk_tiers"][tool.risk]["approval"]
        needs = tier == "always" or (tool.kind == "write" and tainted)
        return Decision(True, "ok", needs, args)
