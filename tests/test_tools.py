import time

import pytest

from harness.gateway import Caller


def test_token_is_agent_scopes_and_user_scopes(rt):
    bob = rt.registry.issue_token(rt.caller("bob"), 60)
    assert bob.scopes == {"read"}                         # agent can write, bob can't -> no write
    alice = rt.registry.issue_token(rt.caller("alice"), 60)
    assert alice.scopes == {"read", "write"}
    rt.registry.agent_tools = {"crm.get_account"}         # agent narrowed -> alice narrowed too
    assert rt.registry.issue_token(rt.caller("alice"), 60).scopes == {"read"}


def test_tools_enforce_token_even_if_validator_is_skipped(rt):
    tok = rt.registry.issue_token(rt.caller("bob"), 60)
    with pytest.raises(PermissionError):
        rt.registry.tools["crm.get_account"].run(tok, {"account": "acme"}, "k")
    with pytest.raises(PermissionError):
        rt.registry.tools["crm.add_note"].run(tok, {"account": "globex", "text": "x", "expected_version": 1}, "k")


def test_expired_token_refused(rt):
    tok = rt.registry.issue_token(rt.caller("alice"), 60)
    tok.expires_at = time.time() - 1
    with pytest.raises(PermissionError, match="expired"):
        tok.check("read", "acme")


def test_tenants_never_see_each_other(rt):
    fake = Caller("alice", "other-corp", "sales", ["read"], ["acme"])   # right account name, wrong tenant
    tok = rt.registry.issue_token(fake, 60)
    with pytest.raises(LookupError):
        rt.registry.tools["crm.get_account"].run(tok, {"account": "acme"}, "k")


def test_unknown_tool_refused(rt):
    with pytest.raises(KeyError):
        rt.registry.get("shell.exec")
