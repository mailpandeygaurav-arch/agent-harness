"""Real-model client, with litellm mocked. Skipped if the llm extra isn't installed."""
import json
from types import SimpleNamespace

import pytest

litellm = pytest.importorskip("litellm")
from harness.router import LiteLLMClient  # noqa: E402


def _resp(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3))


def test_act_asks_for_json_mode(monkeypatch):
    seen = []
    monkeypatch.setattr(litellm, "completion", lambda **kw: seen.append(kw) or _resp('{"final": "x"}'))
    r = LiteLLMClient().complete("groq/openai/gpt-oss-20b", "sys", "p", "act")
    assert r.text == '{"final": "x"}' and r.input_tokens == 10
    assert seen[0]["response_format"] == {"type": "json_object"} and seen[0]["temperature"] == 0


def test_falls_back_when_model_rejects_json_mode(monkeypatch):
    calls = []

    def fake(**kw):
        calls.append(kw)
        if "response_format" in kw:
            raise litellm.BadRequestError("response_format json_object not supported", "groq/x", "groq")
        return _resp('{"final": "ok"}')
    monkeypatch.setattr(litellm, "completion", fake)
    assert LiteLLMClient().complete("groq/x", "s", "p", "act").text == '{"final": "ok"}'
    assert len(calls) == 2 and "response_format" not in calls[1]


def test_other_bad_requests_are_raised(monkeypatch):
    def fake(**kw):
        raise litellm.BadRequestError("context length exceeded", "groq/x", "groq")
    monkeypatch.setattr(litellm, "completion", fake)
    with pytest.raises(litellm.BadRequestError):
        LiteLLMClient().complete("groq/x", "s", "p", "act")


def _tool_resp(name, arguments):
    call = SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]))],
                           usage=SimpleNamespace(prompt_tokens=50, completion_tokens=8))


def test_native_tool_call_becomes_harness_action(monkeypatch, rt):
    seen = []
    monkeypatch.setattr(litellm, "completion", lambda **kw: seen.append(kw) or _tool_resp("crm__get_account", '{"account": "acme"}'))
    r = LiteLLMClient().complete("groq/openai/gpt-oss-20b", "s", "p", "act", tools=rt.registry.specs())
    assert json.loads(r.text) == {"tool": "crm.get_account", "args": {"account": "acme"}}
    assert seen[0]["tool_choice"] == "auto" and "response_format" not in seen[0]
    names = {t["function"]["name"] for t in seen[0]["tools"]}
    assert names == {"crm__get_account", "email__search", "crm__add_note", "email__send"}


def test_plain_text_reply_becomes_final(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kw: _resp("Acme renews 2027-01-15 [source: crm:acme v3]."))
    r = LiteLLMClient().complete("m", "s", "p", "act", tools=[{"type": "function"}])
    assert json.loads(r.text) == {"final": "Acme renews 2027-01-15 [source: crm:acme v3]."}
    monkeypatch.setattr(litellm, "completion", lambda **kw: _resp('{"final": "done"}'))
    assert json.loads(LiteLLMClient().complete("m", "s", "p", "act", tools=[{}]).text) == {"final": "done"}


def test_empty_reply_raises_so_router_falls_back(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kw: _resp(""))
    with pytest.raises(ValueError):
        LiteLLMClient().complete("m", "s", "p", "act", tools=[{}])


def test_full_run_with_native_tool_calls(monkeypatch, tmp_path):
    """The whole loop on LiteLLMClient with a scripted 'Groq': tool call, tool call, plain-text answer."""
    from harness.runtime import build_runtime
    replies = iter([_tool_resp("crm__get_account", '{"account": "acme"}'),
                    _tool_resp("email__search", '{"account": "acme"}'),
                    _resp("Acme Corp renews 2027-01-15 [source: crm:acme v3]. Last email asks about pricing [source: email:e1].")])
    monkeypatch.setattr(litellm, "completion", lambda **kw: next(replies))
    rt = build_runtime(client=LiteLLMClient(), data_dir=tmp_path, sample_seed=1)
    rt.harness.on_complete.clear()                  # no judge call in this test
    run = rt.harness.run(rt.caller("alice"), "Brief me for my meeting with acme")
    assert run["status"] == "completed" and "[source: crm:acme v3]" in run["answer"]
    assert [o["tool"] for o in run["observations"]] == ["crm.get_account", "email.search"]
    assert run["tainted"] is True


def test_judge_verdict_parsed_from_chatty_reply(rt):
    class Chatty:
        def complete(self, model, system, prompt, role, tools=None):
            from harness.router import LLMResponse
            return LLMResponse("**Pass** - every fact is cited.", model, 1, 1)
    rt.router.client = Chatty()
    assert rt.router.judge("s", "p") == "PASS"
