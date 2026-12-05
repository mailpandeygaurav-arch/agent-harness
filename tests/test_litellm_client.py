"""Real-model client, with litellm mocked. Skipped if the llm extra isn't installed."""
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
