import pytest

from harness.router import AllModelsFailed, DecisionModel, FakeLLM, ModelRouter, extract_json
from harness.runtime import build_runtime


def test_decision_model_sends_writes_to_big_and_reads_to_small():
    d = DecisionModel()
    assert d.tier("brief me on acme") == "small"
    assert d.tier("send acme the pricing") == "big"
    assert d.tier("add a note to acme") == "big"
    assert d.tier("x " * 300) == "big"


def test_fallback_to_next_approved_model(tmp_path):
    client = FakeLLM(fail_models={"fake/small-open-model"})
    rt = build_runtime(client=client, data_dir=tmp_path)
    run = rt.harness.run(rt.caller("alice"), "When does acme renew?")
    assert run["status"] == "completed"
    assert {c["model"] for c in client.calls if c["role"] == "act"} == {"fake/small-open-model", "fake/backup-model"}


def test_unapproved_models_never_in_chain(rt):
    rt.settings.models["fallback_chain"]["small"].append("fake/random-new-model")
    router = ModelRouter(rt.settings, FakeLLM())
    assert "fake/random-new-model" not in router.chains["small"]
    rt.settings.models["fallback_chain"]["small"].pop()


def test_all_models_down_hands_off(tmp_path):
    client = FakeLLM(fail_models={"fake/small-open-model", "fake/backup-model"})
    rt = build_runtime(client=client, data_dir=tmp_path)
    run = rt.harness.run(rt.caller("alice"), "When does acme renew?")
    assert run["status"] == "handed_off" and "All models failed" in run["answer"]
    with pytest.raises(AllModelsFailed):
        rt.router.complete("small", "act", "s", "p")


def test_cost_is_priced_per_model(rt):
    run = rt.harness.run(rt.caller("alice"), "When does acme renew?")
    assert run["cost"] > 0 and rt.obs.run_cost(run["id"]) == pytest.approx(run["cost"])


def test_extract_json_handles_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! here you go: {"final": "x"} hope it helps') == {"final": "x"}
    with pytest.raises(ValueError):
        extract_json("no json here")
