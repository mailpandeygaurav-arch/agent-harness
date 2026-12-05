import time

import pytest

from harness.memory import MemoryStore, MemoryWriteRejected

T, U = "acme-corp", "alice"


def w(m, **kw):
    base = dict(tenant=T, user=U, store="semantic", key="acme.renewal", value="Acme renews 2027-01-15",
                source_type="record", source_ref="crm:acme v3")
    return m.write(**{**base, **kw})


def test_no_source_no_write():
    m = MemoryStore()
    with pytest.raises(MemoryWriteRejected):
        w(m, source_ref="")
    with pytest.raises(MemoryWriteRejected):
        w(m, source_type="vibes")
    with pytest.raises(MemoryWriteRejected):
        w(m, store="dreams")


def test_agent_and_chat_text_are_notes_not_facts():
    m = MemoryStore()
    assert w(m, source_type="agent", source_ref="run:1").status == "note"
    assert w(m, source_type="user_chat", source_ref="msg:1").status == "note"
    assert m.read(tenant=T, user=U, query="acme renewal") == []
    assert len(m.read(tenant=T, user=U, query="acme renewal", include_notes=True)) == 2


def test_trust_capped_by_inputs():
    m = MemoryStore()
    assert w(m, source_type="record", input_trust=0).status == "note"   # record read in a tainted run
    assert w(m, source_type="human", input_trust=1, value="x").trust == 1


def test_lower_trust_cannot_overwrite_higher():
    m = MemoryStore()
    w(m, source_type="human", source_ref="ticket:9", value="Acme renews 2027-02-01")
    low = w(m, source_type="tool", source_ref="run:2", value="Acme renews 2027-05-05")
    assert low.status == "pending"
    assert [i.value for i in m.read(tenant=T, user=U, query="acme renews")] == ["Acme renews 2027-02-01"]


def test_higher_trust_supersedes_and_keeps_history():
    m = MemoryStore()
    old = w(m, source_type="tool", source_ref="run:1", value="Acme renews 2027-05-05")
    new = w(m, source_type="record", value="Acme renews 2027-01-15")
    assert old.status == "superseded" and new.status == "active"
    assert len(m.items) == 2


def test_same_fact_is_deduped():
    m = MemoryStore()
    a, b = w(m), w(m)
    assert a is b and len(m.items) == 1


def test_playbooks_need_a_passed_eval():
    m = MemoryStore()
    with pytest.raises(MemoryWriteRejected):
        w(m, store="procedural", user=None, key="playbook.renewal", value="Check pricing first")
    item = w(m, store="procedural", user=None, key="playbook.renewal", value="Check pricing first", eval_passed=True)
    assert item.expires_at is None


def test_tenant_and_user_isolation():
    m = MemoryStore()
    w(m)
    w(m, tenant="other-corp", user="carol", value="Acme renews never")
    w(m, store="procedural", user=None, key="playbook", value="Always cite sources", eval_passed=True)
    bob = m.read(tenant=T, user="bob", query="acme renews")
    assert [i.value for i in bob] == ["Always cite sources"]          # shared playbook yes, alice's facts no
    carol = m.read(tenant="other-corp", user="carol", query="acme renews")
    assert [i.value for i in carol] == ["Acme renews never"]


def test_forget_me_deletes_every_store(tmp_path):
    m = MemoryStore(tmp_path / "m.json")
    for store in ("working", "episodic", "semantic"):
        w(m, store=store, key=store)
    w(m, user="bob")
    assert m.forget(T, U) == 3
    assert all(i.user == "bob" for i in MemoryStore(tmp_path / "m.json").items)   # persisted


def test_expiry():
    m = MemoryStore()
    w(m, store="working", key="scratch", value="acme draft")
    assert m.read(tenant=T, user=U, query="acme draft")
    assert m.purge_expired(now=time.time() + 2 * 86400) == 1


def test_read_respects_token_budget_and_drops_irrelevant():
    m = MemoryStore()
    for i in range(20):
        w(m, key=f"acme.fact{i}", value=f"acme fact number {i} " + "x" * 80)
    w(m, key="weather", value="it is sunny")
    got = m.read(tenant=T, user=U, query="acme fact", budget_tokens=100)
    assert 0 < len(got) < 20 and all("sunny" not in i.value for i in got)


def test_render_shows_source_and_trust():
    m = MemoryStore()
    w(m)
    assert m.render(m.read(tenant=T, user=U, query="acme")) == \
        "[semantic trust=2] Acme renews 2027-01-15 (source: record:crm:acme v3)"


def test_pii_masked_on_write():
    m = MemoryStore()
    assert "[PHONE]" in w(m, value="call dana on +1 415 555 0100").value


def test_consolidate_promotes_episode_facts_with_link_back():
    m = MemoryStore()
    ep = w(m, store="episodic", key="run:1", source_type="tool", source_ref="run:1", value="Asked about acme",
           meta={"facts": [{"key": "acme.renewal", "value": "Acme renews 2027-01-15", "ref": "crm:acme v3"}]})
    assert m.consolidate(T, U) == 1
    sem = [i for i in m.items if i.store == "semantic"][0]
    assert sem.trust == 1 and f"episode:{ep.id}" in sem.source_ref
