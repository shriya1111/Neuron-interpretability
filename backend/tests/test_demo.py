"""Public demo mode: visitors are isolated from each other's weight edits, and spending limits are enforced."""

import pytest
import torch
from fastapi.testclient import TestClient

from api import demo

pytestmark = pytest.mark.real_model
A = {"x-neuronlab-session": "visitor-aaaaaaaa"}
B = {"x-neuronlab-session": "visitor-bbbbbbbb"}
PROMPT = "The Eiffel Tower is located in the city of"


@pytest.fixture
def client(real, monkeypatch):
    from main import app
    from models.loader import manager
    monkeypatch.setenv("NEURONLAB_DEMO", "1")
    monkeypatch.setenv("NEURONLAB_DEMO_USAGE_FILE", "/tmp/neuronlab_demo_usage_test.json")
    manager.set(real)
    demo.SESSIONS.__init__()
    demo.BUDGET.__init__()
    yield TestClient(app, raise_server_exceptions=False)
    demo.SESSIONS.__init__()
    demo.BUDGET.__init__()


def _p_paris(c, headers):
    r = c.post("/interventions/run", headers=headers, json={"prompt": PROMPT, "interventions": [
        {"layer": 0, "neurons": [0], "op": "scale", "value": 1.0}], "target_tokens": [" Paris"]})
    assert r.status_code == 200, r.text
    return r.json()["comparison"]["targets"][0]["base"]["prob"]


def test_fork_shares_tensors_and_privatize_copies_one_layer(real):
    f = demo.fork(real)
    base_params = {id(p) for p in real.model.parameters()}
    assert {id(p) for p in f.model.parameters()} == base_params  # no weight memory used
    demo.privatize(f, 5)
    for lin in ("gate_proj", "up_proj", "down_proj"):
        w_f, w_b = getattr(f.adapter.mlp(5), lin).weight, getattr(real.adapter.mlp(5), lin).weight
        assert w_f is not w_b and torch.equal(w_f, w_b)
    assert f.adapter.mlp(6).down_proj.weight is real.adapter.mlp(6).down_proj.weight
    before = real.adapter.mlp(5).down_proj.weight[:, 7].clone()
    f.adapter.mlp(5).down_proj.weight.data[:, 7] = 0
    assert torch.equal(real.adapter.mlp(5).down_proj.weight[:, 7], before)


def test_visitors_do_not_share_weight_edits(client, real):
    p0 = _p_paris(client, A)
    r = client.post("/weights/edit", headers=A, json={"kind": "prune", "layer": 23, "neurons": [2252]})
    assert r.status_code == 200, r.text
    assert len(client.get("/weights/edits", headers=A).json()["edits"]) == 1
    assert client.get("/weights/edits", headers=B).json()["edits"] == []
    pa, pb = _p_paris(client, A), _p_paris(client, B)
    assert pb == pytest.approx(p0, abs=1e-6)          # B still sees the original model
    assert pa == pytest.approx(0.8338, abs=2e-3)      # A sees the pruned model (= zeroing it at all positions)
    assert float(real.adapter.mlp(23).down_proj.weight[:, 2252].abs().sum()) > 0  # shared weights untouched
    client.post("/weights/revert", headers=A, json={"all": True})
    assert _p_paris(client, A) == pytest.approx(p0, abs=1e-6)


def test_visitor_and_total_limits(client, monkeypatch):
    monkeypatch.setenv("NEURONLAB_DEMO_VISITOR_USD_PER_DAY", "0")
    r = client.post("/inference", headers=A, json={"prompt": PROMPT})
    assert r.status_code == 429 and "your demo budget" in r.json()["detail"]
    assert client.get("/health").status_code == 200                       # free endpoints keep working
    assert client.get("/demo/budget", headers=A).json()["you_limit_usd"] == 0
    monkeypatch.setenv("NEURONLAB_DEMO_VISITOR_USD_PER_DAY", "1")
    monkeypatch.setenv("NEURONLAB_DEMO_TOTAL_USD_PER_DAY", "0")
    r = client.post("/inference", headers=B, json={"prompt": PROMPT})
    assert r.status_code == 503 and "budget for today" in r.json()["detail"]
    assert client.get("/models/config", headers=B).status_code == 200  # the page still loads and shows the message


def test_compute_is_metered_per_visitor(client):
    assert client.post("/inference", headers=A, json={"prompt": PROMPT}).status_code == 200
    a, b = client.get("/demo/budget", headers=A).json(), client.get("/demo/budget", headers=B).json()
    assert a["you_today_usd"] > 0 and b["you_today_usd"] == 0


def test_jobs_are_private_and_models_restricted(client):
    from api.jobs import jobs
    j = jobs.submit("test", {}, lambda job: {"ok": True}, owner="visitor-aaaaaaaa")
    assert client.get(f"/experiments/{j.id}", headers=A).status_code == 200
    assert client.get(f"/experiments/{j.id}", headers=B).status_code == 404
    r = client.post("/models/load", headers=A, json={"model_id": "meta-llama/Llama-3.1-8B-Instruct"})
    assert r.status_code == 400 and "public demo can load" in r.json()["detail"]


def test_private_mode_unchanged(real, monkeypatch):
    from main import app
    from models.loader import manager
    monkeypatch.delenv("NEURONLAB_DEMO", raising=False)
    manager.set(real)
    c = TestClient(app)
    assert c.get("/demo/budget").status_code == 404
    assert c.post("/inference", headers=A, json={"prompt": PROMPT}).status_code == 200
