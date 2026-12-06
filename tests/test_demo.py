import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from claimsight.api.main import create_app

ROOT = Path(__file__).resolve().parents[1]


def demo_client(deps, **update) -> TestClient:
    s = deps.settings.model_copy(update={"demo": True, **update})
    return TestClient(create_app(type(deps)(**{**deps.__dict__, "settings": s})))


def test_demo_page_is_off_by_default(deps):
    client = TestClient(create_app(deps))
    # Without the demo, `/` opens the adjuster's review queue instead.
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 307 and resp.headers["location"] == "/review"
    assert client.get("/demo/samples").status_code == 404


def test_demo_serves_the_page_and_every_golden_claim(deps):
    client = demo_client(deps)
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "/demo/samples" in page.text
    samples = client.get("/demo/samples").json()
    ids = [s["id"] for s in samples]
    assert len(ids) == 20 and "CLM-0001" in ids and "CLM-0003-V-FLIP" in ids
    assert ids[-3:] == ["CLM-0003-V-NOVIN", "CLM-0003-V-BLUR", "CLM-0001-V-RING"]
    flip = next(s for s in samples if s["id"] == "CLM-0003-V-FLIP")
    assert flip["title"] == "Same claim as CLM-0003, but the statement says the claimant caused it"
    assert flip["expected"] == "escalate"


def test_every_demo_sample_runs_to_a_decision_or_the_adjuster(deps):
    client = demo_client(deps)
    for s in client.get("/demo/samples").json():
        claim = {**s["claim"], "claim_id": s["id"] + "-demo"}
        body = client.post("/claims", json=claim).json()
        assert body["status"] in ("decided", "awaiting_review", "awaiting_claimant"), s["id"]
        if body["status"] == "awaiting_claimant":
            answer = {"sample": s["id"], "choice": "answer"}
            url = f"/demo/claims/{claim['claim_id']}/followup"
            body = client.post(url, json=answer).json()
            assert body["status"] == "decided" and body["packet"]["decision"] == "approve"
        if body["status"] == "awaiting_review":
            review = {"decision": "approve", "reviewer": "demo-adjuster"}
            done = client.post(f"/claims/{claim['claim_id']}/review", json=review).json()
            assert done["status"] == "decided"


def test_the_newer_agents_show_in_their_samples(deps):
    client = demo_client(deps)
    samples = {s["id"]: s for s in client.get("/demo/samples").json()}
    novin = client.post("/claims", json=samples["CLM-0003-V-NOVIN"]["claim"]).json()
    assert [q["gap"] for q in novin["followup_request"]["questions"]] == ["vin"]
    url = "/demo/claims/CLM-0003-V-NOVIN/followup"
    assert client.post(url, json={"sample": "CLM-0001", "choice": "answer"}).status_code == 404
    done = client.post(url, json={"sample": "CLM-0003-V-NOVIN", "choice": "decline"}).json()
    assert done["status"] == "awaiting_review"
    assert (
        client.post(url, json={"sample": "CLM-0003-V-NOVIN", "choice": "answer"}).status_code == 409
    )
    ring = client.post("/claims", json=samples["CLM-0001-V-RING"]["claim"]).json()
    assert ring["status"] == "awaiting_review"
    sig = next(x for x in ring["evidence"]["signals"] if x["check"] == "fraud_ring")
    assert sig["status"] == "flag" and sig["evidence"]["cluster"] == [
        "CLM-0001-V-RING",
        "DEMO-RING-A",
        "DEMO-RING-B",
    ]


def test_the_demo_seeds_its_own_ring_graph(deps):
    demo_client(deps)
    assert "DEMO-RING-A" not in deps.ring_graph.nodes  # the shared deps are left alone


def test_an_edited_statement_still_gets_a_decision(deps):
    """No recorded coverage review for new wording: the rules' finding stands, no crash."""
    client = demo_client(deps)
    claim = client.get("/demo/samples").json()[0]["claim"]
    claim = {**claim, "claim_id": "EDITED", "statement": "A branch fell on the roof in a storm."}
    assert client.post("/claims", json=claim).json()["status"] in ("decided", "awaiting_review")


def test_demo_caps_the_claims_it_keeps(deps):
    client = demo_client(deps, demo_max_claims=2)
    claim = client.get("/demo/samples").json()[0]["claim"]
    for i in range(2):
        assert client.post("/claims", json={**claim, "claim_id": f"C{i}"}).status_code == 200
    full = client.post("/claims", json={**claim, "claim_id": "C2"})
    assert full.status_code == 503 and "restarts" in full.json()["detail"]
    assert client.get("/claims/C0").status_code == 200  # reading still works


@pytest.fixture(scope="module")
def build_space():
    spec = importlib.util.spec_from_file_location("build_space", ROOT / "scripts/build_space.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_docker_space_has_the_front_matter_the_demo_and_no_local_files(build_space, tmp_path):
    out = tmp_path / "space"
    files = build_space.build_docker(out)
    readme = (out / "README.md").read_text()
    assert readme.startswith("---\n") and "sdk: docker" in readme and "app_port: 8000" in readme
    dockerfile = (out / "Dockerfile").read_text()
    assert dockerfile.index("ENV CLAIMSIGHT_DEMO=true") < dockerfile.index("\nCMD ")
    assert (out / "src/claimsight/api/static/demo.html").exists()
    assert (out / "evals/golden/claims.jsonl").exists() and (out / "uv.lock").exists()
    for f in files:
        assert not f.startswith(("data/", "models/", "tests/", ".env", "evals/reports/")), f
    assert not (out / ".env").exists()


def test_space_build_refuses_to_delete_a_folder_it_did_not_make(build_space, tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(SystemExit):
        build_space.build_static(tmp_path)
    assert (tmp_path / "keep.txt").exists()


@pytest.fixture(scope="module")
def static_space(build_space, tmp_path_factory):
    out = tmp_path_factory.mktemp("static") / "space"
    build_space.build_static(out)
    return out


def test_static_space_is_the_demo_page_in_static_mode(static_space):
    readme = (static_space / "README.md").read_text()
    assert (
        readme.startswith("---\n") and "sdk: static" in readme and "app_file: index.html" in readme
    )
    page = (static_space / "index.html").read_text()
    assert page.count('data-mode="static"') == 1
    source = (ROOT / "src/claimsight/api/static/demo.html").read_text()
    assert page.replace(' data-mode="static"', "") == source  # one page, two modes


def test_static_space_saved_every_answer_the_page_asks_for(static_space, deps):
    """The page loads data/<id>.json on File claim, then data/<path>.<choice>.json for each
    choice it offers (the claimant's answer, the adjuster's decision). Each must exist and
    match what the API returns now."""
    data = static_space / "data"
    samples = json.loads((data / "samples.json").read_text())
    assert len(samples) == 20
    client = demo_client(deps)
    for s in samples:
        filed = json.loads((data / f"{s['id']}.json").read_text())
        claim = {**s["claim"], "claim_id": s["id"]}
        assert client.post("/claims", json=claim).json() == filed, s["id"]
        seen = {p.name for p in data.glob(f"{s['id']}.*.json")}
        expected: set[str] = set()
        todo = [(s["id"], filed)]
        while todo:
            path, body = todo.pop()
            choices = {
                "awaiting_claimant": ("answer", "decline"),
                "awaiting_review": ("approve", "deny"),
            }.get(body["status"], ())
            if not choices:
                assert body["status"] == "decided", path
            for choice in choices:
                name = f"{path}.{choice}"
                expected.add(f"{name}.json")
                nxt = json.loads((data / f"{name}.json").read_text())
                if choice in ("approve", "deny"):
                    assert nxt["packet"]["decision"] == choice
                    assert nxt["packet"]["decided_by"] == "demo-adjuster"
                todo.append((name, nxt))
        assert seen == expected, s["id"]
    blur = json.loads((data / "CLM-0003-V-BLUR.answer.json").read_text())
    assert blur["packet"]["decision"] == "approve" and blur["packet"]["followups"]
    assert (data / "CLM-0003-V-BLUR.decline.approve.json").exists()


def test_static_space_build_is_deterministic(build_space, static_space, tmp_path):
    again = tmp_path / "again"
    build_space.build_static(again)
    first = {p.relative_to(static_space): p.read_bytes() for p in static_space.rglob("*.json")}
    second = {p.relative_to(again): p.read_bytes() for p in again.rglob("*.json")}
    assert first == second
