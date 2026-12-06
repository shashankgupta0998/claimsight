"""Review queue, blind audit sampling and the feedback that recalibration runs on."""

import os
import uuid
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from claimsight.api.main import create_app
from claimsight.graph import build_graph
from claimsight.review import (
    MemoryReviewStore,
    audit_selected,
    clopper_pearson_lower,
    clopper_pearson_upper,
    guarantee,
    label,
    stats,
)
from claimsight.service import ClaimService, ReviewInput, ReviewRefused
from evals.feedback_sim import adjuster, at_rate
from evals.recalibrate import recalibrate


def test_audit_selection_is_deterministic_nested_and_near_the_rate():
    ids = [f"C-{i}" for i in range(4000)]
    at5 = {i for i in ids if audit_selected(i, 0.05)}
    at20 = {i for i in ids if audit_selected(i, 0.2)}
    assert at5 <= at20  # a lower rate picks a subset: what feedback_sim relies on
    assert 0.04 < len(at5) / len(ids) < 0.06 and 0.18 < len(at20) / len(ids) < 0.22
    assert not any(audit_selected(i, 0.0) for i in ids)
    assert all(audit_selected(i, 1.0) for i in ids)
    assert audit_selected("C-7", 0.2) == audit_selected("C-7", 0.2)


def test_label_says_escalate_when_a_human_was_needed():
    assert label("approve", True) == "escalate"
    assert label("deny", False) == "deny"
    assert label("approve", None) == "approve"


def test_verdict_needs_a_bound_past_alpha():
    assert guarantee(0.0, 0.0, 0, 0.05) == "no audit data yet"
    # 1 clean audit proves nothing either way.
    assert guarantee(clopper_pearson_upper(0, 1, 0.1), 0.0, 1, 0.05).startswith("not shown")
    up, lo = clopper_pearson_upper(0, 60, 0.1), clopper_pearson_lower(0, 60, 0.1)
    assert guarantee(up, lo, 60, 0.05) == "holding"
    # 3 errors in 30 is above 5%, but not provably: no alarm yet.
    up, lo = clopper_pearson_upper(3, 30, 0.1), clopper_pearson_lower(3, 30, 0.1)
    assert guarantee(up, lo, 30, 0.05).startswith("not shown")
    up, lo = clopper_pearson_upper(20, 200, 0.1), clopper_pearson_lower(20, 200, 0.1)
    assert guarantee(up, lo, 200, 0.05).startswith("broken")


def test_clopper_pearson_lower_matches_the_closed_form_at_k_equals_n():
    # k = n: lower bound solves p^n = delta.
    assert clopper_pearson_lower(10, 10, 0.1) == pytest.approx(0.1 ** (1 / 10), rel=1e-6)


@pytest.fixture
def audited(deps):
    """A service where every claim is in the audit sample."""
    s = deps.settings.model_copy(update={"audit_rate": 1.0})
    from dataclasses import replace

    graph = build_graph(replace(deps, settings=s), checkpointer=MemorySaver(), hitl=True)
    return ClaimService(graph, "replay", store=MemoryReviewStore(), cutoff=0.6)


def test_audit_claim_is_reviewed_blind(audited, claim):
    st = audited.run(claim("CLM-0003"))  # the system would approve it
    assert st.status == "awaiting_review"
    assert st.review_request == {"claim_id": "CLM-0003", "audit": True}
    assert st.evidence["claim"]["claim_id"] == "CLM-0003"
    assert {"damage", "coverage", "signals", "estimate", "statement"} <= set(st.evidence)
    (item,) = audited.store.pending()
    assert item["audit"] and "proposed_decision" not in item and "reasons" not in item


def test_audit_review_needs_the_needed_a_human_answer(audited, claim):
    audited.run(claim("CLM-0003"))
    with pytest.raises(ReviewRefused):
        audited.resume("CLM-0003", ReviewInput(decision="approve", reviewer="a"))
    done = audited.resume(
        "CLM-0003", ReviewInput(decision="approve", reviewer="a", needs_review=False)
    )
    assert done.packet.audit and done.packet.system_decision.value == "approve"
    assert any("blind audit" in r for r in done.packet.reasons)
    (row,) = audited.store.feedback()
    assert row["audit"] and row["gold"] == "approve" and row["system_decision"] == "approve"
    assert row["features"] and row["cutoff"] == 0.6
    assert audited.store.pending() == []


def test_offline_evals_ignore_the_audit_rate(deps, claim):
    from dataclasses import replace

    s = deps.settings.model_copy(update={"audit_rate": 1.0})
    packet = build_graph(replace(deps, settings=s)).invoke({"claim": claim("CLM-0003")})["packet"]
    assert packet.decision.value == "approve"  # no adjuster to ask: the decision stands


@pytest.fixture
def client(deps):
    return TestClient(create_app(deps, review_store=MemoryReviewStore()))


def test_queue_lists_escalations_and_the_review_feeds_back(client, golden_cases):
    assert client.post("/claims", json=golden_cases["CLM-0004"]["claim"]).status_code == 200
    assert client.post("/claims", json=golden_cases["CLM-0003"]["claim"]).status_code == 200
    (item,) = client.get("/review/queue").json()  # the approved claim isn't queued
    assert item["claim_id"] == "CLM-0004" and not item["audit"]
    assert item["proposed_decision"] == "escalate" and item["reasons"]

    detail = client.get("/claims/CLM-0004").json()
    assert detail["evidence"]["claim"]["claim_id"] == "CLM-0004"

    body = {"decision": "deny", "reviewer": "adj-1", "needs_review": True, "reason": "other"}
    assert client.post("/claims/CLM-0004/review", json=body).json()["status"] == "decided"
    assert client.get("/review/queue").json() == []
    (row,) = client.get("/review/feedback").json()
    assert row["gold"] == "escalate" and row["adjuster_decision"] == "deny"
    st = client.get("/review/stats").json()
    assert st["reviewed"] == 1 and st["audit_reviewed"] == 0 and st["pending"] == 0
    assert st["guarantee"] == "no audit data yet"


def test_api_refuses_an_audit_review_without_the_label(deps, golden_cases):
    from dataclasses import replace

    s = deps.settings.model_copy(update={"audit_rate": 1.0})
    client = TestClient(create_app(replace(deps, settings=s), review_store=MemoryReviewStore()))
    client.post("/claims", json=golden_cases["CLM-0003"]["claim"])
    resp = client.post("/claims/CLM-0003/review", json={"decision": "approve", "reviewer": "a"})
    assert resp.status_code == 422 and "needs_review" in resp.json()["detail"]


def test_review_page_is_served(client):
    resp = client.get("/review")
    assert resp.status_code == 200 and "Review queue" in resp.text


def _row(cid, audit, system, gold, conf=0.9, proposed=None):
    return {
        "claim_id": cid,
        "audit": audit,
        "system_decision": system,
        "proposed": proposed or system,
        "gold": gold,
        "confidence": conf,
        "features": {},
        "needs_review": gold == "escalate",
        "adjuster_decision": "approve",
        "score": "rules",
    }


def test_recalibration_uses_audit_rows_only():
    # 200 clean audit denials certify the strict end; 50 escalated-claim reviews, all
    # "errors" if they were counted, must not move it.
    rows = [_row(f"A{i}", True, "deny", "deny", conf=0.0) for i in range(200)]
    rows += [_row(f"E{i}", False, "escalate", "deny", proposed="approve") for i in range(50)]
    report = recalibrate(rows, [0.05], 0.1, None)
    assert report["audit_rows"] == 200
    assert report["results"][0]["cutoff"] == 0.0


def test_stats_count_only_auto_decided_audit_claims():
    rows = [_row(f"A{i}", True, "approve", "approve") for i in range(9)]
    rows += [_row("A9", True, "approve", "escalate")]  # an auto-approval that needed a human
    rows += [_row("X", True, "escalate", "approve")]  # audit, but the system escalated it
    st = stats(rows, pending=2, alpha=0.05)
    assert st["audit_auto_decided"] == 10 and st["audit_errors"] == 1
    assert st["audit_error_rate"] == 0.1


def test_lower_audit_rate_is_a_subset_of_the_stream():
    ids = [f"C-{i}" for i in range(500)]
    full = [_row(i, audit_selected(i, 0.2), "approve", "approve") for i in ids]
    full += [_row("ESC", True, "escalate", "approve")]
    low = at_rate(full, 0.05)
    assert {r["claim_id"] for r in low if r["audit"]} == {
        i for i in ids if audit_selected(i, 0.05)
    } | ({"ESC"} if audit_selected("ESC", 0.05) else set())
    # Escalated claims stay reviewed, audit or not.
    assert any(r["claim_id"] == "ESC" for r in low)


def test_simulated_adjuster_follows_the_scenario_label():
    assert adjuster({"decision": "approve"}).needs_review is False
    esc = adjuster({"decision": "escalate", "tags": ["fraud", "fraud:weather"]})
    assert esc.decision.value == "deny" and esc.needs_review is True
    assert adjuster({"decision": "escalate", "tags": ["major"]}).decision.value == "approve"


DB_URL = os.environ.get("CLAIMSIGHT_TEST_DATABASE_URL")


@pytest.mark.pg
@pytest.mark.skipif(not DB_URL, reason="CLAIMSIGHT_TEST_DATABASE_URL not set")
def test_postgres_store_survives_a_new_connection():
    import psycopg

    from claimsight.review import PostgresReviewStore

    schema = f"review_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    sep = "&" if "?" in DB_URL else "?"
    url = f"{DB_URL}{sep}options={quote(f'-csearch_path={schema}')}"
    try:
        first = PostgresReviewStore(url)
        first.add_pending({"claim_id": "C1", "waiting_since": "2026-01-01T00:00:00+00:00"})
        first.add_pending({"claim_id": "C2", "waiting_since": "2026-01-02T00:00:00+00:00"})
        first.record(_row("C1", True, "approve", "approve") | {"reviewed_at": "2026-01-03"})
        first.pool.close()
        second = PostgresReviewStore(url)  # a restart: new pool, same tables
        assert [i["claim_id"] for i in second.pending()] == ["C2"]
        assert [r["claim_id"] for r in second.feedback()] == ["C1"]
        second.pool.close()
    finally:
        with psycopg.connect(DB_URL, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")
