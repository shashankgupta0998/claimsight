"""Claimant follow-up: what gets asked, what an answer may change, and the loop through
the graph, the service and the claimant's API."""

import io
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from claimsight.agents.followup import FollowUpAgent, merge
from claimsight.api.main import create_app
from claimsight.checkpoint import serializer
from claimsight.graph import build_graph
from claimsight.review import MemoryReviewStore
from claimsight.schemas import (
    ClaimInput,
    DamageItem,
    Decision,
    FollowUpAnswer,
    FollowUpQuestion,
    Photo,
    SignalStatus,
    VerificationSignal,
)
from claimsight.service import ClaimService, ReviewInput

PASS, FLAG, UNKNOWN = SignalStatus.PASS, SignalStatus.FLAG, SignalStatus.UNKNOWN


def sig(check, status, **evidence):
    return VerificationSignal(check=check, status=status, detail="", evidence=evidence)


def dmg(conf, photo="p1", part="bumper_rear"):
    return DamageItem(part=part, damage_type="dent", severity=0.5, confidence=conf, photo_id=photo)


@pytest.fixture
def base(golden_cases):
    return golden_cases["CLM-0003"]["claim"]  # a clean rear-end approval


def make(base, **changes) -> ClaimInput:
    c = json.loads(json.dumps(base)) | changes
    return ClaimInput.model_validate(c)


def blurry(base) -> dict:
    """CLM-0003 with photos the detector can barely read: escalated on confidence alone."""
    c = json.loads(json.dumps(base))
    for d in c["photos"][0]["recorded_detections"]:
        d["confidence"] = 0.55
    return c


# -- what gets asked -------------------------------------------------------------------


def test_asks_for_each_gap_on_a_low_confidence_escalation(base):
    claim = make(base, vin=None, statement="My car was damaged in an accident.")
    signals = [
        sig("vin_decode", UNKNOWN),
        sig("exif_consistency", UNKNOWN),
        sig("statement_consistency", UNKNOWN, stated_zone=None),
    ]
    qs = FollowUpAgent().plan(claim, Decision.ESCALATE, Decision.APPROVE, signals, [dmg(0.55)])
    assert {q.gap for q in qs} == {"vin", "original_photos", "impact_side"}
    # Original photos are the one photo request: clearer photos would ask twice.
    no_exif = [s for s in signals if s.check != "exif_consistency"]
    qs = FollowUpAgent().plan(claim, Decision.ESCALATE, Decision.APPROVE, no_exif, [dmg(0.55)])
    (photos,) = [q for q in qs if q.expects == "photos"]
    assert photos.gap == "clearer_photos" and photos.photo_ids == ["p1"]
    assert "bumper rear" in photos.ask


def test_never_asks_about_a_flag(base):
    claim = make(base, vin=None)
    signals = [sig("vin_decode", UNKNOWN), sig("statement_consistency", FLAG)]
    agent = FollowUpAgent()
    assert agent.plan(claim, Decision.ESCALATE, Decision.ESCALATE, signals, [dmg(0.55)]) == []
    # The naive baseline does, and asks for a rewritten story.
    naive = FollowUpAgent(ask_on_flags=True, required=())
    qs = naive.plan(claim, Decision.ESCALATE, Decision.ESCALATE, signals, [dmg(0.55)])
    assert any(q.gap == "impact_side" and q.replaces for q in qs)


def test_escalations_the_claimant_cant_fix_ask_nothing(base):
    # Coverage unclear or the estimate over the limit: escalated, but not on confidence.
    claim = make(base, vin=None)
    qs = FollowUpAgent().plan(
        claim, Decision.ESCALATE, Decision.ESCALATE, [sig("vin_decode", UNKNOWN)], [dmg(0.55)]
    )
    assert qs == []


def test_an_approval_missing_required_evidence_asks_for_it_only(base):
    claim = make(base, vin=None)
    signals = [sig("vin_decode", UNKNOWN), sig("statement_consistency", UNKNOWN)]
    qs = FollowUpAgent().plan(claim, Decision.APPROVE, Decision.APPROVE, signals, [dmg(0.55)])
    assert [q.gap for q in qs] == ["vin"]
    assert (
        FollowUpAgent(required=()).plan(
            claim, Decision.APPROVE, Decision.APPROVE, signals, [dmg(0.55)]
        )
        == []
    )


def test_rounds_are_capped(base):
    claim = make(base, vin=None)
    args = (claim, Decision.ESCALATE, Decision.APPROVE, [sig("vin_decode", UNKNOWN)], [])
    assert FollowUpAgent(max_rounds=1).plan(*args, rounds=0)
    assert FollowUpAgent(max_rounds=1).plan(*args, rounds=1) == []


# -- what an answer may change ---------------------------------------------------------


def test_merge_uses_only_what_was_asked(base):
    claim = make(base, vin=None)
    qs = [FollowUpQuestion(gap="vin", ask="", expects="vin")]
    answer = FollowUpAnswer(
        vin="1ftfw1e50nf000318", text="it was fine", photos=[Photo(photo_id="x")]
    )
    new, addendum, record = merge(claim, "", qs, answer, 1)
    assert new.vin == "1FTFW1E50NF000318" and new.photos == claim.photos and addendum == ""
    assert record.used == ["vin"] and set(record.ignored) == {"text", "photos"}


def test_merge_replaces_only_photos_asked_to_be_retaken(base):
    claim = make(base)
    qs = [
        FollowUpQuestion(
            gap="clearer_photos", ask="", expects="photos", photo_ids=["p1"], replaces=True
        )
    ]
    retake = Photo(photo_id="p1", phash="0" * 16)
    new, _, _ = merge(claim, "", qs, FollowUpAnswer(photos=[retake, Photo(photo_id="p9")]), 1)
    assert [p.photo_id for p in new.photos] == ["p1", "p9"] and new.photos[0].phash == "0" * 16
    # Not asked to retake p1: the old p1 stays and the new one is added beside it.
    qs = [FollowUpQuestion(gap="damage_photos", ask="", expects="photos")]
    new, _, _ = merge(claim, "", qs, FollowUpAnswer(photos=[retake]), 2)
    assert [p.photo_id for p in new.photos] == ["p1", "p1-f2"]


# -- the loop through the graph --------------------------------------------------------


@pytest.fixture
def service(deps):
    graph = build_graph(deps, checkpointer=MemorySaver(serde=serializer()), hitl=True)
    return ClaimService(graph, "replay", store=MemoryReviewStore())


def test_missing_vin_is_asked_for_then_the_claim_is_decided(service, base):
    st = service.run(make(base, vin=None))
    assert st.status == "awaiting_claimant"
    assert [q["gap"] for q in st.followup_request["questions"]] == ["vin"]
    assert not service.store.pending()  # not in the adjuster's queue
    st = service.answer_followup("CLM-0003", FollowUpAnswer(vin=base["vin"]))
    assert st.status == "decided" and st.packet.decision == Decision.APPROVE
    (r,) = st.packet.followups
    assert r.used == ["vin"]
    assert any(x.check == "vin_decode" and x.status == PASS for x in st.packet.signals)
    assert sum(x.check == "vin_decode" for x in st.packet.signals) == 1  # signals started over
    assert any(x.startswith("Follow-up 1: asked the claimant for vin") for x in st.packet.reasons)


def test_clearer_photos_turn_a_low_confidence_escalation_into_an_approval(service, base):
    st = service.run(ClaimInput.model_validate(blurry(base)))
    (q,) = st.followup_request["questions"]
    assert q["gap"] == "clearer_photos"
    sharp = Photo.model_validate(base["photos"][0])  # the same damage, seen clearly
    st = service.answer_followup("CLM-0003", FollowUpAnswer(photos=[sharp]))
    assert st.status == "decided" and st.packet.decision == Decision.APPROVE
    assert st.packet.confidence > 0.8


def test_the_answer_is_checked_like_the_claim(service, base):
    st = service.run(make(base, vin=None))
    st = service.answer_followup("CLM-0003", FollowUpAnswer(vin="1HGCM82633A004352"))
    # A VIN for another car is a flag, and a flag goes to an adjuster, not another question.
    assert st.status == "awaiting_review"
    assert any(x["check"] == "vin_decode" and x["status"] == "flag" for x in st.evidence["signals"])
    assert service.store.pending()


def test_no_answer_goes_to_an_adjuster_with_the_history(service, base):
    service.run(make(base, vin=None))
    st = service.answer_followup("CLM-0003", FollowUpAnswer(declined=True))
    assert st.status == "awaiting_review"
    assert st.evidence["followups"][0]["answer"]["declined"] is True
    st = service.resume("CLM-0003", ReviewInput(decision="approve", reviewer="kim"))
    assert st.packet.decision == Decision.APPROVE and st.packet.followups[0].answer.declined
    assert any("didn't answer" in x for x in st.packet.reasons)


def test_a_flagged_claim_goes_straight_to_the_adjuster(service, golden_cases):
    # A golden fraud case: flagged, so nobody asks the claimant to explain it.
    case = next(c for c in golden_cases.values() if c["labels"]["fraud_flags"])
    st = service.run(ClaimInput.model_validate(case["claim"]))
    assert st.status == "awaiting_review"


def test_offline_evals_never_ask(deps, base):
    packet = build_graph(deps).invoke({"claim": make(base, vin=None)})["packet"]
    assert packet.decision == Decision.APPROVE and packet.followups == []


def test_followup_off_skips_it(deps, base):
    s = deps.settings.model_copy(update={"followup": "off"})
    graph = build_graph(replace(deps, settings=s), checkpointer=MemorySaver(), hitl=True)
    st = ClaimService(graph, "replay").run(make(base, vin=None))
    assert st.status == "decided"


# -- the claimant's API ----------------------------------------------------------------


@pytest.fixture
def api(deps, tmp_path):
    s = deps.settings.model_copy(
        update={"api_key": "k", "followup_secret": "s3cret", "upload_dir": tmp_path}
    )
    return TestClient(create_app(replace(deps, settings=s), review_store=MemoryReviewStore()))


def file(api, base, **changes):
    body = json.loads(json.dumps(base)) | changes
    r = api.post("/claims", json=body, headers={"x-api-key": "k"})
    assert r.status_code == 200, r.text
    return r.json()


def jpeg(exif_time: str | None) -> bytes:
    from PIL import Image

    img = Image.new("RGB", (64, 48), (120, 30, 30))
    buf = io.BytesIO()
    if exif_time:
        exif = Image.Exif()
        exif[306] = exif_time
        img.save(buf, "JPEG", exif=exif.tobytes())
    else:
        img.save(buf, "JPEG")
    return buf.getvalue()


def test_claimant_answers_through_the_signed_link(api, base):
    st = file(api, base, vin=None)
    assert st["status"] == "awaiting_claimant"
    req = st["followup_request"]
    assert req["link"] == f"/followup/CLM-0003?token={req['token']}"
    url = f"/claims/CLM-0003/followup?token={req['token']}"
    assert api.get("/claims/CLM-0003/followup?token=nope").status_code == 403
    view = api.get(url).json()
    assert view["questions"][0]["gap"] == "vin"
    assert "reasons" not in view and "confidence" not in json.dumps(view)
    assert api.post(url, json={}).status_code == 422  # empty
    done = api.post(url, json={"vin": base["vin"]}).json()
    assert done["status"] == "decided" and "processed" in done["message"]
    assert "decision" not in done  # the claimant isn't told the outcome here
    assert api.post(url, json={"vin": base["vin"]}).status_code == 409
    assert api.get(f"/followup/CLM-0003?token={req['token']}").status_code == 200


def test_photos_are_read_from_the_uploaded_file_not_the_claimant(api, base):
    c = json.loads(json.dumps(base))
    for p in c["photos"]:
        for k in ("exif_taken_at", "exif_lat", "exif_lon"):
            p.pop(k)
    c["photos"][0]["recorded_detections"][0]["confidence"] = 0.55
    c["photos"][0]["recorded_detections"][1]["confidence"] = 0.55
    req = file(api, c)["followup_request"]
    t = req["token"]
    assert {q["gap"] for q in req["questions"]} == {"original_photos"}
    up = f"/claims/CLM-0003/followup/photos?token={t}&photo_id=p1"
    assert api.post(up, content=b"not an image").status_code == 415
    assert api.post(up.replace("p1", "../x"), content=jpeg(None)).status_code == 422
    r = api.post(up, content=jpeg("2026:07:09 17:10:00"))
    assert r.json() == {"photo_id": "p1", "has_exif": True}
    url = f"/claims/CLM-0003/followup?token={t}"
    assert api.post(url, json={"photo_ids": ["p7"]}).status_code == 422  # never uploaded
    assert api.post(url, json={"photo_ids": ["p1"]}).json()["status"] == "awaiting_review"
    ev = api.get("/claims/CLM-0003", headers={"x-api-key": "k"}).json()["evidence"]
    (p1,) = ev["claim"]["photos"]
    assert p1["exif_taken_at"] == "2026-07-09T17:10:00" and p1["recorded_detections"] is None
    assert any(s["check"] == "exif_consistency" and s["status"] == "pass" for s in ev["signals"])


def test_expire_needs_the_insurer_key(api, base):
    file(api, base, vin=None)
    assert api.post("/claims/CLM-0003/followup/expire").status_code == 401
    r = api.post("/claims/CLM-0003/followup/expire", headers={"x-api-key": "k"})
    assert r.json()["status"] == "awaiting_review"


# -- the simulation --------------------------------------------------------------------


def test_simulation_gap_policy_lets_no_more_fraud_through_than_none():
    from evals.followup_sim import build_world, run_policy, summarise

    world, extra = build_world(250, 7)
    m = {p: summarise(run_policy(world, extra, p)) for p in ("none", "gaps", "naive")}
    assert m["gaps"]["fraud_auto_approved"] <= m["none"]["fraud_auto_approved"]
    assert m["naive"]["fraud_auto_approved"] > m["none"]["fraud_auto_approved"]
    assert m["gaps"]["resolved_by_followup"] > 0
