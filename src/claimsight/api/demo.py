"""The public demo (`CLAIMSIGHT_DEMO=true`): a page at `/` for filing the golden claims.

The page is one static file (static/demo.html) that talks to the ordinary API: it lists the
samples from `GET /demo/samples`, files one with `POST /claims` under a fresh id, and posts
the adjuster's review when the claim waits for one. Replay mode, so nothing calls a model:
photo detections come with each sample, and an edited statement that has no recorded
coverage review keeps the rules' finding (the decision says so).

Besides the golden claims and their fraud variants, three samples show the newer agents:

* two where the claimant follow-up agent (agents/followup.py) asks for missing evidence.
  The visitor plays the claimant: send what's asked (a canned answer kept here, the
  complete version of the claim) or don't answer, via `POST /demo/claims/{id}/followup`.
  Canned, because a real answer is uploaded photo files, and replay needs recorded
  detections for any photo it sees;
* one linked to a fraud ring (fraud_ring.py). The demo seeds the ring graph with 300
  unrelated claimants and two earlier ring claims, so rarity weights mean something.
"""

from __future__ import annotations

import copy
import json
import random
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from claimsight.schemas import FollowUpAnswer

PAGE = Path(__file__).with_name("static") / "demo.html"

# What each fraud variant changes, for the sample picker (scripts/make_fraud_variants.py).
VARIANTS = {
    "EXIF": "a photo taken a month before the loss",
    "DUP": "a photo already seen on an earlier claim",
    "FLIP": "the statement says the claimant caused it",
}


def describe(claim_id: str, statement: str) -> str:
    for suffix, what in VARIANTS.items():
        if claim_id.endswith(f"-V-{suffix}"):
            return f"Same claim as {claim_id.split('-V-')[0]}, but {what}"
    return statement


RING_PHONE, RING_ACCOUNT = "demo-ring-phone", "demo-ring-account"


def extra_samples(golden: dict[str, dict]) -> list[dict]:
    """The samples for the newer agents, built from golden claims."""
    out = []
    novin = copy.deepcopy(golden["CLM-0003"])
    vin, novin["vin"] = novin["vin"], None
    novin["claim_id"] = "CLM-0003-V-NOVIN"
    out.append(
        {
            "id": novin["claim_id"],
            "title": "Same claim as CLM-0003, but the VIN is missing: the system asks the "
            "claimant for it before approving",
            "expected": "approve",
            "claim": novin,
            "followup": {"note": f"Send the VIN ({vin})", "answer": {"vin": vin}},
        }
    )
    blur = copy.deepcopy(golden["CLM-0003"])
    sharp = copy.deepcopy(blur["photos"])
    statement = blur["statement"]
    blur["claim_id"] = "CLM-0003-V-BLUR"
    blur["statement"] = "There was a collision and my car needs repairs."
    for p in blur["photos"]:
        for d in p["recorded_detections"]:
            d["confidence"] = 0.55
    out.append(
        {
            "id": blur["claim_id"],
            "title": "Same claim as CLM-0003, but blurry photos and a vague statement: the "
            "system asks for a retake and where the car was hit",
            "expected": "approve",
            "claim": blur,
            "followup": {
                "note": "Retake the photo and say where the car was hit",
                "answer": {"photos": sharp, "text": statement},
            },
        }
    )
    ring = copy.deepcopy(golden["CLM-0001"])
    ring["claim_id"] = "CLM-0001-V-RING"
    ring["parties"] = {
        "claimant_id": "demo-person-c",
        "phone": RING_PHONE,
        "email": "demo-email-c",
        "bank_account": RING_ACCOUNT,
        "address": "demo-address-c",
    }
    out.append(
        {
            "id": ring["claim_id"],
            "title": "Same claim as CLM-0001, but filed with the phone of one earlier claim "
            "and the payout account of another: a fraud ring",
            "expected": "escalate",
            "claim": ring,
        }
    )
    return out


def seed_ring_graph(graph) -> None:
    """300 unrelated claimants, then two earlier claims the ring sample links to."""
    from claimsight.fraud_ring import ClaimNode

    rng = random.Random(7)
    for i in range(300):
        ents = {
            (k, f"demo-{k}-{i}") for k in ("phone", "email", "address", "bank_account", "plate")
        }
        ents.add(("repair_shop", f"demo-shop-{rng.randrange(12)}"))
        graph.add(
            ClaimNode(
                f"DEMO-BG-{i:03d}",
                f"demo-person-{i}",
                date(2026, 3, 1),
                33.0 + rng.uniform(-0.5, 0.5),
                -96.7 + rng.uniform(-0.5, 0.5),
                ents,
            )
        )
    for cid, who, ents in (
        ("DEMO-RING-A", "demo-person-a", {("phone", RING_PHONE), ("bank_account", "demo-a")}),
        ("DEMO-RING-B", "demo-person-b", {("phone", "demo-b"), ("bank_account", RING_ACCOUNT)}),
    ):
        graph.add(ClaimNode(cid, who, date(2026, 4, 2), 33.0, -96.7, ents))


@lru_cache
def load_samples(golden_dir: str) -> list[dict]:
    samples = []
    for name in ("claims.jsonl", "variants.jsonl"):
        for line in (Path(golden_dir) / name).read_text().splitlines():
            if not line.strip():
                continue
            case = json.loads(line)
            claim = case["claim"]
            samples.append(
                {
                    "id": claim["claim_id"],
                    "title": describe(claim["claim_id"], claim["statement"]),
                    "expected": case["labels"]["decision"],
                    "claim": claim,
                }
            )
    golden = {x["id"]: x["claim"] for x in samples}
    return samples + extra_samples(golden)


class DemoFollowUp(BaseModel):
    sample: str
    choice: Literal["answer", "decline"]


def router(golden_dir: Path, service=None) -> APIRouter:
    r = APIRouter()

    @r.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def page() -> str:
        return PAGE.read_text()

    @r.get("/demo/samples")
    async def samples() -> list[dict]:
        return load_samples(str(golden_dir))

    @r.post("/demo/claims/{claim_id}/followup")
    def followup(claim_id: str, body: DemoFollowUp):
        """Play the claimant: the sample's canned answer, or no answer."""
        sample = next((x for x in load_samples(str(golden_dir)) if x["id"] == body.sample), None)
        if sample is None or "followup" not in sample:
            raise HTTPException(404, "No follow-up answer for that sample.")
        st = service.status(claim_id)
        if st is None or st.status != "awaiting_claimant":
            raise HTTPException(409, f"Claim {claim_id} isn't waiting for the claimant.")
        if body.choice == "decline":
            answer = FollowUpAnswer(declined=True)
        else:
            answer = FollowUpAnswer.model_validate(sample["followup"]["answer"])
        return service.answer_followup(claim_id, answer)

    return r
