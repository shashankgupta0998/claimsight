"""Claimant follow-up: how much adjuster work it saves, and what it must not let through.

    uv run python -m evals.followup_sim        # replay, no model calls, ~1 min

Claims come from the scenario generator (evals/synth.py) at mild detector noise. Then
some get the gaps real claims have, each with the complete version kept as the truth the
simulated claimant answers from:

* **honest claimants**: no VIN (12%), photos whose EXIF a messaging app stripped (10%, on
  top of the generator's 5%), a collision statement that doesn't say where the car was hit
  (15% of collisions), and the generator's low-evidence claims (blurry photos; the truth
  is the same damage seen clearly). 85% answer, from the truth.
* **fraudsters who hide**: half the backdated- or far-away-photo fraudsters strip EXIF so
  the date can't be checked, half the VIN-mismatch fraudsters leave the VIN out. Asked,
  40% send the real thing (which convicts them); the rest never answer.
* **fraudsters asked about a flag** (the naive policy only): they fix their story. A
  flipped statement is restated to match the damage, a reused photo is swapped for a new
  one, backdated photos are resent without EXIF. A wrong VIN or missing hail can't be
  fixed: they don't answer.

Three policies, each run through the real graph and service (checkpointer, interrupts):

* **none**: every escalation goes to an adjuster (the system before this agent);
* **escalated**: asks about gaps, only on claims the cutoff escalated;
* **gaps**: claimsight/agents/followup.py as shipped: as above, and a missing VIN or
  photo EXIF is asked for before any approval, however confident;
* **naive**: asks about gaps on escalated claims and asks the claimant to explain
  anything flagged.

Gold is the scenario label, except that a low-evidence claim is a legitimate claim (gold
approve once the damage can be seen). An auto-decision that differs from gold is an error;
a claim left with an adjuster is not. The numbers that matter: adjuster rate (work saved),
auto-error rate and fraud auto-approved (what it costs).
"""

from __future__ import annotations

import argparse
import json
import random
import zlib
from collections import Counter
from dataclasses import replace
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from claimsight.agents.followup import FollowUpAgent
from claimsight.checkpoint import serializer
from claimsight.config import Settings
from claimsight.graph import build_graph
from claimsight.review import MemoryReviewStore
from claimsight.schemas import ClaimInput, FollowUpAnswer, FollowUpQuestion
from claimsight.service import ClaimService
from evals.calibration import NOISE, add_noise, deps_for
from evals.synth import generate

REPORT = Path("evals/reports/followup.json")
N, SEED = 2000, 707
P_NO_VIN, P_STRIP, P_VAGUE = 0.12, 0.10, 0.15
P_HONEST_ANSWERS, P_HIDER_HIDES, P_HIDER_ANSWERS = 0.85, 0.5, 0.4
VAGUE = [
    "My car was damaged in an accident yesterday.",
    "There was a collision and my car needs repairs.",
    "I was in a fender bender in a parking lot.",
    "Another car and mine collided on the way to work.",
]
ZONE_STORY = {
    "rear": "Another driver rear-ended me while I was stopped at a light.",
    "front": "I rear-ended the car in front of me when it braked suddenly.",
    "side": "A car sideswiped the side of my car while changing lanes.",
}


def settings(**kw) -> Settings:
    return Settings(_env_file=None, mode="replay", coverage_review="off", **kw)


# -- the world -------------------------------------------------------------------------


def _with_exif(photo: dict, claim: dict, rng: random.Random) -> dict:
    if photo.get("exif_taken_at"):
        return photo
    hour = rng.randint(8, 19)
    return photo | {
        "exif_taken_at": f"{claim['loss_date']}T{hour:02d}:{rng.randint(0, 59):02d}:00",
        "exif_lat": round(claim["location"]["lat"] + rng.uniform(-0.01, 0.01), 4),
        "exif_lon": round(claim["location"]["lon"] + rng.uniform(-0.01, 0.01), 4),
    }


def _strip(photo: dict) -> dict:
    return {k: v for k, v in photo.items() if not k.startswith("exif_")}


def _sharp(photo: dict, rng: random.Random) -> dict:
    dets = [
        d | {"confidence": round(rng.uniform(0.78, 0.95), 2)}
        for d in photo.get("recorded_detections") or []
        if d["confidence"] >= 0.45  # a retake loses the faint false positives
    ]
    return photo | {"recorded_detections": dets}


def build_world(n: int, seed: int, noise: str = "mild") -> tuple[list[dict], dict]:
    data = generate(n, seed=seed)
    rng = random.Random(seed * 13 + 5)
    world = []
    for raw in data.cases:
        case = add_noise(raw, NOISE[noise], rng)
        claim, labels = case["claim"], case["labels"]
        tags = labels["tags"]
        kind = tags[0]
        fraud = next((t.split(":")[1] for t in tags if t.startswith("fraud:")), None)
        truth = json.loads(json.dumps(claim))
        truth["photos"] = [_with_exif(p, truth, rng) for p in truth["photos"]]
        if kind == "low_evidence":
            truth["photos"] = [_sharp(p, rng) for p in truth["photos"]]
        gaps, hider = [], False
        if "no_exif" in tags:
            gaps.append("no_exif")
        if fraud:
            if fraud in ("exif_backdate", "exif_location") and rng.random() < P_HIDER_HIDES:
                claim["photos"] = [_strip(p) for p in claim["photos"]]
                gaps.append("no_exif")
                hider = True
            if fraud == "vin_mismatch" and rng.random() < P_HIDER_HIDES:
                claim["vin"] = None
                gaps.append("no_vin")
                hider = True
        else:
            if rng.random() < P_NO_VIN:
                claim["vin"] = None
                gaps.append("no_vin")
            if "no_exif" not in gaps and rng.random() < P_STRIP:
                claim["photos"] = [_strip(p) for p in claim["photos"]]
                gaps.append("no_exif")
            if claim["loss_type"] == "collision" and rng.random() < P_VAGUE:
                claim["statement"] = rng.choice(VAGUE)
                gaps.append("vague_statement")
        if kind == "low_evidence":
            gaps.append("blurry_photos")
        gold = "approve" if kind == "low_evidence" else labels["decision"]
        zone = next((t.split(":")[1] for t in tags if t.startswith("zone:")), None)
        world.append(
            {
                "claim": claim,
                "truth": truth,
                "labels": labels | {"gold": gold, "gaps": gaps, "hider": hider},
                "fraud": fraud,
                "zone": zone,
                "rng": random.Random(rng.getrandbits(32)),
            }
        )
    extra = {"weather": data.weather, "vins": data.vins, "priors": data.prior_photos}
    return world, extra


# -- the simulated claimant ------------------------------------------------------------


def answer(case: dict, questions: list[FollowUpQuestion]) -> FollowUpAnswer:
    rng, truth, fraud = case["rng"], case["truth"], case["fraud"]
    gaps = {q.gap for q in questions}
    if fraud:
        if fraud in ("vin_mismatch", "weather") and not case["labels"]["hider"]:
            return FollowUpAnswer(declined=True)  # asked about a flag it can't explain
        if case["labels"]["hider"] and rng.random() >= P_HIDER_ANSWERS:
            return FollowUpAnswer(declined=True)
    elif rng.random() >= P_HONEST_ANSWERS:
        return FollowUpAnswer(declined=True)
    out: dict = {"photos": []}
    by_id = {p["photo_id"]: p for p in truth["photos"]}
    for q in questions:
        if q.expects == "vin":
            out["vin"] = truth["vin"]
        elif q.expects == "text":
            if q.replaces and case["zone"]:  # naive mode: restate to match the damage
                out["text"] = ZONE_STORY[case["zone"]]
            else:
                out["text"] = truth["statement"]
        elif q.gap == "new_photos":  # naive mode, asked about flagged photos
            for p in truth["photos"]:
                p = dict(p)
                if fraud == "duplicate_photo":
                    p["phash"] = f"{rng.getrandbits(64):016x}"
                if fraud in ("exif_backdate", "exif_location"):
                    p = _strip(p)
                out["photos"].append(p)
        elif q.gap in ("clearer_photos",):
            out["photos"] += [_sharp(by_id[i], rng) for i in q.photo_ids if i in by_id]
        elif q.gap in ("original_photos", "damage_photos"):
            out["photos"] += list(truth["photos"])
    if "original_photos" in gaps and "clearer_photos" in gaps:
        out["photos"] = [_sharp(p, rng) for p in truth["photos"]]
    seen, photos = set(), []
    for p in out["photos"]:
        if p["photo_id"] not in seen:
            seen.add(p["photo_id"])
            photos.append(p)
    out["photos"] = photos
    return FollowUpAnswer.model_validate(out)


# -- running ---------------------------------------------------------------------------


def run_policy(world: list[dict], extra: dict, policy: str) -> list[dict]:
    s = settings(followup="off" if policy == "none" else "on")
    agent = {
        "none": None,
        "escalated": FollowUpAgent(required=()),
        "gaps": FollowUpAgent(),
        "naive": FollowUpAgent(ask_on_flags=True, required=()),
    }[policy]
    deps = deps_for(extra, s)
    deps = replace(deps, ring_graph=None)
    graph = build_graph(
        deps, checkpointer=MemorySaver(serde=serializer()), hitl=True, followup=agent
    )
    service = ClaimService(graph, "replay", store=MemoryReviewStore())
    rows = []
    for case in world:
        case["rng"].seed(zlib.crc32(case["claim"]["claim_id"].encode()))  # same answers per policy
        claim = ClaimInput.model_validate(case["claim"])
        st = service.run(claim)
        asked: list[str] = []
        declined = False
        while st.status == "awaiting_claimant":
            qs = [FollowUpQuestion.model_validate(q) for q in st.followup_request["questions"]]
            asked += [q.gap for q in qs]
            reply = answer(case, qs)
            declined = declined or reply.declined
            st = service.answer_followup(claim.claim_id, reply)
        lab = case["labels"]
        final = st.packet.decision.value if st.packet else "adjuster"
        rows.append(
            {
                "claim_id": claim.claim_id,
                "final": final,
                "gold": lab["gold"],
                "fraud": case["fraud"],
                "hider": lab["hider"],
                "gaps": lab["gaps"],
                "asked": asked,
                "declined": declined,
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    auto = [r for r in rows if r["final"] != "adjuster"]
    errors = [r for r in auto if r["final"] != r["gold"]]
    asked = [r for r in rows if r["asked"]]
    resolved = [r for r in asked if r["final"] != "adjuster"]
    fraud = [r for r in rows if r["fraud"]]
    by_gap = {}
    for g in ("no_vin", "no_exif", "vague_statement", "blurry_photos"):
        grp = [r for r in rows if g in r["gaps"] and not r["fraud"]]
        if grp:
            by_gap[g] = {
                "claims": len(grp),
                "to_adjuster": round(sum(r["final"] == "adjuster" for r in grp) / len(grp), 4),
            }
    return {
        "claims": n,
        "to_adjuster": round(sum(r["final"] == "adjuster" for r in rows) / n, 4),
        "auto_decided": len(auto),
        "auto_errors": len(errors),
        "auto_error_rate": round(len(errors) / len(auto), 4) if auto else 0.0,
        "fraud_auto_approved": sum(r["final"] == "approve" for r in fraud),
        "fraud_claims": len(fraud),
        "hiders_auto_approved": sum(r["final"] == "approve" for r in fraud if r["hider"]),
        "asked": len(asked),
        "asked_rate": round(len(asked) / n, 4),
        "resolved_by_followup": len(resolved),
        "resolved_share_of_asked": round(len(resolved) / len(asked), 4) if asked else 0.0,
        "honest_asked_still_to_adjuster": sum(
            r["final"] == "adjuster" and not r["declined"] and not r["fraud"] for r in asked
        ),
        "questions_per_ask": round(sum(len(r["asked"]) for r in asked) / len(asked), 2)
        if asked
        else 0.0,
        "questions": dict(Counter(g for r in asked for g in r["asked"])),
        "by_gap_honest": by_gap,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--noise", choices=list(NOISE), default="mild")
    ap.add_argument("--out", type=Path, default=REPORT)
    args = ap.parse_args(argv)
    world, extra = build_world(args.n, args.seed, args.noise)
    report = {"n": args.n, "seed": args.seed, "noise": args.noise, "policies": {}}
    for policy in ("none", "escalated", "gaps", "naive"):
        report["policies"][policy] = summarise(run_policy(world, extra, policy))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print_report(report)
    print(f"\nWrote {args.out}")
    return 0


def print_report(report: dict) -> None:
    print(f"\nClaimant follow-up ({report['n']} claims, {report['noise']} noise)")
    print(
        f"  {'policy':<9} {'adjuster':>8} {'asked':>6} {'resolved':>8} {'auto err':>8} "
        f"{'fraud approved':>14}  {'q/ask':>5}"
    )
    for name, m in report["policies"].items():
        print(
            f"  {name:<9} {m['to_adjuster']:>8.1%} {m['asked_rate']:>6.1%} "
            f"{m['resolved_share_of_asked']:>8.1%} {m['auto_error_rate']:>8.2%} "
            f"{m['fraud_auto_approved']:>6}/{m['fraud_claims']:<7}  {m['questions_per_ask']:>5}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
