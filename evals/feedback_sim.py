"""Simulate the review loop: deploy a cutoff, let the world drift, catch it, recalibrate.

    uv run python -m evals.feedback_sim          # replay, no model calls, ~2 min

1. **Deploy.** The cutoff is calibrated on synthetic claims at *mild* detector noise
   (`make calibrate`'s method, alpha 0.05).
2. **Drift.** Claims arrive at *heavy* noise instead. Each one runs through the real
   service (graph, checkpointer, review queue) with a blind audit rate p. A simulated
   adjuster answers every review from the scenario label: approve or deny as labelled;
   for a claim labelled `escalate`, deny if it's a fraud case and approve otherwise, and
   in both cases "it needed a human".
3. **Detect.** The queue's audit stats (claimsight/review.py) compare the audit error
   rate's upper bound with alpha.
4. **Recalibrate** on the audit rows only (evals/recalibrate.py).
5. **Check** each cutoff on fresh heavy-noise claims it never saw.

Steps 3-5 repeat for several audit rates, since the rate is the price: more audits mean
more adjuster work, fewer mean a weaker certificate. Audit selection is a threshold on a
hash of the claim id, so the claims picked at 5% are a subset of those picked at 20%.
The stream runs once at the highest rate, and each lower rate is that feedback with the
extra audit claims taken out: dropped if the system would have auto-decided them,
kept as ordinary escalations if not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from claimsight.agents.escalation_score import DEFAULT_MODEL, LogisticScorer
from claimsight.checkpoint import make_checkpointer
from claimsight.graph import build_graph
from claimsight.review import MemoryReviewStore, audit_selected, stats
from claimsight.schemas import ClaimInput
from claimsight.service import ClaimService, ReviewInput
from evals.calibration import (
    NOISE,
    deps_for,
    draw,
    ltt_cutoff,
    outcome,
    propose,
    rescore,
    settings,
)
from evals.recalibrate import recalibrate

REPORT = Path("evals/reports/feedback_sim.json")


def adjuster(labels: dict) -> ReviewInput:
    gold = labels["decision"]
    if gold == "escalate":
        decision = "deny" if "fraud" in labels.get("tags", []) else "approve"
    else:
        decision = gold
    return ReviewInput(decision=decision, reviewer="sim", needs_review=gold == "escalate")


def stream(cases: list[dict], extra: dict, cutoff: float, audit_rate: float) -> list[dict]:
    """Run every claim through the service and answer every review. Returns the feedback."""
    s = settings().model_copy(update={"escalation_confidence": cutoff, "audit_rate": audit_rate})
    store = MemoryReviewStore()
    graph = build_graph(deps_for(extra, s), checkpointer=make_checkpointer(s), hitl=True)
    service = ClaimService(graph, "replay", store=store, cutoff=cutoff, score="rules")
    for case in cases:
        claim = ClaimInput.model_validate(case["claim"])
        if service.run(claim).status == "awaiting_review":
            service.resume(claim.claim_id, adjuster(case["labels"]))
    return store.feedback()


def at_rate(feedback: list[dict], rate: float) -> list[dict]:
    """The feedback a lower audit rate would have produced from the same stream."""
    out = []
    for r in feedback:
        if not r["audit"] or audit_selected(r["claim_id"], rate):
            out.append(r)
        elif r["system_decision"] == "escalate":
            out.append(r | {"audit": False})  # reviewed anyway, just not blind
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=10000, help="claims in the live stream")
    ap.add_argument("--n-test", type=int, default=3000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--deploy-noise", default="mild", choices=list(NOISE))
    ap.add_argument("--world-noise", default="heavy", choices=list(NOISE))
    ap.add_argument("--out", type=Path, default=REPORT)
    args = ap.parse_args(argv)
    a, d = args.alpha, args.delta
    scorer = LogisticScorer.load(DEFAULT_MODEL) if DEFAULT_MODEL.exists() else None

    # 1. Deploy: calibrated where the world was assumed to be.
    cal_cases, cal_extra = draw(2000, 101, NOISE[args.deploy_noise])
    deployed = ltt_cutoff(propose(cal_cases, deps_for(cal_extra, settings())), a, d)["cutoff"]
    print(f"deployed cutoff {deployed} ({args.deploy_noise} noise, alpha {a})", file=sys.stderr)

    # Fresh claims from the drifted world, to score every cutoff on.
    test_cases, test_extra = draw(args.n_test, 606, NOISE[args.world_noise])
    test = propose(test_cases, deps_for(test_extra, settings()))
    test_learned = rescore(test, scorer) if scorer else None
    live_cases, live_extra = draw(args.n, 505, NOISE[args.world_noise])

    def score_on_test(cutoff, rows=test) -> dict:
        return outcome(rows, 1.01 if cutoff is None else cutoff)

    full = stream(live_cases, live_extra, deployed, max(args.rates))
    print(f"  streamed {args.n} claims: {len(full)} reviews", file=sys.stderr)
    runs = []
    for rate in sorted(args.rates):
        feedback = at_rate(full, rate)
        audit = recalibrate(feedback, [a], d, scorer)
        cut = {r["score"]: r["cutoff"] for r in audit["results"]}
        run = {
            "audit_rate": rate,
            "reviews": len(feedback),
            "review_share": round(len(feedback) / args.n, 4),
            "audit_rows": audit["audit_rows"],
            "monitor": stats(feedback, 0, alpha=a, delta=d),
            "deployed": {"cutoff": deployed, "test": score_on_test(deployed)},
            "recalibrated_rules": {
                "cutoff": cut.get("rules"),
                "test": score_on_test(cut.get("rules")),
            },
        }
        if test_learned is not None:
            run["recalibrated_learned"] = {
                "cutoff": cut.get("learned"),
                "test": score_on_test(cut.get("learned"), test_learned),
            }
        runs.append(run)

    report = {
        "alpha": a,
        "delta": d,
        "n": args.n,
        "n_test": args.n_test,
        "deploy_noise": args.deploy_noise,
        "world_noise": args.world_noise,
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print_report(report)
    print(f"\nWrote {args.out}")
    return 0


def print_report(report: dict) -> None:
    a = report["alpha"]
    print(
        f"\nReview loop: calibrated at {report['deploy_noise']} noise, world at "
        f"{report['world_noise']}, alpha {a}, {report['n']} claims"
    )
    for run in report["runs"]:
        m = run["monitor"]
        print(
            f"\n  audit rate {run['audit_rate']:.2f}: {run['reviews']} reviews "
            f"({run['review_share']:.0%} of claims), {run['audit_rows']} audit"
        )
        print(
            f"    monitor: audit error {m['audit_error_rate']} (upper {m['audit_error_upper']})"
            f" -> {m['guarantee']}"
        )
        for key in ("deployed", "recalibrated_rules", "recalibrated_learned"):
            if key not in run:
                continue
            c, t = run[key]["cutoff"], run[key]["test"]
            flag = "  > alpha" if t["risk"] > a else ""
            print(
                f"    {key:<22} cutoff {'none' if c is None else c:<5}  test risk "
                f"{t['risk']:.4f}  escalation {t['escalation_rate']:.2f}{flag}"
            )


if __name__ == "__main__":
    raise SystemExit(main())
