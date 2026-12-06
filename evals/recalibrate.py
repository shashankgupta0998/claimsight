"""Recalibrate the escalation cutoff on adjusters' audit reviews.

    curl -s localhost:8000/review/feedback > feedback.json
    uv run python -m evals.recalibrate feedback.json --out evals/reports/recalibrated.json
    export CLAIMSIGHT_ESCALATION_CALIBRATION=evals/reports/recalibrated.json
    export CLAIMSIGHT_ESCALATION_NOISE=feedback

Only audit rows count (claimsight/review.py). They're a uniform random sample of all
claims, each labelled by an adjuster who didn't see the system's proposal. Escalated
claims reviewed in the normal way are left out: they're the claims the system already
doubted, and they say nothing about the auto-decided ones, which is where the guarantee
lives. `evals/feedback_sim.py` measures what goes wrong if you use them anyway.

The output has the same shape as `make calibrate`'s report, with noise "feedback", so the
API reads it unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from claimsight.agents.escalation_score import DEFAULT_MODEL, LogisticScorer
from claimsight.review import clopper_pearson_upper
from evals.calibration import ltt_cutoff, outcome, rescore

ALPHAS = [0.02, 0.05, 0.10]


def audit_rows(feedback: list[dict]) -> list[dict]:
    return [r for r in feedback if r["audit"]]


def recalibrate(
    feedback: list[dict],
    alphas: list[float] = ALPHAS,
    delta: float = 0.1,
    scorer: LogisticScorer | None = None,
) -> dict:
    rows = audit_rows(feedback)
    scores: dict[str, list[dict]] = {}
    # Rows keep the confidence the live system used; the learned score can always be
    # recomputed from the stored features, the rule score only if it was the live one.
    rule_rows = [r for r in rows if r.get("score", "rules") == "rules"]
    if rule_rows:
        scores["rules"] = rule_rows
    if scorer is not None and rows:
        scores["learned"] = rescore(rows, scorer)
    results = []
    for score, srows in scores.items():
        for alpha in alphas:
            cutoff = ltt_cutoff(srows, alpha, delta)["cutoff"]
            o = outcome(srows, 1.01 if cutoff is None else cutoff)
            results.append(
                {
                    "noise": "feedback",
                    "score": score,
                    "alpha": alpha,
                    "delta": delta,
                    "cutoff": cutoff,
                    "cal": o
                    | {
                        "risk_upper": round(
                            clopper_pearson_upper(o["errors"], o["auto_decided"], delta), 4
                        )
                    },
                }
            )
    return {
        "source": "adjuster audit reviews",
        "audit_rows": len(rows),
        "reviews_total": len(feedback),
        "delta": delta,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("feedback", type=Path, help="GET /review/feedback saved as JSON")
    ap.add_argument("--alpha", type=float, nargs="+", default=ALPHAS)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--out", type=Path, default=Path("evals/reports/recalibrated.json"))
    args = ap.parse_args(argv)

    feedback = json.loads(args.feedback.read_text())
    scorer = LogisticScorer.load(DEFAULT_MODEL) if DEFAULT_MODEL.exists() else None
    report = recalibrate(feedback, args.alpha, args.delta, scorer)
    if not report["audit_rows"]:
        print("No audit reviews in the feedback: set CLAIMSIGHT_AUDIT_RATE.", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"{report['audit_rows']} audit reviews of {report['reviews_total']}")
    for r in report["results"]:
        cut = "none certified" if r["cutoff"] is None else f"{r['cutoff']:.2f}"
        print(
            f"  {r['score']:<8} alpha {r['alpha']:.2f}: cutoff {cut}, "
            f"audit risk {r['cal']['risk']:.4f} (upper {r['cal']['risk_upper']:.4f}), "
            f"escalation {r['cal']['escalation_rate']:.2f}"
        )
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
