"""Train the critic's learned confidence (agents/escalation_score.py).

    uv run python -m evals.train_escalation_score       # replay, no model calls, ~1 min

Draws fresh claims at every detector-noise level from the scenario generator, using
seed 303, which the calibration (101) and test (202) sets don't use. It runs the graph
with the cutoff at 0 and fits a logistic regression on the claims the hard rules would
approve: label 1 if the claim really should be approved, 0 if it should have gone to an
adjuster. Writes the weights as JSON next to the scorer, where calibration and the
critic read them.

The score is only a ranking. Whether it's any good shows up in `make calibrate`: the
escalation rate at the same certified error rate, on claims it never saw.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from claimsight.agents.escalation_score import DEFAULT_MODEL, fit_logistic
from evals.calibration import NOISE, deps_for, draw, propose, settings

TRAIN_SEED = 303


def auc(scores: list[float], labels: list[int]) -> float:
    """Probability a random positive outscores a random negative (ties count half)."""
    ranked = sorted(zip(scores, labels, strict=True))
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return float("nan")
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg_rank = (i + j + 1) / 2  # 1-based average rank of the tie group
        rank_sum += avg_rank * sum(lab for _, lab in ranked[i:j])
        i = j
    return round((rank_sum - pos * (pos + 1) / 2) / (pos * neg), 4)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=2000, help="claims per noise level")
    ap.add_argument("--seed", type=int, default=TRAIN_SEED)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args(argv)

    s = settings()
    rows = []
    for level, noise in NOISE.items():
        cases, extra = draw(args.n, args.seed, noise)
        rows += [r for r in propose(cases, deps_for(extra, s)) if r["proposed"] == "approve"]
        print(f"  ran {level}: {len(cases)} claims", file=sys.stderr)

    feats = [r["features"] for r in rows]
    labels = [int(r["gold"] == "approve") for r in rows]
    model = fit_logistic(feats, labels, l2=args.l2)
    train_auc = auc([model.score(f) for f in feats], labels)
    rule_auc = auc([r["confidence"] for r in rows], labels)
    model.meta = {
        "trained_on": "generated claims the hard rules would approve, all noise levels",
        "seed": args.seed,
        "claims_per_level": args.n,
        "noise_levels": list(NOISE),
        "rows": len(rows),
        "positive_rate": round(sum(labels) / len(labels), 4),
        "l2": args.l2,
        "train_auc": train_auc,
        "rule_score_auc_same_rows": rule_auc,
    }
    args.out.write_text(json.dumps(model.to_json(), indent=1) + "\n")
    print(json.dumps(model.meta, indent=1))
    top = sorted(zip(model.names, model.weights, strict=True), key=lambda x: -abs(x[1]))[:8]
    print("largest weights (standardised):", ", ".join(f"{n} {w:+.2f}" for n, w in top))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
