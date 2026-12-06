"""Fraud-ring detection: how many ring claims each method finds, and at what cost.

    uv run python -m evals.ring_eval        # pure Python, no model calls, ~1 min

Two generated worlds (evals/ring_synth.py), 4,000 claims each with 25 planted rings.
Thresholds are tuned on the dev world (seed 11) and reported on the test world (seed 22).

Methods:

* **per-claim**: the best a one-claim-at-a-time check can do, a reused-photo search
  against every earlier claim. It catches rings that reuse photos and nothing else.
* **naive graph**: link claims through anything they share, every shared thing worth 1,
  and flag the same way (score threshold plus 3 different claimants in the cluster).
* **weighted graph** (claimsight/fraud_ring.py): rarity-weighted, business links only as
  boosters, and same claimant, same household and same accident not counted.

Modes:

* **batch**: an investigator's sweep over every claim on file;
* **online**: claims in date order, each scored only against claims filed before it, the
  way the pipeline sees them. A ring's first claims can't be caught this way: there is
  nothing to link them to yet.

Claims the base generator already made fraudulent (a reused stock photo, a backdated
EXIF) are escalated by per-claim checks anyway. A ring flag on them costs nothing, so they
are reported apart from false flags, not counted as false or true.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from claimsight.fraud_ring import ClaimNode, RingGraph
from claimsight.schemas import ClaimInput
from evals.ring_synth import build_world

REPORT = Path("evals/reports/rings.json")
N, RINGS, DEV_SEED, TEST_SEED = 4000, 25, 11, 22
GRID = {
    "naive": [1, 2, 3, 4, 5, 6, 8, 10],
    "weighted": [5, 10, 15, 20, 25, 30, 40, 50, 60],
}


def _nodes(world) -> list[tuple[ClaimNode, dict]]:
    return [
        (ClaimNode.from_claim(ClaimInput.model_validate(c["claim"])), c["labels"])
        for c in world.cases
    ]


def scores(nodes, method: str, mode: str) -> list[dict]:
    """Per claim: score, cluster claimants, and labels. Thresholds are applied later."""
    rows = []
    if method == "per_claim":
        g = RingGraph(weighted=False)
        for node, labels in nodes:
            if mode == "online":
                pairs = g.pair_links(node)
                g.add(node)
            else:
                g.add(node)
                pairs = None
            rows.append({"node": node, "labels": labels, "pairs": pairs})
        out = []
        for r in rows:
            pairs = r["pairs"] if r["pairs"] is not None else g.pair_links(r["node"])
            photo = any(lk.kind == "photo" for v in pairs.values() for lk in v)
            out.append(_row(r["node"], r["labels"], 1.0 if photo else 0.0, 99))
        return out
    g = RingGraph(weighted=method == "weighted", min_score=0)
    if mode == "batch":
        for node, _ in nodes:
            g.add(node)
    for node, labels in nodes:
        a = g.assess(node)
        if mode == "online":
            g.add(node)
        rows.append(_row(node, labels, a.score, a.claimants))
    return rows


def _row(node, labels, score, claimants) -> dict:
    return {
        "claim_id": node.claim_id,
        "score": score,
        "claimants": claimants,
        "ring": labels["ring"],
        "style": labels["ring_style"],
        "share": labels["share"],
        "already_fraud": "fraud" in labels["tags"],
    }


def flagged(row: dict, threshold: float, min_claimants: int = 3) -> bool:
    return row["score"] >= threshold and row["claimants"] >= min_claimants


def metrics(rows: list[dict], threshold: float, rings: dict) -> dict:
    flags = [r for r in rows if flagged(r, threshold)]
    tp = sum(bool(r["ring"]) for r in flags)
    free = sum(not r["ring"] and r["already_fraud"] for r in flags)
    fp = len(flags) - tp - free
    pos = sum(bool(r["ring"]) for r in rows)
    legit = [r for r in rows if not r["ring"] and not r["already_fraud"]]
    by_ring: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        if r["ring"]:
            by_ring[r["ring"]].append(flagged(r, threshold))
    detected = {k for k, v in by_ring.items() if sum(v) >= len(v) / 2}
    surfaced = {k for k, v in by_ring.items() if any(v)}
    styles = Counter(rings[k]["style"] for k in rings)
    slices = {}
    for name in ("household", "repeat_claimant", "counterpart"):
        group = [r for r in legit if name in r["share"]]
        slices[name] = round(sum(flagged(r, threshold) for r in group) / len(group), 4)
    return {
        "threshold": threshold,
        "flags": len(flags),
        "ring_claims_found": tp,
        "false_flags": fp,
        "flags_on_already_fraud": free,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall": round(tp / pos, 4) if pos else 0.0,
        "false_flags_per_1000_legit": round(1000 * fp / len(legit), 2),
        "rings_detected": len(detected),  # at least half the members flagged
        "rings_surfaced": len(surfaced),  # at least one member flagged
        "rings": len(rings),
        "recall_by_style": {
            s: round(
                sum(flagged(r, threshold) for r in rows if r["style"] == s)
                / max(1, sum(r["style"] == s for r in rows)),
                4,
            )
            for s in styles
        },
        "false_flag_rate_by_slice": slices,
    }


def f1(m: dict) -> float:
    p, r = m["precision"], m["recall"]
    return 2 * p * r / (p + r) if p + r else 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--rings", type=int, default=RINGS)
    ap.add_argument("--out", type=Path, default=REPORT)
    args = ap.parse_args(argv)

    dev = build_world(args.n, DEV_SEED, args.rings)
    test = build_world(args.n, TEST_SEED, args.rings)
    dev_nodes, test_nodes = _nodes(dev), _nodes(test)
    report = {"n": args.n, "rings": args.rings, "seeds": [DEV_SEED, TEST_SEED], "results": []}
    for mode in ("batch", "online"):
        for method in ("per_claim", "naive", "weighted"):
            grid = GRID.get(method, [1.0])
            dev_rows = scores(dev_nodes, method, mode)
            best = max(grid, key=lambda t: f1(metrics(dev_rows, t, dev.rings)))
            m = metrics(scores(test_nodes, method, mode), best, test.rings)
            report["results"].append({"mode": mode, "method": method} | m)
            print(f"  {mode}/{method}: threshold {best}", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print_report(report)
    print(f"\nWrote {args.out}")
    return 0


def print_report(report: dict) -> None:
    print(f"\nFraud rings (test world: {report['n']} claims, {report['rings']} rings planted)")
    print(
        f"  {'mode':<7} {'method':<10} {'recall':>6} {'prec':>6} {'false/1k':>8} "
        f"{'rings':>7}  {'staged':>6} {'paper':>6} {'chain':>6}  {'household':>9}"
    )
    for r in report["results"]:
        st = r["recall_by_style"]
        print(
            f"  {r['mode']:<7} {r['method']:<10} {r['recall']:>6.2f} {r['precision']:>6.2f} "
            f"{r['false_flags_per_1000_legit']:>8.2f} {r['rings_detected']:>3}/{r['rings']:<3}  "
            f"{st.get('staged', 0):>6.2f} {st.get('paper', 0):>6.2f} {st.get('chain', 0):>6.2f}  "
            f"{r['false_flag_rate_by_slice']['household']:>9.3f}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
