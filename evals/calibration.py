"""Calibrated escalation: pick the critic's confidence cutoff with a statistical guarantee.

    uv run python -m evals.calibration            # replay, no model calls
    uv run python -m evals.calibration --n 3000 --alpha 0.05 --delta 0.1

The critic auto-approves a claim that passes every hard rule (no fraud flag, coverage
clear, estimate under the limit) when its confidence is at least `escalation_confidence`.
That cutoff was 0.6, picked by hand. This script picks it with Learn-then-Test
(Angelopoulos et al., 2021) so that, with probability at least 1 - delta over the
calibration draw,

    P(auto-decision is wrong | the claim was auto-decided) <= alpha

where "wrong" means the system approved or denied a claim whose label says something
else, including an auto-decision on a claim that should have gone to an adjuster.
Escalating is never an error here, only a cost, reported as the escalation rate.

Why not calibrate on the golden set: it scores 1.00, so there are no errors to calibrate
against, and its detections come from the same generator the 0.6 cutoff was tuned to
(low-evidence claims get confidences in 0.51-0.59). So this script:

1. draws fresh claims from the scenario generator with new seeds, one set for
   calibration and an independent one for testing (labels come from the scenario, never
   from the pipeline);
2. adds detector noise on top at a chosen level: confidence jitter, missed detections and
   confident false positives, the failure modes the real detector shows on held-out
   photos (README, "Damage detector");
3. runs the graph once per claim with the cutoff at 0 and records the critic's proposed
   decision and confidence (the cutoff is the critic's last rule, so the decision at any
   cutoff follows from those two);
4. tests cutoffs from strictest to loosest (fixed-sequence testing, no multiplicity
   correction needed) and keeps the loosest one whose binomial p-value for
   "risk > alpha" is at most delta;
5. reports risk, missed escalations and escalation rate on the test set, for the
   calibrated cutoff and for the hand-set 0.6.

The guarantee assumes calibration and future claims are exchangeable. It holds for the
noise level it was calibrated at; the report shows what happens when the noise is worse.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from claimsight.agents.critic import PART_ZONES
from claimsight.agents.escalation_score import DEFAULT_MODEL, LogisticScorer, features
from claimsight.config import Settings
from claimsight.deps import Deps, build_replay_deps
from claimsight.graph import build_graph
from claimsight.review import binom_cdf, clopper_pearson_upper
from claimsight.schemas import ClaimInput
from claimsight.tools.nhtsa import ReplayVinDecoder
from claimsight.tools.photos import InMemoryPhotoIndex
from claimsight.tools.weather import ReplayWeather
from evals.synth import generate

REPORT = Path("evals/reports/calibration.json")
GRID = [round(x * 0.01, 2) for x in range(100, -1, -1)]  # strictest first
AUTO = ("approve", "deny")
HAND_SET = 0.6


# -- detector noise ----------------------------------------------------------------------


@dataclass(frozen=True)
class Noise:
    conf_sd: float  # Gaussian jitter on every detection's confidence
    p_miss: float  # chance each detection is dropped
    p_fp: float  # chance each photo gains a confident false positive
    sev_sd: float  # Gaussian jitter on severity


NOISE = {
    "none": Noise(0.0, 0.0, 0.0, 0.0),
    "mild": Noise(0.05, 0.05, 0.10, 0.03),
    "moderate": Noise(0.10, 0.10, 0.25, 0.06),
    "heavy": Noise(0.15, 0.20, 0.50, 0.10),
}
FP_PARTS = sorted(PART_ZONES)
FP_TYPES = ("scratch", "dent")


def _clip(x: float) -> float:
    return round(min(1.0, max(0.0, x)), 2)


def add_noise(case: dict, noise: Noise, rng: random.Random) -> dict:
    """A copy of the case with noisier recorded detections. Labels are untouched."""
    case = json.loads(json.dumps(case))
    for photo in case["claim"]["photos"]:
        kept = []
        for d in photo.get("recorded_detections") or []:
            if rng.random() < noise.p_miss:
                continue
            kept.append(
                {
                    **d,
                    "confidence": _clip(d["confidence"] + rng.gauss(0, noise.conf_sd)),
                    "severity": _clip(d["severity"] + rng.gauss(0, noise.sev_sd)),
                }
            )
        if rng.random() < noise.p_fp:
            kept.append(
                {
                    "part": rng.choice(FP_PARTS),
                    "damage_type": rng.choice(FP_TYPES),
                    "severity": round(rng.uniform(0.1, 0.5), 2),
                    "confidence": round(rng.uniform(0.5, 0.85), 2),
                }
            )
        photo["recorded_detections"] = kept
    return case


# -- running the graph -------------------------------------------------------------------


def draw(n: int, seed: int, noise: Noise) -> tuple[list[dict], dict]:
    """n fresh claims plus the cassettes and prior photos their checks need."""
    data = generate(n, seed=seed)
    rng = random.Random(seed * 7919 + 1)
    cases = [add_noise(c, noise, rng) for c in data.cases]
    return cases, {"weather": data.weather, "vins": data.vins, "priors": data.prior_photos}


def deps_for(extra: dict, settings: Settings) -> Deps:
    base = build_replay_deps(settings)
    return replace(
        base,
        vin_decoder=ReplayVinDecoder(extra["vins"]),
        weather=ReplayWeather(extra["weather"]),
        photo_index=InMemoryPhotoIndex(extra["priors"]),
    )


def propose(cases: list[dict], deps: Deps) -> list[dict]:
    """Each claim's decision and confidence with the cutoff at 0 (cutoff applied later)."""
    graph = build_graph(deps)
    limit = deps.settings.auto_approve_limit_usd
    rows = []
    for case in cases:
        claim = ClaimInput.model_validate(case["claim"])
        packet = graph.invoke({"claim": claim})["packet"]
        rows.append(
            {
                "claim_id": claim.claim_id,
                "gold": case["labels"]["decision"],
                "proposed": packet.decision.value,
                "confidence": packet.confidence,
                "features": features(
                    claim.loss_type,
                    len(claim.photos),
                    packet.damage,
                    packet.signals,
                    packet.estimate,
                    limit,
                ),
                "tags": case["labels"].get("tags", []),
            }
        )
    return rows


def rescore(rows: list[dict], scorer: LogisticScorer) -> list[dict]:
    """The same claims with the learned score as their confidence."""
    return [r | {"confidence": scorer.score(r["features"])} for r in rows]


def decide(row: dict, cutoff: float) -> str:
    if row["proposed"] == "approve" and row["confidence"] < cutoff:
        return "escalate"
    return row["proposed"]


# -- statistics --------------------------------------------------------------------------


def outcome(rows: list[dict], cutoff: float) -> dict:
    n = len(rows)
    decided = [(r, decide(r, cutoff)) for r in rows]
    auto = [(r, d) for r, d in decided if d in AUTO]
    errors = sum(d != r["gold"] for r, d in auto)
    should_escalate = [r for r in rows if r["gold"] == "escalate"]
    missed = sum(d in AUTO for r, d in decided if r["gold"] == "escalate")
    wrongly_escalated = sum(d == "escalate" for r, d in decided if r["gold"] != "escalate")
    return {
        "cutoff": cutoff,
        "n": n,
        "auto_decided": len(auto),
        "errors": errors,
        "risk": round(errors / len(auto), 4) if auto else 0.0,
        "escalation_rate": round(1 - len(auto) / n, 4) if n else 0.0,
        "missed_escalations": missed,
        "missed_escalation_rate": round(missed / len(should_escalate), 4)
        if should_escalate
        else 0.0,
        "unneeded_escalations": wrongly_escalated,
        "decision_accuracy": round(sum(d == r["gold"] for r, d in decided) / n, 4) if n else 0.0,
    }


def ltt_cutoff(rows: list[dict], alpha: float, delta: float, grid=GRID) -> dict:
    """Loosest cutoff certified by fixed-sequence testing of H0: risk(cutoff) > alpha.

    The p-value is P(Binomial(n_auto, alpha) <= errors). Testing runs from the strictest
    cutoff down and stops at the first one it can't reject, so the family-wise error rate
    stays at delta without a correction. Returns None as the cutoff if even the strictest
    one fails (then every claim the hard rules would approve must escalate).
    """
    chosen = None
    for cutoff in grid:
        o = outcome(rows, cutoff)
        p = binom_cdf(o["errors"], o["auto_decided"], alpha) if o["auto_decided"] else 1.0
        if p > delta:
            break
        chosen = cutoff
    return {"cutoff": chosen, "alpha": alpha, "delta": delta}


def settings() -> Settings:
    # Defaults, not .env: the fresh claims have no recorded LLM reviews to replay.
    return Settings(_env_file=None, mode="replay", escalation_confidence=0.0, coverage_review="off")


# -- report ------------------------------------------------------------------------------


def run(
    n: int,
    alphas: list[float],
    delta: float,
    levels: list[str],
    cal_seed: int,
    test_seed: int,
    scorer: LogisticScorer | None = None,
) -> dict:
    s = settings()
    rows = {}
    for level in levels:
        for split, seed in (("cal", cal_seed), ("test", test_seed)):
            cases, extra = draw(n, seed, NOISE[level])
            rows[(level, split)] = propose(cases, deps_for(extra, s))
            print(f"  ran {level}/{split}: {len(cases)} claims", file=sys.stderr)

    scores = {"rules": rows}
    if scorer is not None:
        scores["learned"] = {k: rescore(v, scorer) for k, v in rows.items()}

    results = []
    for level in levels:
        for score, by_split in scores.items():
            cal, test = by_split[(level, "cal")], by_split[(level, "test")]
            for alpha in alphas:
                pick = ltt_cutoff(cal, alpha, delta)
                cutoff = pick["cutoff"]
                effective = 1.01 if cutoff is None else cutoff  # None: escalate every approval
                cal_o = outcome(cal, effective)
                upper = clopper_pearson_upper(cal_o["errors"], cal_o["auto_decided"], delta)
                results.append(
                    {
                        "noise": level,
                        "score": score,
                        "alpha": alpha,
                        "delta": delta,
                        "cutoff": cutoff,
                        "cal": cal_o | {"risk_upper": round(upper, 4)},
                        "test": outcome(test, effective),
                        # The same cutoff on claims noisier than it was calibrated on.
                        "shift": {
                            worse: outcome(by_split[(worse, "test")], effective)
                            for worse in levels[levels.index(level) + 1 :]
                        },
                    }
                )
        results.append(
            {
                "noise": level,
                "score": "rules",
                "hand_set": HAND_SET,
                "test": outcome(rows[(level, "test")], HAND_SET),
            }
        )
    return {
        "scorer": scorer.meta if scorer is not None else None,
        "n_per_split": n,
        "delta": delta,
        "seeds": {"cal": cal_seed, "test": test_seed},
        "noise_levels": {k: NOISE[k].__dict__ for k in levels},
        "results": results,
    }


def print_report(report: dict) -> None:
    print(f"\nCalibrated escalation (n={report['n_per_split']} per split, delta={report['delta']})")
    print(
        f"  {'noise':<9} {'score':<8} {'cutoff':<10} {'alpha':>5}  {'test risk':>9}  "
        f"{'missed esc':>10}  {'esc rate':>8}  {'accuracy':>8}"
    )
    for r in report["results"]:
        t = r["test"]
        if "hand_set" in r:
            label, alpha = f"{r['hand_set']} (hand)", ""
        else:
            label = "none" if r["cutoff"] is None else f"{r['cutoff']:.2f}"
            alpha = f"{r['alpha']:.2f}"
        flag = ""
        if "alpha" in r and t["risk"] > r["alpha"]:
            flag = "  > alpha"
        print(
            f"  {r['noise']:<9} {r['score']:<8} {label:<10} {alpha:>5}  {t['risk']:>9.4f}  "
            f"{t['missed_escalation_rate']:>10.4f}  {t['escalation_rate']:>8.4f}  "
            f"{t['decision_accuracy']:>8.4f}{flag}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=2000, help="claims per split")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.02, 0.05, 0.10])
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--noise", nargs="+", default=list(NOISE), choices=list(NOISE))
    ap.add_argument("--cal-seed", type=int, default=101)
    ap.add_argument("--test-seed", type=int, default=202)
    ap.add_argument("--out", type=Path, default=REPORT)
    ap.add_argument(
        "--scorer",
        type=Path,
        default=DEFAULT_MODEL,
        help="learned score to compare (make train-escalation-score); skipped if missing",
    )
    args = ap.parse_args(argv)
    scorer = LogisticScorer.load(args.scorer) if args.scorer.exists() else None

    levels = [k for k in NOISE if k in args.noise]  # keep mild -> heavy order
    report = run(args.n, args.alpha, args.delta, levels, args.cal_seed, args.test_seed, scorer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print_report(report)
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
