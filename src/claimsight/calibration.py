"""Read the critic's escalation cutoff from a calibration report (evals/calibration.py).

The report lists, per detector-noise level and target error rate alpha, the loosest
confidence cutoff that Learn-then-Test certified on held-out claims: with probability at
least 1 - delta, auto-decisions are wrong at most alpha of the time. A null cutoff means
no cutoff could be certified, so every claim the hard rules would approve escalates.
"""

from __future__ import annotations

import json
from pathlib import Path

from claimsight.config import Settings

ESCALATE_ALL = 1.01  # above any confidence: nothing is auto-approved


def load_cutoff(path: Path, alpha: float, noise: str, score: str = "rules") -> tuple[float, str]:
    report = json.loads(Path(path).read_text())
    for r in report["results"]:
        if (
            r.get("noise") == noise
            and r.get("alpha") == alpha
            and r.get("score", "rules") == score
            and "cutoff" in r
        ):
            target = f"auto-decision error <= {alpha:g} at {noise} detector noise, {score} score"
            if r["cutoff"] is None:
                return ESCALATE_ALL, f"no cutoff certifies {target}, so all approvals escalate"
            return r["cutoff"], (f"calibrated: {target}, with probability {1 - r['delta']:g}")
    found = sorted(
        (r["noise"], r["alpha"], r.get("score", "rules"))
        for r in report["results"]
        if "cutoff" in r
    )
    raise ValueError(
        f"{path} has no cutoff for noise={noise!r}, alpha={alpha}, score={score!r}; it has {found}"
    )


def escalation_cutoff(s: Settings) -> tuple[float, str]:
    if s.escalation_calibration is None:
        if s.escalation_score == "learned":
            # The learned score is a probability on its own scale; a hand-set cutoff
            # meant for the rule score says nothing about it.
            raise ValueError("escalation_score=learned needs escalation_calibration")
        return s.escalation_confidence, "hand-set"
    return load_cutoff(
        s.escalation_calibration, s.escalation_alpha, s.escalation_noise, s.escalation_score
    )


def escalation_scorer(s: Settings):
    if s.escalation_score == "rules":
        return None
    from claimsight.agents.escalation_score import DEFAULT_MODEL, LogisticScorer

    return LogisticScorer.load(s.escalation_score_model or DEFAULT_MODEL)
