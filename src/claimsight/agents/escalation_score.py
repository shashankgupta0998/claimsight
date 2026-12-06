"""Learned confidence for the critic: the probability an auto-approval is right.

The critic's rule score (mean detector confidence minus penalties) ranks errors poorly
once the detector gets noisy. One confident false positive lifts the mean of a
low-evidence claim over the cutoff. A part the detector missed keeps a major loss under
the auto-approval limit and doesn't move the mean at all. Calibration
(evals/calibration.py) can still certify a cutoff on that score, but only by escalating
most claims.

This scorer is a logistic regression over features of the evidence the critic already
has: the spread of detection confidences, not just their mean (how many sit in the
low band, the weakest one), severity, how close the estimate is to the limit, and the
statement/damage zone share. It is trained by `evals/train_escalation_score.py` on
generated claims (a seed the calibration and test sets don't use) and stored as plain
JSON, so scoring needs no ML dependency. Its output is only a ranking for the cutoff.
The cutoff and its error guarantee still come from calibration.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from claimsight.schemas import (
    CostEstimate,
    DamageItem,
    LossType,
    SignalStatus,
    VerificationSignal,
)

DEFAULT_MODEL = Path(__file__).with_name("escalation_score.json")
ZONES = {
    **dict.fromkeys(("bumper_front", "hood", "headlamp", "grille", "fender"), "front"),
    **dict.fromkeys(("bumper_rear", "trunk", "taillamp", "rear_windshield"), "rear"),
    **dict.fromkeys(("door", "mirror", "quarter_panel"), "side"),
}
LOW_BAND = 0.6
HIGH_BAND = 0.8


def features(
    loss_type: LossType | str,
    n_photos: int,
    damage: list[DamageItem],
    signals: list[VerificationSignal],
    estimate: CostEstimate,
    auto_approve_limit_usd: float,
) -> dict[str, float]:
    conf = sorted(d.confidence for d in damage)
    sev = [d.severity for d in damage]
    n = len(conf)
    consistency = next((s for s in signals if s.check == "statement_consistency"), None)
    share = (consistency.evidence or {}).get("stated_zone_share") if consistency else None
    ratio = estimate.high / auto_approve_limit_usd if auto_approve_limit_usd else 0.0
    loss = LossType(loss_type).value
    f = {
        "n_items": math.log1p(n),
        "no_damage": float(n == 0),
        "conf_mean": sum(conf) / n if n else 0.0,
        "conf_min": conf[0] if n else 0.0,
        "conf_median": conf[n // 2] if n else 0.0,
        "conf_max": conf[-1] if n else 0.0,
        "low_share": sum(c < LOW_BAND for c in conf) / n if n else 1.0,
        "high_count": math.log1p(sum(c >= HIGH_BAND for c in conf)),
        "sev_mean": sum(sev) / n if n else 0.0,
        "sev_max": max(sev) if n else 0.0,
        "estimate_ratio": ratio,
        "near_limit": max(0.0, ratio - 0.5),
        "items_per_photo": n / n_photos if n_photos else 0.0,
        "n_zones": float(len({ZONES[d.part] for d in damage if d.part in ZONES})),
        "zone_share": share if share is not None else 1.0,
        "zone_unknown": float(share is None),
        "unknown_signals": float(sum(s.status == SignalStatus.UNKNOWN for s in signals)),
    }
    for lt in LossType:
        f[f"loss_{lt.value}"] = float(loss == lt.value)
    return f


@dataclass
class LogisticScorer:
    names: list[str]
    weights: list[float]
    bias: float
    mean: list[float]
    scale: list[float]
    meta: dict

    name = "escalation-score-logreg"

    def score(self, feats: dict[str, float]) -> float:
        z = self.bias
        for name, w, mu, sd in zip(self.names, self.weights, self.mean, self.scale, strict=True):
            z += w * (feats.get(name, 0.0) - mu) / sd
        return round(1 / (1 + math.exp(-max(-30.0, min(30.0, z)))), 4)

    def to_json(self) -> dict:
        return {
            "names": self.names,
            "weights": self.weights,
            "bias": self.bias,
            "mean": self.mean,
            "scale": self.scale,
            "meta": self.meta,
        }

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL) -> LogisticScorer:
        d = json.loads(Path(path).read_text())
        return cls(d["names"], d["weights"], d["bias"], d["mean"], d["scale"], d.get("meta", {}))


def fit_logistic(
    rows: list[dict[str, float]], labels: list[int], l2: float = 1.0, iters: int = 25
) -> LogisticScorer:
    """L2-regularised logistic regression by Newton's method (IRLS), in pure Python.

    Features are standardised first. About 20 features and a few thousand rows converge
    in under 10 Newton steps; no numpy or sklearn needed.
    """
    names = sorted(rows[0])
    n, k = len(rows), len(names)
    mean = [sum(r[c] for r in rows) / n for c in names]
    scale = []
    for j, c in enumerate(names):
        var = sum((r[c] - mean[j]) ** 2 for r in rows) / n
        scale.append(math.sqrt(var) if var > 1e-12 else 1.0)
    X = [[1.0] + [(r[c] - mean[j]) / scale[j] for j, c in enumerate(names)] for r in rows]
    beta = [0.0] * (k + 1)
    for _ in range(iters):
        grad = [0.0] * (k + 1)
        hess = [[0.0] * (k + 1) for _ in range(k + 1)]
        for x, y in zip(X, labels, strict=True):
            z = sum(b * v for b, v in zip(beta, x, strict=True))
            p = 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))
            w = p * (1 - p)
            for a in range(k + 1):
                grad[a] += (p - y) * x[a]
                wa = w * x[a]
                row = hess[a]
                for b in range(a, k + 1):
                    row[b] += wa * x[b]
        for a in range(k + 1):
            for b in range(a):
                hess[a][b] = hess[b][a]
            if a:  # don't shrink the intercept
                grad[a] += l2 * beta[a]
                hess[a][a] += l2
        step = _solve(hess, grad)
        beta = [b - s for b, s in zip(beta, step, strict=True)]
        if max(abs(s) for s in step) < 1e-6:
            break
    return LogisticScorer(
        names,
        [round(b, 6) for b in beta[1:]],
        round(beta[0], 6),
        [round(m, 6) for m in mean],
        [round(s, 6) for s in scale],
        {},
    )


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x
