"""Critic: cross-check the agents' outputs against each other, then decide or escalate.

The statement-vs-photos checks live here because they need both the transcript and the
photos:

* statement_consistency compares where the claimant says the car was hit
  (agents/impact.py) with where the detector found damage, weighting each damaged part by
  severity x detector confidence so one faint false positive can't make a contradictory
  story look consistent.
* photo_statement (agents/photo_check.py) asks a vision model whether the photos fit the
  statement in kind and severity. Only runs on photos with image files.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from claimsight.agents.escalation_score import ZONES, LogisticScorer, features
from claimsight.agents.impact import ImpactClassifier, RuleImpactClassifier
from claimsight.agents.photo_check import PhotoChecker, run_check
from claimsight.schemas import (
    ClaimInput,
    CostEstimate,
    CoverageFinding,
    DamageItem,
    Decision,
    LossType,
    SignalStatus,
    VerificationSignal,
)

PART_ZONES = ZONES
MIN_SEVERITY = 0.1  # a detected part always carries some weight


def statement_zone(statement: str) -> str | None:
    """Rule-only reading of the impact side. Kept as a helper for tests and notebooks."""
    return RuleImpactClassifier().classify(statement)


def damage_zone_weights(damage: list[DamageItem]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for d in damage:
        zone = PART_ZONES.get(d.part)
        if zone:
            weights[zone] = weights.get(zone, 0.0) + d.confidence * max(d.severity, MIN_SEVERITY)
    return weights


@dataclass
class CriticResult:
    decision: Decision
    confidence: float
    reasons: list[str]
    new_signals: list[VerificationSignal] = field(default_factory=list)
    # The decision before the confidence cutoff (approve stays approve), and the learned
    # score's features. Both go into adjuster feedback, so it can be recalibrated on.
    proposed: Decision | None = None
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class Critic:
    escalation_confidence: float = 0.6
    auto_approve_limit_usd: float = 5000.0
    impact: ImpactClassifier = field(default_factory=RuleImpactClassifier)
    # The stated impact zone must carry at least this share of the zoned damage weight.
    min_zone_share: float = 0.25
    photo_checker: PhotoChecker | None = None
    # Where escalation_confidence came from, quoted in the escalation reason.
    cutoff_source: str = "hand-set"
    # Learned confidence (agents/escalation_score.py) in place of the rule score.
    scorer: LogisticScorer | None = None

    def consistency(self, claim: ClaimInput, statement: str, damage: list[DamageItem]):
        if claim.loss_type != LossType.COLLISION:
            return None
        said = self.impact.classify(statement)
        weights = damage_zone_weights(damage)
        total = sum(weights.values())
        if not said or not total:
            return VerificationSignal(
                check="statement_consistency",
                status=SignalStatus.UNKNOWN,
                detail="Statement or photos do not indicate an impact side.",
                evidence={"stated_zone": said, "zone_weights": weights},
            )
        share = weights.get(said, 0.0) / total
        evidence = {
            "stated_zone": said,
            "zone_weights": {k: round(v, 3) for k, v in weights.items()},
            "stated_zone_share": round(share, 3),
            "classifier": self.impact.name,
        }
        if share >= self.min_zone_share:
            return VerificationSignal(
                check="statement_consistency",
                status=SignalStatus.PASS,
                detail=f"Statement describes a {said} impact; {share:.0%} of the damage is {said}.",
                evidence=evidence,
            )
        main = max(weights, key=weights.get)
        return VerificationSignal(
            check="statement_consistency",
            status=SignalStatus.FLAG,
            detail=f"Statement describes a {said} impact, but {share:.0%} of the damage is "
            f"{said} and most of it is {main}.",
            evidence=evidence,
        )

    def run(
        self,
        claim: ClaimInput,
        statement: str,
        damage: list[DamageItem],
        coverage: CoverageFinding,
        signals: list[VerificationSignal],
        estimate: CostEstimate,
    ) -> CriticResult:
        photo = run_check(self.photo_checker, statement, [p.uri for p in claim.photos])
        new = [s for s in [self.consistency(claim, statement, damage), photo] if s is not None]
        all_signals = signals + new
        flags = [s for s in all_signals if s.status == SignalStatus.FLAG]
        unknowns = [s for s in all_signals if s.status == SignalStatus.UNKNOWN]

        confidence = sum(d.confidence for d in damage) / len(damage) if damage else 0.4
        confidence -= 0.25 * len(flags) + 0.05 * len(unknowns)
        if coverage.applies is None:
            confidence -= 0.2
        confidence = round(max(0.0, min(1.0, confidence)), 3)
        feats = features(
            claim.loss_type,
            len(claim.photos),
            damage,
            all_signals,
            estimate,
            self.auto_approve_limit_usd,
        )
        if self.scorer is not None:
            confidence = self.scorer.score(feats)

        reasons = [f"{s.check}: {s.detail}" for s in flags]
        proposed = None  # set only when the cutoff turns an approval into an escalation
        if flags:
            decision = Decision.ESCALATE
        elif coverage.applies is False:
            decision = Decision.DENY
            reasons.append(coverage.rationale)
        elif coverage.applies is None:
            decision = Decision.ESCALATE
            reasons.append(f"Coverage unclear: {coverage.rationale}")
        elif estimate.high > self.auto_approve_limit_usd:
            decision = Decision.ESCALATE
            reasons.append(
                f"Estimate up to ${estimate.high:,.0f} exceeds the "
                f"${self.auto_approve_limit_usd:,.0f} auto-approval limit."
            )
        elif confidence < self.escalation_confidence:
            proposed = Decision.APPROVE
            decision = Decision.ESCALATE
            reasons.append(
                f"Confidence {confidence:.2f} is below {self.escalation_confidence:.2f} "
                f"({self.cutoff_source})."
            )
        else:
            decision = Decision.APPROVE
            reasons.append(coverage.rationale)
        return CriticResult(
            decision=decision,
            confidence=confidence,
            reasons=reasons,
            new_signals=new,
            proposed=proposed or decision,
            features=feats,
        )
