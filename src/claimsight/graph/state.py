from __future__ import annotations

from typing import Annotated, TypedDict

from claimsight.schemas import (
    ClaimInput,
    CostEstimate,
    CoverageFinding,
    DamageItem,
    Decision,
    DecisionPacket,
    FollowUpQuestion,
    FollowUpRound,
    VerificationSignal,
)


def add_signals(left, right):
    """Concatenate, as operator.add did; None clears them (a re-run after a follow-up)."""
    if right is None:
        return []
    return (left or []) + right


class ClaimState(TypedDict, total=False):
    claim: ClaimInput
    statement: str
    transcribed: bool
    damage: list[DamageItem]
    coverage: CoverageFinding
    retrieved_clause_ids: list[str]
    # Verification and the critic both add signals; the reducer concatenates them.
    signals: Annotated[list[VerificationSignal], add_signals]
    estimate: CostEstimate
    confidence: float
    decision: Decision
    reasons: list[str]
    decided_by: str
    system_decision: Decision  # the critic's decision, kept after an adjuster's review
    proposed: Decision  # the critic's decision before the confidence cutoff
    features: dict[str, float]
    audit: bool  # in the blind audit sample: goes to review whatever was decided
    review: dict  # the adjuster's answer
    # Claimant follow-up (agents/followup.py): the questions the critic's result raised,
    # every round asked so far, and the claimant's words added to the statement.
    followup_questions: list[FollowUpQuestion]
    followups: list[FollowUpRound]
    addendum: str
    followup_declined: bool
    packet: DecisionPacket
