"""Typed contracts shared by the agents, the API and the eval harness."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, computed_field


class LossType(StrEnum):
    HAIL = "hail"
    FLOOD = "flood"
    COLLISION = "collision"
    ANIMAL = "animal"  # contact with a bird or animal: comprehensive, not collision, in PAP forms
    GLASS = "glass"
    THEFT = "theft"
    VANDALISM = "vandalism"


class Location(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    label: str | None = None


class DamageItem(BaseModel):
    part: str
    damage_type: str
    severity: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    photo_id: str | None = None
    box: tuple[float, float, float, float] | None = None


class Photo(BaseModel):
    photo_id: str
    uri: str | None = None
    exif_taken_at: datetime | None = None
    exif_lat: float | None = None
    exif_lon: float | None = None
    phash: str | None = Field(default=None, description="64-bit perceptual hash as 16 hex chars")
    recorded_detections: list[DamageItem] | None = Field(
        default=None,
        description="Replay cassette: detector output recorded once, reused in offline evals.",
    )


class Parties(BaseModel):
    """Who and what is involved in a claim, beyond the car: the links a fraud ring leaves.

    Every field is an opaque identifier: in production these would be keyed hashes of the
    real values (so the ring graph can match them without storing them), here synthetic.
    All optional: claims without them skip the ring check.
    """

    claimant_id: str | None = None
    phone: str | None = None
    email: str | None = None
    address: str | None = None
    bank_account: str | None = None
    plate: str | None = None  # the claimant's own plate
    other_plate: str | None = None  # the other vehicle in a collision
    repair_shop: str | None = None
    tow_company: str | None = None


class ClaimInput(BaseModel):
    claim_id: str
    policy_id: str
    loss_type: LossType
    loss_date: date
    location: Location
    vin: str | None = None
    reported_vehicle: str | None = Field(default=None, examples=["2021 Toyota Camry"])
    statement: str = ""
    voice_note_uri: str | None = None
    photos: list[Photo] = Field(default_factory=list)
    parties: Parties | None = None


class Citation(BaseModel):
    doc_id: str
    clause_id: str
    page: int | None = None
    snippet: str


class QuoteCheck(BaseModel):
    clause_id: str
    quote: str
    valid: bool
    problem: str | None = None


class CoverageReview(BaseModel):
    """What the LLM coverage reviewer said, and whether its quotes held up."""

    reviewer: str
    verdict: str  # covered | excluded | unclear
    explanation: str
    quotes: list[QuoteCheck] = Field(default_factory=list)
    applied: bool = False  # did the review change the finding?
    route: str | None = None  # "cheap" or "strong" when routed
    cost_usd: float = 0.0  # every model call it took, at list prices


class CoverageFinding(BaseModel):
    applies: bool | None
    coverage_part: str | None = None
    deductible: float | None = None
    citations: list[Citation] = Field(default_factory=list)
    rationale: str
    review: CoverageReview | None = None


class SignalStatus(StrEnum):
    PASS = "pass"
    FLAG = "flag"
    UNKNOWN = "unknown"


class VerificationSignal(BaseModel):
    check: str
    status: SignalStatus
    detail: str
    evidence: dict = Field(default_factory=dict)


class CostEstimate(BaseModel):
    low: float
    high: float
    currency: str = "USD"
    line_items: list[dict] = Field(default_factory=list)


class Decision(StrEnum):
    APPROVE = "approve"
    DENY = "deny"
    ESCALATE = "escalate"


class FollowUpQuestion(BaseModel):
    """One thing the claimant is asked for (agents/followup.py)."""

    gap: str  # vin | original_photos | impact_side | clearer_photos | damage_photos | ...
    ask: str  # what the claimant reads
    expects: str  # vin | photos | text
    photo_ids: list[str] = Field(default_factory=list)  # photos to retake, if any
    replaces: bool = False  # the answer replaces the claim's value instead of adding to it


class FollowUpAnswer(BaseModel):
    """The claimant's reply. Only what was asked for is used; the rest is ignored."""

    vin: str | None = None
    photos: list[Photo] = Field(default_factory=list)  # same photo_id replaces a photo
    text: str | None = None
    declined: bool = False  # no answer (or the reply window closed): to an adjuster


class FollowUpRound(BaseModel):
    round: int
    questions: list[FollowUpQuestion]
    answer: FollowUpAnswer
    used: list[str] = Field(default_factory=list)  # gaps the answer filled
    ignored: list[str] = Field(default_factory=list)  # fields sent but not asked for
    confidence_before: float | None = None


class DecisionPacket(BaseModel):
    claim_id: str
    decision: Decision
    decided_by: str = "system"
    confidence: float
    damage: list[DamageItem]
    coverage: CoverageFinding
    signals: list[VerificationSignal]
    estimate: CostEstimate
    reasons: list[str]
    model_versions: dict[str, str] = Field(default_factory=dict)
    # What the system decided before any adjuster (differs from `decision` after a review).
    system_decision: Decision | None = None
    # Picked for the blind audit sample (claimsight/review.py): reviewed whatever the
    # system decided, so adjuster labels cover auto-decided claims too.
    audit: bool = False
    # Rounds of questions to the claimant before this decision (agents/followup.py).
    followups: list[FollowUpRound] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fraud_flags(self) -> list[str]:
        return [s.check for s in self.signals if s.status == SignalStatus.FLAG]
