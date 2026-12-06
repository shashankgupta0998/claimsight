"""Claimant follow-up: ask the claimant for what's missing instead of handing the gap to an
adjuster.

A claim the critic would approve but whose confidence is under the cutoff often lacks
something the claimant can simply send: a VIN, photos with their EXIF intact, a sentence
saying where the car was hit, a sharper photo of the damage. This agent names those gaps
as specific questions. The graph pauses at `claimant_followup`; the claimant's answer is
merged into the claim and the whole pipeline runs again on the fuller evidence. No answer
(or an answer that doesn't settle it) and the claim goes to an adjuster as before.

The rule that matters: **ask about gaps, never about contradictions.** A FLAG (a VIN that
decodes to another car, photos taken weeks before the loss, a story that doesn't match
the damage) is evidence of fraud; asking the claimant to explain it is asking them to fix
their story, and an honest claimant with a flagged claim is better served by an adjuster.
So the agent only asks when nothing is flagged, coverage is settled, the estimate is under
the auto-approval limit, and the one thing keeping the claim from auto-approval is low
confidence. `ask_on_flags=True` turns the rule off: it exists so evals/followup_sim.py can
measure what it prevents.

New evidence is checked like the first: photos sent in answer go through EXIF, duplicate
and ring checks, a VIN through the decoder. Answers can only add to the claim (or replace
the photos the agent asked to have retaken); fields nobody asked for are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

from claimsight.schemas import (
    ClaimInput,
    DamageItem,
    Decision,
    FollowUpAnswer,
    FollowUpQuestion,
    FollowUpRound,
    LossType,
    SignalStatus,
    VerificationSignal,
)

UNCLEAR_PHOTO = 0.65  # a photo whose best detection is under this is worth retaking


def _by_check(signals: list[VerificationSignal]) -> dict[str, VerificationSignal]:
    return {s.check: s for s in signals}


@dataclass
class FollowUpAgent:
    max_rounds: int = 1
    unclear_photo: float = UNCLEAR_PHOTO
    ask_on_flags: bool = False  # evaluation baseline only: see the module docstring
    # Evidence an approval can't do without: missing it, ask even when confidence clears
    # the cutoff. Without this, stripping EXIF or leaving out the VIN hides the evidence a
    # check would flag, at the price of a 0.05 confidence penalty.
    required: tuple[str, ...] = ("vin", "original_photos")

    name = "followup-rules-v1"

    def plan(
        self,
        claim: ClaimInput,
        decision: Decision,
        proposed: Decision | None,
        signals: list[VerificationSignal],
        damage: list[DamageItem],
        rounds: int = 0,
    ) -> list[FollowUpQuestion]:
        decision = Decision(decision)
        if rounds >= self.max_rounds or decision == Decision.DENY:
            return []
        flagged = [s for s in signals if s.status == SignalStatus.FLAG]
        if flagged and not self.ask_on_flags:
            return []
        if decision == Decision.APPROVE:
            return [q for q in self._gaps(claim, signals, damage, set()) if q.gap in self.required]
        # Escalated with nothing flagged and an approval proposed: the cutoff did it. Any
        # other escalation (coverage unclear, estimate over the limit) isn't the claimant's
        # to fix.
        if not flagged and proposed != Decision.APPROVE:
            return []
        qs: list[FollowUpQuestion] = []
        if self.ask_on_flags:
            qs += self._about_flags(claim, flagged)
        return qs + self._gaps(claim, signals, damage, {q.gap for q in qs})

    def _gaps(self, claim, signals, damage, asked: set[str]) -> list[FollowUpQuestion]:
        by = _by_check(signals)
        qs: list[FollowUpQuestion] = []
        vin = by.get("vin_decode")
        if vin and vin.status == SignalStatus.UNKNOWN and not claim.vin and "vin" not in asked:
            qs.append(
                FollowUpQuestion(
                    gap="vin",
                    expects="vin",
                    ask="We couldn't find your car's VIN on the claim. Please send the "
                    "17-character VIN: it's on your registration card, your insurance card, "
                    "or the dashboard at the bottom of the windshield on the driver's side.",
                )
            )
        exif = by.get("exif_consistency")
        if (
            exif
            and exif.status == SignalStatus.UNKNOWN
            and claim.photos
            and not asked & {"new_photos"}
        ):
            qs.append(
                FollowUpQuestion(
                    gap="original_photos",
                    expects="photos",
                    photo_ids=[p.photo_id for p in claim.photos],
                    replaces=True,
                    ask="Your photos arrived without the date and place they were taken "
                    "(screenshots and messaging apps remove it). Please upload the original "
                    "photos from your phone's camera roll.",
                )
            )
        consistency = by.get("statement_consistency")
        if (
            claim.loss_type == LossType.COLLISION
            and consistency
            and consistency.status == SignalStatus.UNKNOWN
            and not consistency.evidence.get("stated_zone")
            and "impact_side" not in asked
        ):
            qs.append(
                FollowUpQuestion(
                    gap="impact_side",
                    expects="text",
                    ask="Which part of your car was hit: the front, the back, or a side? "
                    "One sentence on what happened is enough, for example 'a van backed "
                    "into my rear bumper in a parking lot'.",
                )
            )
        qs += self._photos(claim, damage, asked | {q.gap for q in qs})
        return qs

    def _photos(self, claim: ClaimInput, damage: list[DamageItem], asked: set[str]):
        if "original_photos" in asked or "new_photos" in asked:
            return []  # one photo request at a time
        if not claim.photos or not damage:
            return [
                FollowUpQuestion(
                    gap="damage_photos",
                    expects="photos",
                    ask="We couldn't see the damage in your photos. Please send two or three "
                    "close-up photos of the damaged area in daylight, plus one of the whole "
                    "car from a few steps back.",
                )
            ]
        best: dict[str, float] = {p.photo_id: 0.0 for p in claim.photos}
        parts: dict[str, set[str]] = {p.photo_id: set() for p in claim.photos}
        for d in damage:
            if d.photo_id in best:
                best[d.photo_id] = max(best[d.photo_id], d.confidence)
                parts[d.photo_id].add(d.part.replace("_", " "))
        unclear = [pid for pid, c in best.items() if c < self.unclear_photo]
        if not unclear:
            return []
        named = sorted({x for pid in unclear for x in parts[pid]})
        what = f" of the {', '.join(named)}" if named else ""
        return [
            FollowUpQuestion(
                gap="clearer_photos",
                expects="photos",
                photo_ids=unclear,
                replaces=True,
                ask=f"Our damage check couldn't see the damage clearly in photo"
                f"{'s' if len(unclear) > 1 else ''} {', '.join(unclear)}. Please retake "
                f"{'them' if len(unclear) > 1 else 'it'}{what} closer up, in daylight, "
                "with the damage filling most of the frame.",
            )
        ]

    def _about_flags(self, claim: ClaimInput, flagged: list[VerificationSignal]):
        """The naive version: ask the claimant to explain what's flagged."""
        qs = []
        for s in flagged:
            if s.check == "statement_consistency":
                qs.append(
                    FollowUpQuestion(
                        gap="impact_side",
                        expects="text",
                        replaces=True,
                        ask="Your description doesn't match the damage in the photos. Please "
                        "describe again where your car was hit.",
                    )
                )
            elif s.check in ("duplicate_photos", "exif_consistency"):
                qs.append(
                    FollowUpQuestion(
                        gap="new_photos",
                        expects="photos",
                        photo_ids=[p.photo_id for p in claim.photos],
                        replaces=True,
                        ask="We couldn't verify your photos. Please send new photos of the damage.",
                    )
                )
            elif s.check == "vin_decode":
                qs.append(
                    FollowUpQuestion(
                        gap="vin",
                        expects="vin",
                        replaces=True,
                        ask="The VIN doesn't match the car you described. Please check it.",
                    )
                )
            else:
                qs.append(
                    FollowUpQuestion(
                        gap=s.check,
                        expects="text",
                        ask=f"Please explain: {s.detail}",
                    )
                )
        return qs


def merge(
    claim: ClaimInput,
    addendum: str,
    questions: list[FollowUpQuestion],
    answer: FollowUpAnswer,
    round_no: int,
    confidence: float | None = None,
) -> tuple[ClaimInput, str, FollowUpRound]:
    """The claim with the answer folded in, the statement addendum, and the round's record.

    Only fields a question asked for are used. Photos with a photo_id the claim already has
    replace that photo, but only the ones a question asked to have retaken; others are added.
    """
    wants = {q.expects for q in questions}
    replace_ids = {pid for q in questions if q.replaces for pid in q.photo_ids}
    used, ignored = [], []
    update: dict = {}

    if answer.vin:
        if "vin" in wants:
            update["vin"] = answer.vin.strip().upper()
            used.append("vin")
        else:
            ignored.append("vin")
    if answer.photos:
        if "photos" in wants:
            photos = list(claim.photos)
            index = {p.photo_id: i for i, p in enumerate(photos)}
            for p in answer.photos:
                if p.photo_id in index and p.photo_id in replace_ids:
                    photos[index[p.photo_id]] = p
                elif p.photo_id in index:  # same id, not asked to retake: keep both
                    photos.append(p.model_copy(update={"photo_id": f"{p.photo_id}-f{round_no}"}))
                else:
                    photos.append(p)
            update["photos"] = photos
            used += [q.gap for q in questions if q.expects == "photos"]
        else:
            ignored.append("photos")
    if answer.text and answer.text.strip():
        if "text" in wants:
            text = answer.text.strip()
            if any(q.replaces for q in questions if q.expects == "text"):
                update["statement"] = text  # naive mode: the claimant rewrites the story
                addendum = ""
            else:
                addendum = f"{addendum} {text}".strip()
            used += [q.gap for q in questions if q.expects == "text"]
        else:
            ignored.append("text")
    record = FollowUpRound(
        round=round_no,
        questions=questions,
        answer=answer,
        used=used,
        ignored=ignored,
        confidence_before=confidence,
    )
    return claim.model_copy(update=update), addendum, record
