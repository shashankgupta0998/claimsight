"""Running a claim through the graph: what the API (inline) and the queue worker share.

The graph's state is keyed by claim id in the checkpointer, so whoever runs a claim, any
process with the same checkpointer can read its status or record the adjuster's review.
"""

from __future__ import annotations

from typing import Literal

from langgraph.types import Command
from pydantic import BaseModel

from claimsight import tracing
from claimsight.review import MemoryReviewStore, ReviewStore, feedback_row, queue_item
from claimsight.schemas import ClaimInput, Decision, DecisionPacket, FollowUpAnswer


class ClaimStatus(BaseModel):
    claim_id: str
    status: Literal[
        "queued", "processing", "failed", "awaiting_claimant", "awaiting_review", "decided"
    ]
    packet: DecisionPacket | None = None
    review_request: dict | None = None
    # Questions waiting for the claimant (agents/followup.py).
    followup_request: dict | None = None
    # What an adjuster needs to decide a claim waiting for review: the claim and every
    # agent's output. Not the system's decision or reasons; those are in review_request,
    # and left out of it for blind audit claims.
    evidence: dict | None = None
    error: str | None = None


class ReviewInput(BaseModel):
    decision: Decision
    reviewer: str
    note: str | None = None
    # Should a human have looked at this claim at all? Required for audit claims: it's the
    # label that says whether auto-deciding it would have been an error.
    needs_review: bool | None = None
    reason: str | None = None  # short code for an override, e.g. "missed_damage"


class ReviewRefused(ValueError):
    pass


class ClaimService:
    def __init__(
        self,
        graph,
        mode: str,
        store: ReviewStore | None = None,
        cutoff: float | None = None,
        score: str = "rules",
    ):
        self.graph, self.mode = graph, mode
        self.store = store if store is not None else MemoryReviewStore()
        self.cutoff, self.score = cutoff, score

    @staticmethod
    def config(claim_id: str) -> dict:
        return {"configurable": {"thread_id": claim_id}}

    def status(self, claim_id: str) -> ClaimStatus | None:
        """Where the graph got to, or None if it never started on this claim."""
        snap = self.graph.get_state(self.config(claim_id))
        if not snap.values:
            return None
        if snap.next == ("claimant_followup",):
            pending = [i.value for t in snap.tasks for i in t.interrupts]
            return ClaimStatus(
                claim_id=claim_id,
                status="awaiting_claimant",
                followup_request=pending[0] if pending else None,
            )
        if snap.next == ("human_review",):
            pending = [i.value for t in snap.tasks for i in t.interrupts]
            return ClaimStatus(
                claim_id=claim_id,
                status="awaiting_review",
                review_request=pending[0] if pending else None,
                evidence=evidence(snap.values),
            )
        if snap.next:  # a run that stopped partway (a node raised)
            return ClaimStatus(claim_id=claim_id, status="processing")
        return ClaimStatus(claim_id=claim_id, status="decided", packet=snap.values.get("packet"))

    def run(self, claim: ClaimInput) -> ClaimStatus:
        """Run a claim to a decision or to the adjuster. Safe to call again after a failure:
        a run that stopped partway continues from its last checkpoint instead of restarting.
        """
        config = self.config(claim.claim_id)
        snap = self.graph.get_state(config)
        if snap.values and (not snap.next or snap.next in PAUSED):
            return self.status(claim.claim_id)  # already done: a retry after the run finished
        with tracing.claim_trace(claim.claim_id, claim.loss_type.value, self.mode, ["api"]):
            self.graph.invoke(None if snap.values else {"claim": claim}, config)
            result = self.status(claim.claim_id)
            self._after(result)
        tracing.flush()
        return result

    def _after(self, result: ClaimStatus) -> None:
        if result.packet is not None:
            tracing.score_claim(result.packet)
        elif result.status == "awaiting_review":
            tracing.score("decision", "awaiting_review")
            self.enqueue_review(result.claim_id)
        else:
            tracing.score("decision", result.status)

    def answer_followup(self, claim_id: str, answer: FollowUpAnswer) -> ClaimStatus:
        """The claimant's reply (or `declined` when the reply window closes). The claim runs
        again on the fuller evidence: decided, another question, or on to an adjuster."""
        claim = self.graph.get_state(self.config(claim_id)).values["claim"]
        with tracing.claim_trace(claim_id, claim.loss_type.value, self.mode, ["api", "followup"]):
            self.graph.invoke(Command(resume=answer.model_dump(mode="json")), self.config(claim_id))
            result = self.status(claim_id)
            self._after(result)
        tracing.flush()
        return result

    def enqueue_review(self, claim_id: str) -> None:
        snap = self.graph.get_state(self.config(claim_id))
        pending = [i.value for t in snap.tasks for i in t.interrupts]
        self.store.add_pending(queue_item(snap.values, pending[0] if pending else {}))

    def resume(self, claim_id: str, body: ReviewInput) -> ClaimStatus:
        values = self.graph.get_state(self.config(claim_id)).values
        claim = values["claim"]
        if values.get("audit") and body.needs_review is None:
            raise ReviewRefused(
                "This claim is in the audit sample: say whether it needed a human (needs_review)."
            )
        answer = body.model_dump(mode="json")
        with tracing.claim_trace(claim_id, claim.loss_type.value, self.mode, ["api", "review"]):
            self.graph.invoke(Command(resume=answer), self.config(claim_id))
            result = self.status(claim_id)
            tracing.score_claim(result.packet)
            tracing.score("reviewed_by_adjuster", True)
        tracing.flush()
        self.store.record(feedback_row(values, answer, self.cutoff, self.score))
        return result


PAUSED = (("human_review",), ("claimant_followup",))


def evidence(values: dict) -> dict:
    keep = ("claim", "statement", "damage", "coverage", "signals", "estimate", "followups")
    return {
        k: (
            v.model_dump(mode="json")
            if hasattr(v, "model_dump")
            else [x.model_dump(mode="json") for x in v]
            if isinstance(v, list)
            else v
        )
        for k, v in values.items()
        if k in keep
    }
