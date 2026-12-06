"""The claims graph.

    intake ─┬─ vision ── estimator ─┐
            ├─ coverage ────────────┼─ critic ─┬─ finalize
            └─ verification ────────┘          ├─ human_review ─ finalize
                                               └─ claimant_followup ─┬─ intake (answered)
                                                                     └─ human_review

Vision, coverage and verification run in parallel. The critic waits for all three.
With `hitl=True` and a checkpointer, escalated claims pause at `human_review` until an
adjuster resumes the thread with `Command(resume={"decision": ..., "reviewer": ...})`.
A claim held back only by low confidence, with gaps the claimant can fill, first pauses
at `claimant_followup` (agents/followup.py); the answer is merged into the claim and the
pipeline runs again from intake. Declined, or still escalated after the last round, it
goes to `human_review`.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from claimsight import tracing
from claimsight.agents import CoverageAgent, Critic, Estimator, VerificationAgent, VisionAgent
from claimsight.agents.followup import FollowUpAgent, merge
from claimsight.calibration import escalation_cutoff, escalation_scorer
from claimsight.deps import Deps
from claimsight.graph.state import ClaimState
from claimsight.review import audit_selected
from claimsight.schemas import Decision, DecisionPacket, FollowUpAnswer, FollowUpRound


def build_graph(
    deps: Deps,
    *,
    checkpointer=None,
    hitl: bool = False,
    followup: FollowUpAgent | None = None,
):
    s = deps.settings
    if followup is None and s.followup == "on":
        followup = FollowUpAgent(max_rounds=s.followup_max_rounds)
    vision = VisionAgent(deps.detector, min_confidence=s.min_detection_confidence)
    coverage = CoverageAgent(
        deps.retriever,
        deps.policies,
        reviewer=deps.coverage_reviewer,
        screening=deps.screening,
        review_layout=s.coverage_review_layout,
    )
    verification = VerificationAgent(
        deps.vin_decoder,
        deps.weather,
        deps.photo_index,
        hail_radius_km=s.hail_radius_km,
        flood_min_precip_mm=s.flood_min_precip_mm,
        max_photo_distance_km=s.max_photo_distance_km,
        duplicate_max_hamming=s.duplicate_max_hamming,
        photo_embedder=deps.photo_embedder,
        embedding_index=deps.embedding_index,
        duplicate_min_cosine=s.duplicate_min_cosine,
        ring_graph=deps.ring_graph,
    )
    estimator = Estimator()
    cutoff, cutoff_source = escalation_cutoff(s)
    critic = Critic(
        cutoff,
        s.auto_approve_limit_usd,
        impact=deps.impact_classifier,
        photo_checker=deps.photo_checker,
        cutoff_source=cutoff_source,
        scorer=escalation_scorer(s),
    )
    versions = {**deps.model_versions(), "estimator": estimator.name}

    def intake_node(state: ClaimState) -> dict:
        claim = state["claim"]
        # The voice note is the primary evidence when we can hear it. Without a
        # transcriber (replay mode) the recorded transcript on the claim stands in for it.
        if claim.voice_note_uri and deps.transcriber:
            statement, transcribed = deps.transcriber.transcribe(claim.voice_note_uri), True
        else:
            statement, transcribed = claim.statement, False
        # What the claimant added in answer to a follow-up question.
        if state.get("addendum"):
            statement = f"{statement}\n\nClaimant follow-up: {state['addendum']}".strip()
        return {"statement": statement, "transcribed": transcribed}

    def vision_node(state: ClaimState) -> dict:
        return {"damage": vision.run(state["claim"])}

    def coverage_node(state: ClaimState) -> dict:
        finding, retrieved = coverage.run(state["claim"], state["statement"])
        return {"coverage": finding, "retrieved_clause_ids": retrieved}

    def verification_node(state: ClaimState) -> dict:
        return {"signals": verification.run(state["claim"])}

    def estimator_node(state: ClaimState) -> dict:
        return {"estimate": estimator.run(state["damage"])}

    def critic_node(state: ClaimState) -> dict:
        result = critic.run(
            state["claim"],
            state["statement"],
            state["damage"],
            state["coverage"],
            state.get("signals", []),
            state["estimate"],
        )
        rounds = state.get("followups", [])
        questions = []
        if hitl and followup is not None and not state.get("followup_declined"):
            questions = followup.plan(
                state["claim"],
                result.decision,
                result.proposed,
                [*state.get("signals", []), *result.new_signals],
                state["damage"],
                rounds=len(rounds),
            )
        reasons = list(result.reasons)
        for r in rounds:
            gaps = ", ".join(q.gap for q in r.questions)
            got = ", ".join(r.used) or "nothing usable"
            reasons.append(f"Follow-up {r.round}: asked the claimant for {gaps}; got {got}.")
        return {
            "signals": result.new_signals,
            "confidence": result.confidence,
            "decision": result.decision,
            "system_decision": result.decision,
            "proposed": result.proposed,
            "features": result.features,
            "audit": audit_selected(state["claim"].claim_id, s.audit_rate),
            "reasons": reasons,
            "decided_by": "system",
            "followup_questions": questions,
        }

    def route(state: ClaimState) -> str:
        if state.get("followup_questions"):
            return "claimant_followup"
        if Decision(state["decision"]) == Decision.ESCALATE:
            return "human_review"
        # An audit claim the system would auto-decide goes to an adjuster too, but only
        # where one can answer; offline evals keep the system's decision.
        return "human_review" if hitl and state.get("audit") else "finalize"

    def human_review_node(state: ClaimState) -> dict:
        if not hitl:
            return {}  # offline/eval mode: leave the claim escalated
        if state.get("audit"):
            # Blind: the adjuster sees the evidence, not what the system made of it.
            request = {"claim_id": state["claim"].claim_id, "audit": True}
        else:
            request = {
                "claim_id": state["claim"].claim_id,
                "audit": False,
                "proposed_decision": Decision(state["decision"]).value,
                "confidence": state["confidence"],
                "reasons": state["reasons"],
            }
        answer = interrupt(request)
        decision = Decision(answer["decision"])
        reviewer = answer.get("reviewer", "adjuster")
        note = answer.get("note")
        reasons = [*state["reasons"], f"Adjuster {reviewer} decided: {decision.value}"]
        if state.get("audit"):
            reasons.append("Picked for the blind audit sample.")
        if note:
            reasons.append(f"Adjuster note: {note}")
        return {"decision": decision, "decided_by": reviewer, "reasons": reasons, "review": answer}

    def followup_node(state: ClaimState) -> dict:
        questions = state["followup_questions"]
        rounds = state.get("followups", [])
        answer = FollowUpAnswer.model_validate(
            interrupt(
                {
                    "claim_id": state["claim"].claim_id,
                    "kind": "claimant_followup",
                    "round": len(rounds) + 1,
                    "questions": [q.model_dump(mode="json") for q in questions],
                }
            )
        )
        if answer.declined:
            record = FollowUpRound(round=len(rounds) + 1, questions=questions, answer=answer)
            return {
                "followup_declined": True,
                "followup_questions": [],
                "followups": [*rounds, record],
                "reasons": [
                    *state["reasons"],
                    "The claimant didn't answer the follow-up, so an adjuster decides.",
                ],
            }
        claim, addendum, record = merge(
            state["claim"],
            state.get("addendum", ""),
            questions,
            answer,
            len(rounds) + 1,
            state.get("confidence"),
        )
        # Run everything again on the fuller claim: signals start over.
        return {
            "claim": claim,
            "addendum": addendum,
            "followups": [*rounds, record],
            "followup_questions": [],
            "signals": None,
        }

    def after_followup(state: ClaimState) -> str:
        return "human_review" if state.get("followup_declined") else "intake"

    def finalize_node(state: ClaimState) -> dict:
        packet = DecisionPacket(
            claim_id=state["claim"].claim_id,
            decision=Decision(state["decision"]),
            decided_by=state.get("decided_by", "system"),
            confidence=state["confidence"],
            damage=state["damage"],
            coverage=state["coverage"],
            signals=state.get("signals", []),
            estimate=state["estimate"],
            reasons=state["reasons"],
            model_versions=versions,
            system_decision=state.get("system_decision"),
            audit=bool(state.get("audit")),
            followups=state.get("followups", []),
        )
        return {"packet": packet}

    g = StateGraph(ClaimState)
    # Each node runs in a Langfuse span when tracing is on. Not human_review: it pauses the
    # graph by raising, which would end its span as an error.
    for name, node in [
        ("intake", intake_node),
        ("vision", vision_node),
        ("coverage", coverage_node),
        ("verification", verification_node),
        ("estimator", estimator_node),
        ("critic", critic_node),
        ("finalize", finalize_node),
    ]:
        g.add_node(name, tracing.span(name)(node))
    g.add_node("human_review", human_review_node)
    g.add_node("claimant_followup", followup_node)

    g.add_edge(START, "intake")
    for node in ("vision", "coverage", "verification"):
        g.add_edge("intake", node)
    g.add_edge("vision", "estimator")
    g.add_edge(["estimator", "coverage", "verification"], "critic")
    g.add_conditional_edges(
        "critic",
        route,
        {
            "human_review": "human_review",
            "finalize": "finalize",
            "claimant_followup": "claimant_followup",
        },
    )
    g.add_conditional_edges(
        "claimant_followup",
        after_followup,
        {"intake": "intake", "human_review": "human_review"},
    )
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
