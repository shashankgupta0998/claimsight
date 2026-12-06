"""The adjuster's side of the API: the review queue, its page, and the feedback it collects.

    GET /review            the queue page (static/review.html)
    GET /review/queue      claims waiting for an adjuster, oldest first
    GET /review/stats      audit error rate against the calibration's alpha, overrides
    GET /review/rings      suspected fraud rings across every claim seen (batch sweep)
    GET /review/feedback   every review as a calibration row (evals/recalibrate.py reads it)

A claim's evidence comes from GET /claims/{id}, and the decision goes to
POST /claims/{id}/review. Audit claims (claimsight/review.py) list no proposal, reasons or
confidence, so the adjuster decides blind.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from claimsight.config import Settings
from claimsight.review import ReviewStore, stats

PAGE = Path(__file__).with_name("static") / "review.html"


def router(store: ReviewStore, s: Settings, guarded: list, ring_graph=None) -> APIRouter:
    r = APIRouter()

    @r.get("/review", response_class=HTMLResponse, include_in_schema=False)
    async def page() -> str:
        return PAGE.read_text()

    @r.get("/review/queue", dependencies=guarded)
    async def queue() -> list[dict]:
        return store.pending()

    @r.get("/review/stats", dependencies=guarded)
    async def review_stats() -> dict:
        return stats(store.feedback(), len(store.pending()), alpha=s.escalation_alpha) | {
            "audit_rate": s.audit_rate
        }

    @r.get("/review/rings", dependencies=guarded)
    async def rings() -> dict:
        """Investigator's sweep: suspected rings among every claim this process has seen."""
        if ring_graph is None:
            return {"enabled": False, "claims": 0, "rings": []}
        return {"enabled": True, "claims": len(ring_graph), "rings": ring_graph.sweep()}

    @r.get("/review/feedback", dependencies=guarded)
    async def feedback() -> list[dict]:
        return store.feedback()

    return r
