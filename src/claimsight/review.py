"""The adjuster review queue and the feedback it produces.

Every claim that pauses at `human_review` is listed here until an adjuster decides it.
Each decision is kept as a feedback row, in the same shape as a calibration row
(evals/calibration.py): the critic's decision before the cutoff, its confidence, the
learned score's features, and the adjuster's label. So recalibration
(evals/recalibrate.py) can run on real decisions instead of synthetic labels.

**Why escalated claims alone can't recalibrate the cutoff.** The guarantee is about
auto-decided claims, and adjusters only see the ones the system escalated. Their labels
say nothing about the claims above the cutoff, where the errors that matter happen. So a
fixed share of all claims (`CLAIMSIGHT_AUDIT_RATE`) goes to review whatever the system
decided. Selection is by a hash of the claim id, so it's random with respect to the
evidence and reproducible. Audit reviews are blind: the adjuster sees the evidence but not
the system's proposal or reasons, so the label doesn't anchor on it. Recalibration uses
only audit rows, which are a uniform sample of all claims, exactly what Learn-then-Test
needs.

Stores: `memory` (tests, one process) and `postgres` (the `review_queue` and
`review_feedback` tables, created on startup), chosen by `CLAIMSIGHT_CHECKPOINTER`, since
both have to outlive the same restarts.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from typing import Protocol

from claimsight.config import Settings


def audit_selected(claim_id: str, rate: float) -> bool:
    """Deterministic coin flip from the claim id: the same claim is always in or out."""
    if rate <= 0:
        return False
    digest = hashlib.sha256(f"audit:{claim_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


def label(decision: str, needs_review: bool | None) -> str:
    """The calibration label: what the system should have done with the claim.

    An adjuster who says the claim needed a human makes the label `escalate`, whatever
    they then decided, the same meaning the synthetic labels have.
    """
    return "escalate" if needs_review else decision


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ReviewStore(Protocol):
    def add_pending(self, item: dict) -> None: ...
    def pending(self) -> list[dict]: ...
    def record(self, row: dict) -> None: ...
    def feedback(self) -> list[dict]: ...


class MemoryReviewStore:
    def __init__(self) -> None:
        self._pending: dict[str, dict] = {}
        self._feedback: dict[str, dict] = {}

    def add_pending(self, item: dict) -> None:
        self._pending.setdefault(item["claim_id"], item)

    def pending(self) -> list[dict]:
        return sorted(self._pending.values(), key=lambda i: i["waiting_since"])

    def record(self, row: dict) -> None:
        self._pending.pop(row["claim_id"], None)
        self._feedback[row["claim_id"]] = row

    def feedback(self) -> list[dict]:
        return sorted(self._feedback.values(), key=lambda r: r["reviewed_at"])


SCHEMA = """
CREATE TABLE IF NOT EXISTS review_queue (
    claim_id      text PRIMARY KEY,
    item          jsonb NOT NULL,
    waiting_since timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS review_feedback (
    claim_id    text PRIMARY KEY,
    row         jsonb NOT NULL,
    audit       boolean NOT NULL,
    reviewed_at timestamptz NOT NULL
);
"""


class PostgresReviewStore:
    def __init__(self, database_url: str) -> None:
        from psycopg_pool import ConnectionPool

        self.pool = ConnectionPool(
            database_url, min_size=1, max_size=4, kwargs={"autocommit": True}, open=True
        )
        with self.pool.connection() as conn:
            conn.execute(SCHEMA)

    def add_pending(self, item: dict) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                "INSERT INTO review_queue VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (item["claim_id"], json.dumps(item), item["waiting_since"]),
            )

    def pending(self) -> list[dict]:
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT item FROM review_queue ORDER BY waiting_since").fetchall()
        return [r[0] for r in rows]

    def record(self, row: dict) -> None:
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("DELETE FROM review_queue WHERE claim_id = %s", (row["claim_id"],))
            conn.execute(
                "INSERT INTO review_feedback VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (claim_id) DO UPDATE SET row = EXCLUDED.row",
                (row["claim_id"], json.dumps(row), row["audit"], row["reviewed_at"]),
            )

    def feedback(self) -> list[dict]:
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT row FROM review_feedback ORDER BY reviewed_at").fetchall()
        return [r[0] for r in rows]


def make_review_store(s: Settings, database_url: str | None = None) -> ReviewStore:
    if s.checkpointer == "postgres":
        return PostgresReviewStore(database_url or s.database_url)
    return MemoryReviewStore()


# -- what goes in the queue and the feedback ---------------------------------------------


def queue_item(values: dict, request: dict) -> dict:
    """One line of the queue. Audit items hide the system's view (blind review)."""
    claim, packet_flags = (
        values["claim"],
        [s.check for s in values.get("signals", []) if s.status.value == "flag"],
    )
    audit = bool(values.get("audit"))
    item = {
        "claim_id": claim.claim_id,
        "loss_type": claim.loss_type.value,
        "loss_date": claim.loss_date.isoformat(),
        "estimate_high": values["estimate"].high,
        "audit": audit,
        "waiting_since": now(),
    }
    if not audit:
        item |= {
            "proposed_decision": request.get("proposed_decision"),
            "confidence": request.get("confidence"),
            "flags": packet_flags,
            "reasons": request.get("reasons", []),
        }
    return item


def feedback_row(values: dict, answer: dict, cutoff: float, score: str) -> dict:
    """A reviewed claim as a calibration row (see evals/calibration.py's `propose`)."""
    decision = answer["decision"]
    needs = answer.get("needs_review")
    return {
        "claim_id": values["claim"].claim_id,
        "loss_type": values["claim"].loss_type.value,
        "audit": bool(values.get("audit")),
        # Claims paused before these fields existed fall back to the decision they paused on.
        "system_decision": _value(values.get("system_decision", values["decision"])),
        "proposed": _value(values.get("proposed", values["decision"])),
        "confidence": values["confidence"],
        "cutoff": cutoff,
        "score": score,
        "features": values.get("features", {}),
        "adjuster_decision": decision,
        "needs_review": needs,
        "gold": label(decision, needs),
        "reviewer": answer.get("reviewer", "adjuster"),
        "reason": answer.get("reason"),
        "note": answer.get("note"),
        "reviewed_at": now(),
    }


def _value(x) -> str:
    return getattr(x, "value", x)


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """One-sided (1 - delta) upper bound on a binomial rate after k errors in n."""
    if n == 0 or k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if binom_cdf(k, n, mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def clopper_pearson_lower(k: int, n: int, delta: float) -> float:
    """One-sided (1 - delta) lower bound on a binomial rate after k errors in n."""
    if n == 0 or k == 0:
        return 0.0
    lo, hi = 0.0, k / n
    for _ in range(60):
        mid = (lo + hi) / 2
        if 1 - binom_cdf(k - 1, n, mid) < delta:  # P(X >= k) too small: p is higher
            lo = mid
        else:
            hi = mid
    return lo


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space so large n doesn't underflow."""
    if k < 0:
        return 0.0
    if k >= n or p <= 0:
        return 1.0
    if p >= 1:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        for i in range(k + 1)
    ]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def guarantee(upper: float, lower: float, n: int, alpha: float) -> str:
    """Plain words for the audit evidence. Each verdict needs its bound past alpha, so
    a few unlucky audits can't raise the alarm and a few lucky ones can't clear it."""
    if not n:
        return "no audit data yet"
    if upper <= alpha:
        return "holding"
    if lower > alpha:
        return "broken: recalibrate on the audit sample"
    return "not shown yet: too few audit reviews"


def stats(rows: list[dict], pending: int, alpha: float, delta: float = 0.1) -> dict:
    """How the system is doing according to its adjusters.

    The audit error rate is the live check on the calibration's promise: among audit
    claims the system would have auto-decided, how often the adjuster's label disagrees.
    If its upper bound passes alpha, the cutoff no longer holds and it's time to
    recalibrate on the feedback.
    """
    audit = [r for r in rows if r["audit"]]
    auto = [r for r in audit if r["system_decision"] in ("approve", "deny")]
    errors = sum(r["gold"] != r["system_decision"] for r in auto)
    escalated = [r for r in rows if r["system_decision"] == "escalate"]
    upper = clopper_pearson_upper(errors, len(auto), delta)
    lower = clopper_pearson_lower(errors, len(auto), delta)
    return {
        "pending": pending,
        "reviewed": len(rows),
        "audit_reviewed": len(audit),
        "audit_auto_decided": len(auto),
        "audit_errors": errors,
        "audit_error_rate": round(errors / len(auto), 4) if auto else None,
        "audit_error_upper": round(upper, 4) if auto else None,
        "audit_error_lower": round(lower, 4) if auto else None,
        "alpha": alpha,
        "delta": delta,
        "guarantee": guarantee(upper, lower, len(auto), alpha),
        "escalated_reviewed": len(escalated),
        # Escalations the adjuster said didn't need a human: the cost of caution.
        "escalated_unneeded": sum(r["needs_review"] is False for r in escalated),
        # The adjuster reversed a decision the system had (approve or deny before the cutoff).
        "overrides": sum(
            r["proposed"] in ("approve", "deny") and r["adjuster_decision"] != r["proposed"]
            for r in rows
        ),
    }
