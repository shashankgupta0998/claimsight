"""File generated claims against a running API so the review queue has work in it.

    make review                                            # API with audit on, at :8000
    uv run python scripts/seed_review_queue.py --n 60      # in another shell

Uses the 240 generated golden claims (their weather and VIN cassettes ship with the
repo), optionally with extra detector noise (evals/calibration.py) so some approvals
turn into escalations. Claims the API has already seen are skipped. Replay mode: no
model calls.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.calibration import NOISE, add_noise  # noqa: E402
from evals.ring_synth import build_world  # noqa: E402


def post(url: str, body: dict, key: str | None) -> tuple[int, dict]:
    headers = {"content-type": "application/json"}
    if key:
        headers["x-api-key"] = key
    req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--noise", choices=list(NOISE), default="moderate")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--key", default=None, help="X-API-Key, if the API sets one")
    ap.add_argument(
        "--rings", type=int, default=0, help="plant this many fraud rings (evals/ring_synth.py)"
    )
    args = ap.parse_args()

    cases = [
        json.loads(x)
        for x in (ROOT / "evals/golden/synthetic.jsonl").read_text().splitlines()
        if x.strip()
    ]
    rng = random.Random(args.seed)
    if args.rings:
        # Parties for every claim, rings among the legit ones; filed in date order so the
        # ring graph sees them as it would in production.
        world = build_world(len(cases), args.seed, args.rings, base=cases)
        ring_ids = {c["claim"]["claim_id"] for c in world.cases if c["labels"]["ring"]}
        rest = [c for c in world.cases if c["claim"]["claim_id"] not in ring_ids]
        picked = [c for c in world.cases if c["claim"]["claim_id"] in ring_ids]
        picked += rng.sample(rest, max(0, min(args.n, len(world.cases)) - len(picked)))
        picked.sort(key=lambda c: c["claim"]["loss_date"])
        print(f"Planted {len(world.rings)} rings ({len(ring_ids)} claims)")
    else:
        picked = rng.sample(cases, min(args.n, len(cases)))
    counts: dict[str, int] = {}
    for case in picked:
        claim = add_noise(case, NOISE[args.noise], rng)["claim"]
        code, body = post(f"{args.url}/claims", claim, args.key)
        status = body.get("status", f"http {code}")
        counts[status] = counts.get(status, 0) + 1
    print(f"Filed {len(picked)} claims: {counts}")
    print(f"Review them at {args.url}/review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
