"""A world of claims with fraud rings planted in it, and the legitimate lookalikes.

Starts from the scenario generator (evals/synth.py), so every claim is a full claim the
pipeline can run, with its cassettes. Then it gives each claim parties
(`schemas.Parties`) and plants rings among claims labelled legitimate, so the ring
members pass every per-claim check. Labels come from the plan, never from a detector.

Rings, in three styles:

* **staged**: collisions among a small pool of people, who take turns as claimant and as
  "the other driver" in accidents months apart. They use the same small tow company and
  often a friendly body shop, and some share a phone or bank account.
* **paper**: losses that never happened, filed under different names. They share a
  contact email or phone and a payout account, and some reuse a photo with a small edit.
* **chain**: the camouflaged kind. Each claim shares exactly one thing with the next (a
  phone, an account, a plate, a photo) and nothing else, so no single pair looks like much.

Legitimate claims that share things (the hard negatives):

* **households**: two or three people at one address, often with a joint account;
* **repeat claimants**: the same person filing again;
* **counterparts**: both drivers of one accident claim, each naming the other's plate;
* **popular businesses**: body shops and tow companies per city, with Zipf popularity,
  so a few are on hundreds of claims and some small ones on two or three by chance.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from evals.synth import generate

RING_STYLES = {"staged": 0.4, "paper": 0.35, "chain": 0.25}
SHOPS_PER_CITY, TOWS_PER_CITY = 25, 8
HOUSEHOLD_SHARE = 0.05  # of claims, grouped two or three to an address
REPEAT_SHARE = 0.03
COUNTERPART_SHARE = 0.10  # of collisions, paired with the other driver's claim


@dataclass
class World:
    cases: list[dict]
    extra: dict
    rings: dict[str, dict] = field(default_factory=dict)


class _Ids:
    def __init__(self, rng: random.Random):
        self.rng, self.n = rng, 0

    def __call__(self, prefix: str) -> str:
        self.n += 1
        return f"{prefix}-{self.n:05d}-{self.rng.getrandbits(16):04x}"


def _zipf(rng: random.Random, items: list[str], s: float = 1.1) -> str:
    return rng.choices(items, weights=[1 / (i + 1) ** s for i in range(len(items))])[0]


def _city(case: dict) -> str:
    return (case["claim"]["location"].get("label") or "?").split(",")[0]


def _near_hash(rng: random.Random, h: str, lo: int = 1, hi: int = 4) -> str:
    bits = int(h, 16)
    for b in rng.sample(range(64), rng.randint(lo, hi)):
        bits ^= 1 << b
    return f"{bits:016x}"


def _shift(claim: dict, to_date: date, lat: float, lon: float) -> None:
    """Move a claim to another day and place, photos' EXIF with it, so its checks still fit."""
    old = date.fromisoformat(claim["loss_date"])
    days = (to_date - old).days
    dlat, dlon = lat - claim["location"]["lat"], lon - claim["location"]["lon"]
    claim["loss_date"] = to_date.isoformat()
    claim["location"]["lat"], claim["location"]["lon"] = round(lat, 4), round(lon, 4)
    for p in claim["photos"]:
        if p.get("exif_taken_at"):
            t = datetime.fromisoformat(p["exif_taken_at"]) + timedelta(days=days)
            p["exif_taken_at"] = t.isoformat()
        if p.get("exif_lat") is not None:
            p["exif_lat"] = round(p["exif_lat"] + dlat, 4)
            p["exif_lon"] = round(p["exif_lon"] + dlon, 4)


def build_world(n: int, seed: int, n_rings: int, base: list[dict] | None = None) -> World:
    """Generate n claims, or take `base` (e.g. the golden synthetic set, whose cassettes
    ship with the repo), and plant n_rings rings and the legitimate sharing in them."""
    data = generate(n, seed=seed) if base is None else None
    rng = random.Random(seed * 31 + 7)
    new_id = _Ids(rng)
    cases = data.cases if data else json.loads(json.dumps(base))
    cities = sorted({_city(c) for c in cases})
    shops = {c: [f"shop:{c}:{i}" for i in range(SHOPS_PER_CITY)] for c in cities}
    tows = {c: [f"tow:{c}:{i}" for i in range(TOWS_PER_CITY)] for c in cities}

    def person() -> dict:
        return {
            "claimant_id": new_id("person"),
            "phone": new_id("phone"),
            "email": new_id("email"),
            "address": new_id("addr"),
            "bank_account": new_id("acct"),
            "plate": new_id("plate"),
        }

    for case in cases:
        c, city = case["claim"], _city(case)
        collision = c["loss_type"] == "collision"
        parties = person() | {
            "other_plate": new_id("plate") if collision else None,
            "repair_shop": _zipf(rng, shops[city]) if rng.random() < 0.85 else None,
            "tow_company": _zipf(rng, tows[city]) if collision and rng.random() < 0.6 else None,
        }
        c["parties"] = parties
        case["labels"] |= {"ring": None, "ring_style": None, "share": []}

    by_city: dict[str, list[dict]] = {}
    for case in cases:
        by_city.setdefault(_city(case), []).append(case)
    taken: set[str] = set()

    def free(pool: list[dict], k: int, pred=lambda c: True) -> list[dict] | None:
        options = [c for c in pool if c["claim"]["claim_id"] not in taken and pred(c)]
        if len(options) < k:
            return None
        picked = rng.sample(options, k)
        taken.update(c["claim"]["claim_id"] for c in picked)
        return picked

    legit = lambda c: "legit" in c["labels"]["tags"]  # noqa: E731
    collision = lambda c: legit(c) and c["claim"]["loss_type"] == "collision"  # noqa: E731

    # -- rings ---------------------------------------------------------------------------
    rings: dict[str, dict] = {}
    for r in range(n_rings):
        style = rng.choices(list(RING_STYLES), weights=list(RING_STYLES.values()))[0]
        size = rng.randint(4, 6) if style != "paper" else rng.randint(3, 5)
        members = None
        for city in rng.sample(cities, len(cities)):
            members = free(by_city[city], size, collision if style == "staged" else legit)
            if members:
                break
        if not members:
            continue
        ring_id = f"ring-{r:03d}"
        city = _city(members[0])
        claims = [m["claim"] for m in members]
        if style == "staged":
            pool = [person() for _ in range(max(3, size - 1))]
            ring_phone, accounts = new_id("phone"), [new_id("acct"), new_id("acct")]
            tow = new_id("tow:ring")
            shop = new_id("shop:ring") if rng.random() < 0.6 else _zipf(rng, shops[city])
            for i, c in enumerate(claims):
                me = pool[i % len(pool)]
                other = rng.choice([p for p in pool if p is not me])
                c["parties"] |= me | {"other_plate": other["plate"], "repair_shop": shop}
                c["parties"]["tow_company"] = tow if rng.random() < 0.7 else None
                if rng.random() < 0.3:
                    c["parties"]["phone"] = ring_phone
                if rng.random() < 0.4:
                    c["parties"]["bank_account"] = rng.choice(accounts)
        elif style == "paper":
            contact = rng.choice(["phone", "email"])
            ring_contact, account = new_id(contact), new_id("acct")
            shop = new_id("shop:ring") if rng.random() < 0.5 else _zipf(rng, shops[city])
            for c in claims:
                c["parties"]["repair_shop"] = shop
                if rng.random() < 0.65:
                    c["parties"][contact] = ring_contact
                if rng.random() < 0.6:
                    c["parties"]["bank_account"] = account
            src = claims[0]["photos"][0]["phash"]
            for c in rng.sample(claims[1:], rng.randint(1, max(1, len(claims) - 2))):
                c["photos"][0]["phash"] = _near_hash(rng, src)
        else:  # chain: each claim shares one thing with the next
            for a, b in zip(claims, claims[1:], strict=False):
                what = rng.choice(["phone", "bank_account", "plate", "photo"])
                if what == "plate":
                    b["parties"]["other_plate"] = a["parties"]["plate"]
                elif what == "photo":
                    b["photos"][0]["phash"] = _near_hash(rng, a["photos"][0]["phash"])
                else:
                    b["parties"][what] = a["parties"][what]
        for m in members:
            m["labels"] |= {"ring": ring_id, "ring_style": style}
        rings[ring_id] = {"style": style, "city": city, "members": [c["claim_id"] for c in claims]}

    # -- legitimate sharing ----------------------------------------------------------------
    for pool in by_city.values():
        n_house = round(len(pool) * HOUSEHOLD_SHARE / 2.5)
        for _ in range(n_house):
            group = free(pool, rng.choice([2, 2, 3]))
            if not group:
                break
            head = group[0]["claim"]["parties"]
            for g in group[1:]:
                g["claim"]["parties"]["address"] = head["address"]
                if rng.random() < 0.5:
                    g["claim"]["parties"]["bank_account"] = head["bank_account"]
                if rng.random() < 0.2:
                    g["claim"]["parties"]["phone"] = head["phone"]  # a landline
            for g in group:
                g["labels"]["share"].append("household")
        for _ in range(round(len(pool) * REPEAT_SHARE)):
            pair = free(pool, 2)
            if not pair:
                break
            first = pair[0]["claim"]["parties"]
            for key in ("claimant_id", "phone", "email", "address", "bank_account", "plate"):
                pair[1]["claim"]["parties"][key] = first[key]
            for g in pair:
                g["labels"]["share"].append("repeat_claimant")
        cols = [c for c in pool if c["claim"]["loss_type"] == "collision"]
        for _ in range(round(len(cols) * COUNTERPART_SHARE / 2)):
            pair = free(cols, 2)
            if not pair:
                break
            a, b = pair[0]["claim"], pair[1]["claim"]
            _shift(
                b,
                date.fromisoformat(a["loss_date"]),
                a["location"]["lat"] + rng.uniform(-0.005, 0.005),
                a["location"]["lon"] + rng.uniform(-0.005, 0.005),
            )
            a["parties"]["other_plate"] = b["parties"]["plate"]
            b["parties"]["other_plate"] = a["parties"]["plate"]
            if rng.random() < 0.5:  # one tow truck cleared the scene
                b["parties"]["tow_company"] = a["parties"]["tow_company"]
            for g in pair:
                g["labels"]["share"].append("counterpart")

    cases.sort(key=lambda c: (c["claim"]["loss_date"], c["claim"]["claim_id"]))
    extra = (
        {"weather": data.weather, "vins": data.vins, "priors": data.prior_photos} if data else {}
    )
    return World(cases=cases, extra=extra, rings=rings)
