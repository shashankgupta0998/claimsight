"""Fraud-ring detection: link claims through the people, accounts and businesses they share.

Every check in agents/verification.py looks at one claim. An organised ring files claims
that each look clean: the photos match the story, the weather fits, the VIN decodes. What
gives them away is what they have in common: a phone number or bank account across
"different" claimants, the same people showing up in each other's accidents months
apart, one photo reused with a small edit.

The graph has a node per claim, linked to its entities (`schemas.Parties`, the VIN,
photo hashes). Two claims are linked when they share an entity, and the link's weight is

    weight = type prior x log(1 + N / claims holding that entity)

so a phone shared by two claims counts for a lot and a body shop shared by 200 counts
for almost nothing. A shop or tow company never links two claims on its own (a city's
claims share a handful of them); it only adds weight to a link that's already personal.
Shared things that are normal don't count at all:

* **the same claimant**: someone's second claim shares their own phone and address;
* **the same household**: at one address, a joint account or a landline is expected, so
  they add nothing to the address link;
* **the same accident**: both drivers claim, and each names the other's plate. Claims
  naming each other on the same day within a few km are counterparts, not a ring. The
  same people in *different* accidents is exactly what a staged-collision ring looks like.

A claim's ring score is the sum of its strong links (pairs whose shared entities add up
to at least `edge_min`), so a hundred weak links through a popular shop add nothing. It's
flagged when
the score passes `min_score` and its cluster (connected through links of at least
`edge_min`) holds at least `min_claimants` different claimants. Households (shared
address, often a joint account) are the hard case for that rule; the eval reports them
separately. Every flag comes with the links behind it, as evidence for the adjuster.

Pure Python, no graph library: an inverted index from entity to claims, and a banded
index for photo hashes. Two 64-bit hashes within 6 bits share at least 2 of their 8
bytes, so candidates come from byte matches instead of a scan of every photo.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date

from claimsight.schemas import ClaimInput
from claimsight.tools.geo import haversine_km
from claimsight.tools.photos import hamming

# How much a shared entity of each type says, before rarity. Contact and payment details
# are personal; addresses are shared by households; shops and tow trucks by everyone.
TYPE_PRIOR = {
    "bank_account": 3.0,
    "photo": 3.0,
    "phone": 2.5,
    "email": 2.5,
    "plate": 2.5,  # the claimant's own car or the other car: the same people again
    "vin": 2.5,
    "address": 1.0,
    "repair_shop": 0.6,
    "tow_company": 0.6,
}
BUSINESS = {"repair_shop", "tow_company"}
HOUSEHOLD = {"bank_account", "phone"}
PARTY_FIELDS = ("phone", "email", "address", "bank_account", "repair_shop", "tow_company")
SAME_ACCIDENT_KM = 3.0
PHOTO_MAX_HAMMING = 6


@dataclass(frozen=True)
class Link:
    kind: str
    weight: float


@dataclass
class ClaimNode:
    claim_id: str
    claimant: str | None
    loss_date: date
    lat: float
    lon: float
    entities: set[tuple[str, str]]
    photos: list[str] = field(default_factory=list)

    @classmethod
    def from_claim(cls, claim: ClaimInput) -> ClaimNode | None:
        p = claim.parties
        if p is None:
            return None
        ents = {(f, getattr(p, f)) for f in PARTY_FIELDS if getattr(p, f)}
        ents |= {("plate", x) for x in (p.plate, p.other_plate) if x}
        if claim.vin:
            ents.add(("vin", claim.vin))
        return cls(
            claim_id=claim.claim_id,
            claimant=p.claimant_id,
            loss_date=claim.loss_date,
            lat=claim.location.lat,
            lon=claim.location.lon,
            entities=ents,
            photos=[ph.phash for ph in claim.photos if ph.phash],
        )


@dataclass
class RingAssessment:
    claim_id: str
    score: float
    flagged: bool
    cluster: list[str]
    claimants: int
    links: list[dict]  # strongest first: other claim, what it shares, weight


@dataclass
class RingGraph:
    min_score: float = 6.0
    edge_min: float = 2.5
    min_claimants: int = 3
    weighted: bool = True  # False: the naive baseline (every shared thing counts 1)

    name = "ring-graph"

    def __post_init__(self) -> None:
        self.nodes: dict[str, ClaimNode] = {}
        self.index: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.bands: dict[tuple[int, str], set[tuple[str, str]]] = defaultdict(set)
        self._pairs: dict[str, dict[str, list[Link]]] = {}

    def __len__(self) -> int:
        return len(self.nodes)

    # -- building ----------------------------------------------------------------------

    def add(self, node: ClaimNode) -> None:
        if node.claim_id in self.nodes:
            return
        self.nodes[node.claim_id] = node
        for ent in node.entities:
            self.index[ent].add(node.claim_id)
        for ph in node.photos:
            for i in range(8):
                self.bands[(i, ph[2 * i : 2 * i + 2])].add((node.claim_id, ph))
        self._pairs.clear()  # rarity changed: every weight is stale

    # -- links -------------------------------------------------------------------------

    def _weight(self, kind: str, holders: int) -> float:
        if not self.weighted:
            return 1.0
        return TYPE_PRIOR[kind] * math.log(1 + len(self.nodes) / max(1, holders))

    def _same_accident(self, a: ClaimNode, b: ClaimNode) -> bool:
        return (
            abs((a.loss_date - b.loss_date).days) <= 1
            and haversine_km(a.lat, a.lon, b.lat, b.lon) <= SAME_ACCIDENT_KM
        )

    def pair_links(self, node: ClaimNode) -> dict[str, list[Link]]:
        """Every other claim this one shares something with, and what."""
        if node.claim_id in self._pairs:
            return self._pairs[node.claim_id]
        out: dict[str, list[Link]] = defaultdict(list)
        for kind, value in node.entities:
            holders = self.index.get((kind, value), set())
            n = len(holders | {node.claim_id})
            for other_id in holders:
                if other_id == node.claim_id:
                    continue
                other = self.nodes[other_id]
                if self.weighted and node.claimant and node.claimant == other.claimant:
                    continue  # their own second claim
                if self.weighted and kind == "plate" and self._same_accident(node, other):
                    continue  # the other driver's claim for the same accident
                out[other_id].append(Link(kind, self._weight(kind, n)))
        seen: set[str] = set()
        for ph in node.photos:
            cands = {c for i in range(8) for c in self.bands.get((i, ph[2 * i : 2 * i + 2]), ())}
            for other_id, other_ph in cands:
                if other_id == node.claim_id or other_id in seen:
                    continue
                if hamming(ph, other_ph) <= PHOTO_MAX_HAMMING:
                    seen.add(other_id)
                    out[other_id].append(Link("photo", self._weight("photo", 2)))
        result = dict(out)
        if node.claim_id in self.nodes:
            self._pairs[node.claim_id] = result
        return result

    def _strength(self, links: list[Link]) -> float:
        # Using the same body shop or tow company is never evidence on its own: whole
        # cities share a few of them. It only adds to a link that's already personal.
        if not self.weighted:
            return sum(lk.weight for lk in links)
        if all(lk.kind in BUSINESS for lk in links):
            return 0.0
        kinds = {lk.kind for lk in links}
        if "address" in kinds:
            # One address: a family. A joint account or a landline is what families share,
            # so those don't add to the address. (A ring using one mail drop for everyone
            # still links all its claims through it.)
            links = [lk for lk in links if lk.kind not in HOUSEHOLD]
        return sum(lk.weight for lk in links)

    def cluster(self, node: ClaimNode) -> list[str]:
        """Claims reachable through links of at least edge_min."""
        seen, todo = {node.claim_id}, deque([node])
        while todo:
            cur = todo.popleft()
            for other_id, links in self.pair_links(cur).items():
                if other_id not in seen and self._strength(links) >= self.edge_min:
                    seen.add(other_id)
                    todo.append(self.nodes[other_id])
        return sorted(seen)

    # -- scoring -----------------------------------------------------------------------

    def assess(self, claim_or_node: ClaimInput | ClaimNode) -> RingAssessment | None:
        """Score a claim against the claims in the graph (add it first for a batch sweep)."""
        node = (
            claim_or_node
            if isinstance(claim_or_node, ClaimNode)
            else ClaimNode.from_claim(claim_or_node)
        )
        if node is None:
            return None
        pairs = self.pair_links(node)
        # Only pairs that are linked strongly on their own count: a popular shop makes
        # hundreds of weak links, and their sum must not look like a ring.
        score = sum(w for v in pairs.values() if (w := self._strength(v)) >= self.edge_min)
        members = self.cluster(node)
        claimants = len(
            {self.nodes[m].claimant if m in self.nodes else node.claimant for m in members}
            | {node.claimant}
        )
        links = sorted(
            (
                {
                    "claim_id": other,
                    "shared": sorted({lk.kind for lk in v}),
                    "weight": round(self._strength(v), 2),
                }
                for other, v in pairs.items()
            ),
            key=lambda x: -x["weight"],
        )
        return RingAssessment(
            claim_id=node.claim_id,
            score=round(score, 3),
            flagged=score >= self.min_score and claimants >= self.min_claimants,
            cluster=members,
            claimants=claimants,
            links=links,
        )

    def sweep(self) -> list[dict]:
        """Batch mode: every claim scored against all the others, flagged ones grouped by
        cluster. Online scoring can't flag a ring's first claims (nothing to link them
        to yet); a sweep finds them once the rest have arrived."""
        rings: dict[tuple[str, ...], dict] = {}
        for node in list(self.nodes.values()):
            a = self.assess(node)
            if not a.flagged:
                continue
            key = tuple(a.cluster)
            ring = rings.setdefault(
                key,
                {"members": list(key), "claimants": a.claimants, "flagged": [], "shared": set()},
            )
            ring["flagged"].append(node.claim_id)
            ring["shared"] |= {
                k for lk in a.links if lk["weight"] >= self.edge_min for k in lk["shared"]
            }
        out = [r | {"shared": sorted(r["shared"])} for r in rings.values()]
        return sorted(out, key=lambda r: (-len(r["flagged"]), r["members"][0]))
