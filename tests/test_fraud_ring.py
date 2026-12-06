"""Fraud-ring graph: what links claims, what doesn't, and the pipeline check built on it."""

import json
from dataclasses import replace

import pytest

from claimsight.fraud_ring import ClaimNode, RingGraph
from claimsight.graph import build_graph
from claimsight.schemas import ClaimInput
from evals.ring_eval import flagged, metrics
from evals.ring_synth import build_world


def node(cid, claimant, day="2026-05-01", lat=40.0, lon=-90.0, photos=(), **ents):
    from datetime import date

    # As ClaimNode.from_claim does: own and other plate are one kind, "plate".
    e = {("plate" if k in ("plate", "other_plate") else k, v) for k, v in ents.items()}
    return ClaimNode(cid, claimant, date.fromisoformat(day), lat, lon, e, list(photos))


def graph_with(*nodes, **kw) -> RingGraph:
    g = RingGraph(**kw)
    for n in nodes:
        g.add(n)
    # Plenty of unrelated claims, so rarity means something.
    for i in range(200):
        g.add(node(f"bg{i}", f"bgp{i}", repair_shop="shop:big", phone=f"bgph{i}"))
    return g


def test_shared_phone_across_claimants_links_strongly():
    g = graph_with(node("A", "p1", phone="X"), node("B", "p2", phone="X"))
    (link,) = g.pair_links(g.nodes["A"])["B"]
    assert link.kind == "phone" and link.weight > g.edge_min


def test_a_popular_shop_alone_never_links():
    g = graph_with(node("A", "p1"), node("B", "p2"))
    links = g.pair_links(g.nodes["bg0"])
    assert links  # it shares the shop with 199 claims...
    assert all(g._strength(v) == 0 for v in links.values())  # ...and that's no evidence


def test_a_rare_shop_boosts_a_personal_link():
    g = graph_with(
        node("A", "p1", phone="X", repair_shop="shop:tiny"),
        node("B", "p2", phone="X", repair_shop="shop:tiny"),
        node("C", "p3", phone="Y"),
        node("D", "p4", phone="Y"),
    )
    with_shop = g._strength(g.pair_links(g.nodes["A"])["B"])
    without = g._strength(g.pair_links(g.nodes["C"])["D"])
    assert with_shop > without


def test_the_same_claimant_is_not_a_ring():
    g = graph_with(node("A", "p1", phone="X"), node("B", "p1", phone="X"))
    assert "B" not in g.pair_links(g.nodes["A"])


def test_household_joint_account_adds_nothing_to_the_address():
    g = graph_with(
        node("A", "p1", address="H", bank_account="J"),
        node("B", "p2", address="H", bank_account="J"),
    )
    links = g.pair_links(g.nodes["A"])["B"]
    assert {lk.kind for lk in links} == {"address", "bank_account"}
    address = next(lk.weight for lk in links if lk.kind == "address")
    assert g._strength(links) == pytest.approx(address)


def test_both_drivers_of_one_accident_are_counterparts_not_a_ring():
    a = node("A", "p1", plate="P1", other_plate="P2")
    b = node("B", "p2", plate="P2", other_plate="P1", lat=40.001)
    later = node("C", "p3", day="2026-08-20", plate="P3", other_plate="P1")
    g = graph_with(a, b, later)
    assert "B" not in g.pair_links(a)  # same day, same place
    assert "A" in g.pair_links(later)  # P1 again, months later: that's the pattern


def test_near_duplicate_photo_links_through_the_band_index():
    g = graph_with(
        node("A", "p1", photos=["0123456789abcdef"]),
        node("B", "p2", photos=["0123456789abcdee"]),  # 1 bit off
        node("C", "p3", photos=["fedcba9876543210"]),
    )
    links = g.pair_links(g.nodes["A"])
    assert [lk.kind for lk in links["B"]] == ["photo"] and "C" not in links


def test_flag_needs_three_claimants_in_the_cluster():
    pair = graph_with(node("A", "p1", phone="X"), node("B", "p2", phone="X"), min_score=1)
    assert not pair.assess(pair.nodes["A"]).flagged  # two people sharing a number
    trio = graph_with(
        node("A", "p1", phone="X"),
        node("B", "p2", phone="X", bank_account="K"),
        node("C", "p3", bank_account="K"),
        min_score=1,
    )
    a = trio.assess(trio.nodes["A"])
    assert a.flagged and a.cluster == ["A", "B", "C"] and a.claimants == 3


def test_online_scoring_sees_only_earlier_claims():
    g = graph_with(min_score=1)
    first = node("A", "p1", phone="X")
    assert g.assess(first).score == 0  # nothing to link to yet
    g.add(first)
    g.add(node("B", "p2", phone="X", bank_account="K"))
    late = node("C", "p3", bank_account="K")
    assert "C" not in g.nodes  # scored before it's added, as the pipeline does
    assert g.assess(late).cluster == ["A", "B", "C"]


def test_sweep_groups_flagged_claims_by_cluster():
    g = graph_with(
        node("A", "p1", phone="X"),
        node("B", "p2", phone="X", bank_account="K"),
        node("C", "p3", bank_account="K"),
        min_score=1,
    )
    (ring,) = g.sweep()
    assert ring["members"] == ["A", "B", "C"] and ring["claimants"] == 3
    assert set(ring["shared"]) == {"phone", "bank_account"}


def test_naive_graph_counts_everything_the_weighted_one_discounts():
    a = node("A", "p1", phone="X", repair_shop="s")
    b = node("B", "p1", phone="X", repair_shop="s")  # same person, second claim
    naive = graph_with(a, b, weighted=False)
    assert {lk.kind for lk in naive.pair_links(a)["B"]} == {"phone", "repair_shop"}


def test_world_plants_rings_among_legit_claims_and_lookalikes():
    w = build_world(400, 3, 4)
    ring_claims = [c for c in w.cases if c["labels"]["ring"]]
    assert len(w.rings) >= 3 and len(ring_claims) >= 12
    assert all("legit" in c["labels"]["tags"] for c in ring_claims)
    shares = {s for c in w.cases for s in c["labels"]["share"]}
    assert {"household", "repeat_claimant", "counterpart"} <= shares
    assert all(c["claim"]["parties"] for c in w.cases)
    dates = [c["claim"]["loss_date"] for c in w.cases]
    assert dates == sorted(dates)


def test_weighted_graph_finds_planted_rings_in_a_small_world():
    w = build_world(600, 5, 5)
    g = RingGraph(min_score=20)
    nodes = [ClaimNode.from_claim(ClaimInput.model_validate(c["claim"])) for c in w.cases]
    for n in nodes:
        g.add(n)
    rows = [
        {
            "claim_id": n.claim_id,
            "score": (a := g.assess(n)).score,
            "claimants": a.claimants,
            "ring": c["labels"]["ring"],
            "style": c["labels"]["ring_style"],
            "share": c["labels"]["share"],
            "already_fraud": "fraud" in c["labels"]["tags"],
        }
        for n, c in zip(nodes, w.cases, strict=True)
    ]
    m = metrics(rows, 20, w.rings)
    assert m["recall"] >= 0.8 and m["precision"] >= 0.9
    assert m["false_flag_rate_by_slice"]["counterpart"] == 0
    assert flagged({"score": 30, "claimants": 3}, 20)


def test_pipeline_flags_the_ring_claim_and_escalates(deps, golden_cases):
    from claimsight.fraud_ring import RingGraph as RG

    s = deps.settings.model_copy(update={"ring_min_score": 5.0})
    d = replace(deps, settings=s, ring_graph=RG(min_score=5.0))
    graph = build_graph(d)
    base = golden_cases["CLM-0003"]["claim"]  # a clean approval on its own
    shared = {"phone": "555-RING", "bank_account": "acct-RING"}
    for i, extra in enumerate([{"phone": "555-RING"}, {"phone": "555-RING", **shared}]):
        claim = json.loads(json.dumps(base)) | {"claim_id": f"R-{i}"}
        claim["parties"] = {"claimant_id": f"p{i}"} | extra
        graph.invoke({"claim": ClaimInput.model_validate(claim)})
    claim = json.loads(json.dumps(base)) | {"claim_id": "R-2"}
    claim["parties"] = {"claimant_id": "p2", "bank_account": "acct-RING"}
    packet = graph.invoke({"claim": ClaimInput.model_validate(claim)})["packet"]
    assert "fraud_ring" in packet.fraud_flags and packet.decision.value == "escalate"
    sig = next(x for x in packet.signals if x.check == "fraud_ring")
    assert sig.evidence["cluster"] == ["R-0", "R-1", "R-2"] and sig.evidence["links"]


def test_claims_without_parties_skip_the_ring_check(deps, claim):
    packet = build_graph(deps).invoke({"claim": claim("CLM-0003")})["packet"]
    assert all(x.check != "fraud_ring" for x in packet.signals)
