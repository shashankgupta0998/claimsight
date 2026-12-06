import json
import math
import random

import pytest

from claimsight.calibration import ESCALATE_ALL, escalation_cutoff, load_cutoff
from claimsight.config import Settings
from claimsight.graph import build_graph
from evals.calibration import (
    NOISE,
    add_noise,
    binom_cdf,
    clopper_pearson_upper,
    decide,
    deps_for,
    draw,
    ltt_cutoff,
    outcome,
    propose,
)


def test_binom_cdf_matches_closed_forms():
    assert binom_cdf(0, 10, 0.1) == pytest.approx(0.9**10)
    assert binom_cdf(10, 10, 0.3) == 1.0
    assert binom_cdf(-1, 10, 0.3) == 0.0
    # P(X <= 1), n=5, p=0.5 = (1 + 5) / 32
    assert binom_cdf(1, 5, 0.5) == pytest.approx(6 / 32)
    # Large n doesn't underflow.
    assert binom_cdf(50, 5000, 0.01) == pytest.approx(0.5375, abs=0.01)


def test_clopper_pearson_zero_errors_is_the_rule_of_three():
    # k = 0: upper bound solves (1 - p)^n = delta.
    upper = clopper_pearson_upper(0, 300, 0.05)
    assert upper == pytest.approx(1 - 0.05 ** (1 / 300), rel=1e-6)
    assert upper == pytest.approx(3 / 300, rel=0.01)


def _rows(n_ok: int, n_bad: int, rng: random.Random) -> list[dict]:
    """Bad claims (gold escalate) score low; good ones (gold approve) score high.

    Plus correct denials, which no cutoff touches: as in the real claims, they are what
    the strictest cutoffs are tested on, so fixed-sequence testing can get started.
    """
    rows = [{"gold": "deny", "proposed": "deny", "confidence": 0.0}] * 200
    rows += [
        {"gold": "approve", "proposed": "approve", "confidence": rng.uniform(0.5, 1)}
        for _ in range(n_ok)
    ]
    rows += [
        {"gold": "escalate", "proposed": "approve", "confidence": rng.uniform(0.3, 0.7)}
        for _ in range(n_bad)
    ]
    return rows


def test_cutoff_only_turns_approvals_into_escalations():
    deny = {"gold": "deny", "proposed": "deny", "confidence": 0.1}
    esc = {"gold": "escalate", "proposed": "escalate", "confidence": 0.9}
    ok = {"gold": "approve", "proposed": "approve", "confidence": 0.7}
    assert decide(deny, 0.9) == "deny"
    assert decide(esc, 0.0) == "escalate"
    assert decide(ok, 0.7) == "approve"
    assert decide(ok, 0.71) == "escalate"


def test_ltt_certifies_a_cutoff_that_holds_on_fresh_draws():
    alpha, delta = 0.05, 0.1
    pick = ltt_cutoff(_rows(1500, 300, random.Random(1)), alpha, delta)
    assert pick["cutoff"] is not None
    # Same distribution, new draws: risk stays under alpha.
    test = outcome(_rows(1500, 300, random.Random(2)), pick["cutoff"])
    assert test["risk"] <= alpha
    # The loosest cutoff (0) would not have: 300 of 2000 auto-decisions are wrong.
    assert outcome(_rows(1500, 300, random.Random(2)), 0.0)["risk"] > alpha


def test_ltt_refuses_when_the_strictest_cutoff_has_too_little_evidence():
    # Only 20 auto-decisions survive the strictest cutoff: 0.95^20 > 0.1, can't certify.
    rows = [{"gold": "deny", "proposed": "deny", "confidence": 0.0}] * 20
    rows += [{"gold": "escalate", "proposed": "approve", "confidence": 0.5}] * 100
    assert ltt_cutoff(rows, 0.05, 0.1)["cutoff"] is None


def test_noise_changes_detections_not_labels():
    case = json.loads(
        '{"claim": {"photos": [{"recorded_detections": [{"part": "hood", "damage_type":'
        ' "dent", "severity": 0.5, "confidence": 0.9}]}]}, "labels": {"decision": "approve"}}'
    )
    noisy = add_noise(case, NOISE["heavy"], random.Random(0))
    assert noisy["labels"] == case["labels"]
    assert case["claim"]["photos"][0]["recorded_detections"][0]["confidence"] == 0.9
    assert add_noise(case, NOISE["none"], random.Random(0)) == case


def test_fresh_claims_run_offline_with_their_own_cassettes():
    s = Settings(_env_file=None, mode="replay", escalation_confidence=0.0, coverage_review="off")
    cases, extra = draw(40, seed=5, noise=NOISE["none"])
    rows = propose(cases, deps_for(extra, s))
    # Without noise the generator's own rules hold at the hand-set cutoff.
    assert outcome(rows, 0.6)["decision_accuracy"] == 1.0
    assert all(0 <= r["confidence"] <= 1 for r in rows)


def _report(tmp_path, cutoff):
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps({"results": [{"noise": "mild", "alpha": 0.05, "delta": 0.1, "cutoff": cutoff}]})
    )
    return path


def test_settings_take_the_cutoff_from_the_report(tmp_path):
    path = _report(tmp_path, 0.58)
    s = Settings(_env_file=None, escalation_calibration=path, escalation_noise="mild")
    cutoff, source = escalation_cutoff(s)
    assert cutoff == 0.58
    assert "0.05" in source and "mild" in source
    assert escalation_cutoff(Settings(_env_file=None)) == (0.6, "hand-set")


def test_uncertifiable_report_escalates_every_approval(tmp_path):
    cutoff, source = load_cutoff(_report(tmp_path, None), 0.05, "mild")
    assert cutoff == ESCALATE_ALL and "all approvals escalate" in source
    with pytest.raises(ValueError, match="no cutoff"):
        load_cutoff(_report(tmp_path, 0.5), 0.02, "mild")


def test_calibrated_cutoff_reaches_the_critic(tmp_path, deps, claim):
    from dataclasses import replace

    s = deps.settings.model_copy(
        update={"escalation_calibration": _report(tmp_path, None), "escalation_noise": "mild"}
    )
    packet = build_graph(replace(deps, settings=s)).invoke({"claim": claim("CLM-0001")})["packet"]
    assert packet.decision.value == "escalate"
    assert any("all approvals escalate" in r for r in packet.reasons)
    assert not math.isnan(packet.confidence)


# -- learned score ---------------------------------------------------------------------


def test_fit_logistic_recovers_a_separable_signal():
    from claimsight.agents.escalation_score import fit_logistic

    rng = random.Random(0)
    rows, labels = [], []
    for _ in range(400):
        x = rng.uniform(0, 1)
        rows.append({"x": x, "noise": rng.uniform(0, 1)})
        labels.append(int(x + rng.gauss(0, 0.1) > 0.5))
    model = fit_logistic(rows, labels)
    w = dict(zip(model.names, model.weights, strict=True))
    assert w["x"] > 2 and abs(w["noise"]) < 0.5
    assert model.score({"x": 0.9, "noise": 0.5}) > 0.9 > 0.1 > model.score({"x": 0.1, "noise": 0.5})


def test_auc_counts_ties_half():
    from evals.train_escalation_score import auc

    assert auc([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1]) == 1.0
    assert auc([0.5, 0.5], [0, 1]) == 0.5
    assert auc([0.9, 0.1], [0, 1]) == 0.0


def test_shipped_scorer_beats_the_rule_score_on_its_training_rows():
    from claimsight.agents.escalation_score import LogisticScorer

    meta = LogisticScorer.load().meta
    assert meta["train_auc"] > meta["rule_score_auc_same_rows"]
    assert meta["seed"] not in (101, 202)  # never the calibration or test seed


def test_features_read_the_evidence_the_critic_has():
    from claimsight.agents.escalation_score import features
    from claimsight.schemas import CostEstimate, DamageItem

    damage = [
        DamageItem(part="hood", damage_type="dent", severity=0.5, confidence=0.55),
        DamageItem(part="bumper_rear", damage_type="dent", severity=0.3, confidence=0.9),
    ]
    f = features("collision", 2, damage, [], CostEstimate(low=3000, high=4000), 5000.0)
    assert f["low_share"] == 0.5 and f["conf_min"] == 0.55 and f["n_zones"] == 2
    assert f["estimate_ratio"] == pytest.approx(0.8) and f["loss_collision"] == 1.0
    empty = features("hail", 1, [], [], CostEstimate(low=0, high=0), 5000.0)
    assert empty["no_damage"] == 1.0 and empty["low_share"] == 1.0


def test_learned_score_needs_a_calibration_report():
    with pytest.raises(ValueError, match="needs escalation_calibration"):
        escalation_cutoff(Settings(_env_file=None, escalation_score="learned"))


def test_learned_score_reaches_the_critic(tmp_path, deps, claim):
    from dataclasses import replace

    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "noise": "mild",
                        "alpha": 0.05,
                        "delta": 0.1,
                        "score": "learned",
                        "cutoff": 0.5,
                    }
                ]
            }
        )
    )
    s = deps.settings.model_copy(
        update={
            "escalation_calibration": path,
            "escalation_noise": "mild",
            "escalation_score": "learned",
        }
    )
    packet = build_graph(replace(deps, settings=s)).invoke({"claim": claim("CLM-0001")})["packet"]
    # A clean, confident claim: the learned probability is high and it auto-approves.
    assert packet.decision.value == "approve"
    assert packet.confidence > 0.9
