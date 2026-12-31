from dataclasses import replace

import numpy as np

from abtest.analysis import analyse
from abtest.config import Arm, Experiment

EXP = Experiment(
    id="t", salt="t",
    arms=[Arm("control", "popularity-v1", 50), Arm("treatment", "affinity-v1", 50)],
    baseline_ctr=0.05, min_detectable_lift=0.10, variance_inflation=1.0,
)


def fake_events(n_users=4000, ctr=(0.05, 0.05), latency=(10.0, 10.0), error=(0.0, 0.0),
                treatment_share=0.5, visits=3, seed=0):
    """(user_id, arm, latency_ms, error, clicked, ts) like storage.load_events."""
    rng = np.random.default_rng(seed)
    events = []
    t = 0.0
    for _ in range(visits):
        for u in range(n_users):
            arm = 1 if (u * 2654435761 % 1000) / 1000 < treatment_share else 0
            name = ("control", "treatment")[arm]
            events.append((u, name, rng.normal(latency[arm], 1.0), rng.random() < error[arm],
                           rng.random() < ctr[arm], t))
            t += 1
    rng.shuffle(events)
    return sorted(events, key=lambda e: e[5])


def test_no_traffic():
    assert analyse([], EXP)["decision"]["status"] == "collecting"


def test_big_win_ships_early():
    r = analyse(fake_events(ctr=(0.05, 0.08)), EXP)
    assert r["decision"]["status"] == "ship"
    assert r["sequential"]["significant"]


def test_latency_guardrail_stops():
    r = analyse(fake_events(latency=(10.0, 30.0)), EXP)
    assert r["decision"]["status"] == "stop"
    assert "latency" in r["decision"]["reason"]


def test_error_guardrail_stops():
    r = analyse(fake_events(error=(0.0, 0.05)), EXP)
    assert r["decision"]["status"] == "stop"
    assert "error_rate" in r["decision"]["reason"]


def test_sample_ratio_mismatch_invalidates():
    r = analyse(fake_events(treatment_share=0.45), EXP)
    assert r["decision"]["status"] == "invalid"


def test_aa_reaches_no_difference():
    small_plan = replace(EXP, min_detectable_lift=0.3)   # about 4,000 impressions per arm
    r = analyse(fake_events(n_users=12_000, visits=1, seed=3), small_plan)
    assert "final_test" in r
    assert r["decision"]["status"] == "no_difference"
