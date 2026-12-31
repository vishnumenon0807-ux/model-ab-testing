import math

import numpy as np
import pytest

from abtest.stats import (always_valid_p, compare, msprt_lambda, ratio_metric,
                          sample_size_per_arm, srm_p_value)


def test_ratio_metric_one_impression_per_user_is_binomial():
    # With one impression per user, the delta-method variance reduces to the
    # familiar p(1-p)/n.
    rng = np.random.default_rng(0)
    clicks = (rng.random(20_000) < 0.05).astype(float)
    est = ratio_metric(clicks, np.ones_like(clicks))
    binomial = est.value * (1 - est.value) / len(clicks)
    assert est.variance == pytest.approx(binomial, rel=1e-3)


def test_ratio_metric_matches_bootstrap():
    rng = np.random.default_rng(1)
    users = 3000
    n = rng.poisson(4, users) + 1
    p = np.clip(rng.normal(0.05, 0.03, users), 0.001, 0.5)   # users differ a lot
    c = rng.binomial(n, p).astype(float)
    est = ratio_metric(c, n)
    boot = []
    for _ in range(1000):
        idx = rng.integers(0, users, users)
        boot.append(c[idx].sum() / n[idx].sum())
    assert math.sqrt(est.variance) == pytest.approx(np.std(boot), rel=0.1)


def test_compare_detects_obvious_difference():
    ones = np.ones(10_000)
    rng = np.random.default_rng(2)
    a = ratio_metric((rng.random(10_000) < 0.05).astype(float), ones)
    b = ratio_metric((rng.random(10_000) < 0.08).astype(float), ones)
    r = compare(a, b)
    assert r.p_value < 1e-6
    assert r.lift_ci[0] < r.lift < r.lift_ci[1]


def test_sample_size_textbook_value():
    # 5% -> 6% CTR, alpha 0.05, power 0.8: about 8,150 per arm by the usual formula.
    assert sample_size_per_arm(0.05, 0.20) == pytest.approx(8155, rel=0.01)
    assert sample_size_per_arm(0.05, 0.20, variance_inflation=2.0) == pytest.approx(16310, rel=0.01)


def test_srm():
    assert srm_p_value([5000, 5000], [50, 50]) == pytest.approx(1.0)
    assert srm_p_value([5000, 5400], [50, 50]) < 0.001


def test_msprt_is_1_with_no_evidence_and_grows_with_effect():
    assert msprt_lambda(0.0, 1e-4, 1e-4) < 1
    assert msprt_lambda(0.05, 1e-4, 1e-4) > msprt_lambda(0.02, 1e-4, 1e-4)


def test_always_valid_p_never_increases():
    assert always_valid_p([2.0, 10.0, 3.0]) == pytest.approx(0.1)
