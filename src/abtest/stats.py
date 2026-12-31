"""Statistics for comparing two arms on click-through rate.

Only the standard library and numpy, so every formula is visible here.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_N = NormalDist()


@dataclass
class RatioEstimate:
    """CTR = total clicks / total impressions, with a user-level variance."""
    value: float
    variance: float
    users: int
    impressions: int
    clicks: int


def ratio_metric(clicks_per_user: np.ndarray, impressions_per_user: np.ndarray) -> RatioEstimate:
    """CTR and its variance by the delta method.

    The unit we randomise is the user, but CTR is measured per impression.
    One user's impressions are not independent (a user who likes the item
    clicks more than once), so treating every impression as an independent
    coin flip understates the variance and gives too many false positives.
    The delta method treats each user as one observation of (clicks, impressions)
    and works out the variance of their ratio.
    """
    c = np.asarray(clicks_per_user, dtype=float)
    n = np.asarray(impressions_per_user, dtype=float)
    k = len(c)
    mean_c, mean_n = c.mean(), n.mean()
    r = mean_c / mean_n
    if k < 2:
        return RatioEstimate(r, float("nan"), k, int(n.sum()), int(c.sum()))
    var_c, var_n = c.var(ddof=1), n.var(ddof=1)
    cov = np.cov(c, n, ddof=1)[0, 1]
    variance = (var_c - 2 * r * cov + r * r * var_n) / (k * mean_n ** 2)
    return RatioEstimate(float(r), float(variance), k, int(n.sum()), int(c.sum()))


@dataclass
class Comparison:
    diff: float            # treatment - control, absolute
    diff_ci: tuple[float, float]
    lift: float            # treatment / control - 1
    lift_ci: tuple[float, float]
    z: float
    p_value: float         # fixed-horizon, two-sided


def compare(control: RatioEstimate, treatment: RatioEstimate, alpha: float = 0.05) -> Comparison:
    z_crit = _N.inv_cdf(1 - alpha / 2)
    diff = treatment.value - control.value
    se = math.sqrt(control.variance + treatment.variance)
    z = diff / se if se > 0 else 0.0
    p = 2 * (1 - _N.cdf(abs(z)))

    # Relative lift by the delta method on the ratio treatment/control.
    rc, rt = control.value, treatment.value
    lift = rt / rc - 1
    lift_se = math.sqrt(treatment.variance / rc ** 2 + rt ** 2 * control.variance / rc ** 4)
    return Comparison(
        diff=diff, diff_ci=(diff - z_crit * se, diff + z_crit * se),
        lift=lift, lift_ci=(lift - z_crit * lift_se, lift + z_crit * lift_se),
        z=z, p_value=p,
    )


def msprt_lambda(diff: float, var_diff: float, tau2: float) -> float:
    """Mixture sequential probability ratio test (Johari, Pekelis and Walsh, 2017,
    "Peeking at A/B Tests"). The likelihood ratio of "effect drawn from N(0, tau2)"
    against "no effect", given an estimate diff with variance var_diff.

    Rejecting when this is >= 1/alpha keeps the false positive rate at or below
    alpha however often you look, which a normal p-value does not.
    """
    v = var_diff
    return math.sqrt(v / (v + tau2)) * math.exp(tau2 * diff ** 2 / (2 * v * (v + tau2)))


def always_valid_p(lambdas: list[float]) -> float:
    """p_t = min over looks so far of 1 / Lambda. It only ever goes down."""
    return min([1.0] + [1.0 / lam for lam in lambdas if lam > 0])


def sample_size_per_arm(baseline: float, min_lift: float, alpha: float = 0.05,
                        power: float = 0.80, variance_inflation: float = 1.0) -> int:
    """Impressions per arm for a two-sided two-proportion z-test.

    The textbook formula assumes every impression is independent. With repeat
    users the real variance is larger, so multiply by variance_inflation:
    (user-level SE / impression-level SE) squared, measured on past data or an
    A/A test. analyse() reports the observed value so you can check it.
    """
    p1 = baseline
    p2 = baseline * (1 + min_lift)
    z = _N.inv_cdf(1 - alpha / 2) + _N.inv_cdf(power)
    n = z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2
    return math.ceil(n * variance_inflation)


def variance_inflation(est: RatioEstimate) -> float:
    """Observed (delta-method variance) / (binomial variance) for one arm."""
    binomial = est.value * (1 - est.value) / est.impressions
    return est.variance / binomial if binomial > 0 else float("nan")


def srm_p_value(observed: list[int], weights: list[float]) -> float:
    """Sample ratio mismatch check: chi-square test (1 degree of freedom) of the
    user counts per arm against the configured split.

    A tiny p-value means the split itself is broken (a bug in assignment,
    logging, bots, a crashing arm), so the experiment's results can't be trusted
    whatever they say.
    """
    total = sum(observed)
    if total == 0:
        return 1.0
    expected = [total * w / sum(weights) for w in weights]
    chi2 = sum((o - e) ** 2 / e for o, e in zip(observed, expected))
    return math.erfc(math.sqrt(chi2 / 2))
