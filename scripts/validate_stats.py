"""Check the statistics by running hundreds of simulated experiments where we
know the right answer.

  A/A runs (same model in both arms): any "significant" result is a false
    positive. The rate should be at most alpha (5%).
  A/B runs (popularity vs affinity, true lift +11.8%): the share of runs that
    detect it is the power, and 95% CIs should contain the true lift ~95% of
    the time.

It also shows two traps:
  peeking: checking a normal p-value every day and stopping at the first p < 0.05
  impression-level variance: pretending every impression is independent

This bypasses the HTTP service and runs vectorised, so it takes seconds.
Run from the project root:  python scripts/validate_stats.py --sims 500
"""

import argparse
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from abtest.models import build_models                        # noqa: E402
from abtest.stats import (compare, msprt_lambda, ratio_metric,  # noqa: E402
                          sample_size_per_arm)
from abtest.world import N_USERS, make_world, simulate_history  # noqa: E402

BASELINE, MIN_LIFT, ALPHA, POWER = 0.057, 0.10, 0.05, 0.80
VARIANCE_INFLATION = 1.2  # measured by running this script (see the "variance x" lines)
EARLY_STOP_ALPHA = 0.01   # spent on mSPRT early stopping; the rest goes to the final look
DAYS = 14


def run_one(models, probs, activity, rate, rng):
    """Simulate one 14-day experiment. Returns per-day cumulative per-user
    (clicks, impressions) for each arm."""
    control_model, treatment_model = models
    # Hashing 30,000 ids per run is slow, so use a random 50/50 split here.
    # tests/test_assignment.py checks the real hash split separately.
    in_treatment = rng.random(N_USERS) < 0.5
    clicks = np.zeros((2, DAYS, N_USERS))
    imps = np.zeros((2, DAYS, N_USERS))
    for d in range(DAYS):
        n = rng.poisson(rate * activity)
        users = np.repeat(np.arange(N_USERS), n)
        arm = in_treatment[users]
        items = np.empty(len(users), dtype=int)
        items[~arm] = control_model.recommend_many(users[~arm], rng)
        items[arm] = treatment_model.recommend_many(users[arm], rng)
        clicked = rng.random(len(users)) < probs[users, items]
        for a in (0, 1):
            m = arm == a
            imps[a, d] = np.bincount(users[m], minlength=N_USERS)
            clicks[a, d] = np.bincount(users[m], weights=clicked[m], minlength=N_USERS)
    return np.cumsum(clicks, axis=1), np.cumsum(imps, axis=1)


def estimates(clicks, imps, day):
    out = []
    for a in (0, 1):
        seen = imps[a, day] > 0
        out.append(ratio_metric(clicks[a, day][seen], imps[a, day][seen]))
    return out


def naive_p(ec, et):
    """Two-proportion z-test that treats every impression as independent."""
    p_pool = (ec.clicks + et.clicks) / (ec.impressions + et.impressions)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / ec.impressions + 1 / et.impressions))
    z = (et.value - ec.value) / se
    return 2 * (1 - NormalDist().cdf(abs(z))), se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=500)
    ap.add_argument("--check", action="store_true",
                    help="exit with an error if the service rule's false positive rate, "
                         "power or CI coverage is out of bounds (used in CI)")
    args = ap.parse_args()
    summary = {}

    world = make_world()
    log = simulate_history(world)
    models = build_models(log, world.item_category)
    pop, aff = models["popularity-v1"], models["affinity-v1"]
    probs = world.click_prob_matrix()

    # Ground truth lift, from the hidden probabilities.
    rng = np.random.default_rng(1)
    u = np.arange(N_USERS).repeat(30)
    w = world.user_activity[u]   # heavy users contribute more impressions
    true_c = np.average(probs[u, pop.recommend_many(u, rng)], weights=w)
    true_t = np.average(probs[u, aff.recommend_many(u, rng)], weights=w)
    true_lift = true_t / true_c - 1

    required = sample_size_per_arm(BASELINE, MIN_LIFT, ALPHA - EARLY_STOP_ALPHA, POWER,
                                   VARIANCE_INFLATION)
    rate = 2 * required / (N_USERS * DAYS)   # daily visits per user to hit the plan on day 14
    tau2 = (BASELINE * MIN_LIFT) ** 2
    print(f"True lift {true_lift:+.1%}. Planned {required} impressions per arm "
          f"(~{rate:.2f} visits per user per day for {DAYS} days, "
          f"variance inflation {VARIANCE_INFLATION}).")
    print(f"Running {args.sims} A/A and {args.sims} A/B experiments...\n")

    for label, pair in (("A/A", (pop, pop)), ("A/B", (pop, aff))):
        fixed_sig = naive_sig = peek_sig = seq_sig = hybrid_sig = covered = 0
        lifts, se_ratio = [], []
        for s in range(args.sims):
            clicks, imps = run_one(pair, probs, world.user_activity, rate, rng)
            lambdas, peeked = [], False
            for day in range(DAYS):
                ec, et = estimates(clicks, imps, day)
                k = compare(ec, et, ALPHA)
                lambdas.append(msprt_lambda(k.diff, ec.variance + et.variance, tau2))
                peeked |= k.p_value < ALPHA
            ec, et = estimates(clicks, imps, DAYS - 1)
            k = compare(ec, et, ALPHA)
            p_naive, se_naive = naive_p(ec, et)
            fixed_sig += k.p_value < ALPHA
            naive_sig += p_naive < ALPHA
            peek_sig += peeked
            seq_sig += max(lambdas) >= 1 / ALPHA
            # The rule the service uses: stop early if mSPRT clears 1/EARLY_STOP_ALPHA,
            # otherwise one fixed-horizon test at the planned size with what's left.
            hybrid_sig += (max(lambdas) >= 1 / EARLY_STOP_ALPHA
                           or k.p_value < ALPHA - EARLY_STOP_ALPHA)
            truth = 0.0 if label == "A/A" else true_lift
            covered += k.lift_ci[0] <= truth <= k.lift_ci[1]
            lifts.append(k.lift)
            se_ratio.append(math.sqrt(ec.variance + et.variance) / se_naive)

        n = args.sims
        summary[label] = {"service_rule": hybrid_sig / n, "coverage": covered / n}
        what = "false positive rate" if label == "A/A" else "power"
        print(f"{label}  ({what} unless noted)")
        print(f"  fixed-horizon test, one look on day {DAYS}:     {fixed_sig / n:6.1%}")
        print(f"  same, but impressions treated as independent: {naive_sig / n:6.1%}")
        print(f"  peeking daily, stop at first p < 0.05:        {peek_sig / n:6.1%}")
        print(f"  mSPRT, checked daily:                         {seq_sig / n:6.1%}")
        print(f"  service rule (mSPRT early stop + final test): {hybrid_sig / n:6.1%}")
        print(f"  95% CI contains the true lift:                {covered / n:6.1%}")
        print(f"  mean estimated lift: {np.mean(lifts):+.1%} (truth {truth:+.1%}); "
              f"user-level SE is {np.mean(se_ratio):.2f}x the impression-level SE "
              f"(variance x{np.mean(np.square(se_ratio)):.2f})\n")

    if args.check:
        # Bounds leave room for simulation noise at a few hundred runs.
        failures = []
        if summary["A/A"]["service_rule"] > 0.08:
            failures.append(f"A/A false positive rate {summary['A/A']['service_rule']:.1%} > 8%")
        if summary["A/B"]["service_rule"] < 0.65:
            failures.append(f"A/B power {summary['A/B']['service_rule']:.1%} < 65%")
        for label in ("A/A", "A/B"):
            if summary[label]["coverage"] < 0.90:
                failures.append(f"{label} CI coverage {summary[label]['coverage']:.1%} < 90%")
        if failures:
            print("FAILED: " + "; ".join(failures))
            sys.exit(1)
        print("Statistical checks passed.")


if __name__ == "__main__":
    main()
