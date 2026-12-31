"""The answer key: each model's true click-through rate, computed from the
hidden click probabilities. A real company can't do this. We use it later to
check whether the A/B test reached the right conclusion.

Run from the project root:  python scripts/ground_truth.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from abtest.models import CategoryAffinityModel, PopularityModel  # noqa: E402
from abtest.world import N_USERS, make_world, simulate_history     # noqa: E402

DRAWS_PER_USER = 30


def true_ctr(model, world, rng) -> float:
    """Average click probability over impressions. Users who visit more often
    contribute more impressions, so each user is weighted by their activity."""
    probs = world.click_prob_matrix()
    users = np.arange(N_USERS).repeat(DRAWS_PER_USER)
    items = model.recommend_many(users, rng)
    return float(np.average(probs[users, items], weights=world.user_activity[users]))


def main():
    world = make_world()
    log = simulate_history(world)
    rng = np.random.default_rng(0)

    a = PopularityModel(log)
    b = CategoryAffinityModel(log, world.item_category)

    ctr_a = true_ctr(a, world, rng)
    ctr_b = true_ctr(b, world, rng)

    print(f"Historical log: {int(log.item_views.sum())} views, "
          f"{int(log.item_clicks.sum())} clicks "
          f"(CTR {log.item_clicks.sum() / log.item_views.sum():.2%})")
    print(f"A  {a.name:<15} true CTR {ctr_a:.3%}")
    print(f"B  {b.name:<15} true CTR {ctr_b:.3%}")
    print(f"True relative lift of B over A: {(ctr_b - ctr_a) / ctr_a:+.1%}")


if __name__ == "__main__":
    main()
