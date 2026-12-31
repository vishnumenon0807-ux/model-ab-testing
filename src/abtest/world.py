"""The simulated world: a product catalogue, users with hidden tastes, and a click model.

In a real company you never see how users truly behave. Here we do, which means
we can check later whether the A/B test reached the right answer.
"""

from dataclasses import dataclass

import numpy as np

N_CATEGORIES = 5
N_ITEMS = 60
N_USERS = 30_000
HISTORY_LEN = 8          # items each user viewed before the experiment started

BASE_APPEAL_MEAN = -3.7  # log-odds of a click on an average item for an average user
BASE_APPEAL_SD = 0.35
PREF_WEIGHT = 1.1        # how much a user's taste for a category raises their click chance
USER_BIAS_SD = 0.8       # some users click far more than others, whatever they're shown
ACTIVITY_SIGMA = 0.8     # some users visit far more often than others (lognormal)


@dataclass
class World:
    item_category: np.ndarray   # (N_ITEMS,) category of each item
    item_appeal: np.ndarray     # (N_ITEMS,) base log-odds of a click
    user_pref: np.ndarray       # (N_USERS, N_CATEGORIES) hidden tastes, each row sums to 1
    user_bias: np.ndarray       # (N_USERS,) hidden extra log-odds of clicking anything
    user_activity: np.ndarray   # (N_USERS,) relative visit rate, mean 1

    def click_prob(self, user_id: int, item_id: int) -> float:
        """True probability that this user clicks this item. Models never see this."""
        cat = self.item_category[item_id]
        logit = (self.item_appeal[item_id] + PREF_WEIGHT * self.user_pref[user_id, cat]
                 + self.user_bias[user_id])
        return float(1.0 / (1.0 + np.exp(-logit)))

    def respond(self, user_id: int, item_id: int, rng: np.random.Generator) -> bool:
        """Simulate one impression: does the user click?"""
        return bool(rng.random() < self.click_prob(user_id, item_id))

    def click_prob_matrix(self) -> np.ndarray:
        """(N_USERS, N_ITEMS) matrix of true click probabilities, for fast simulation."""
        logits = (self.item_appeal[None, :] + PREF_WEIGHT * self.user_pref[:, self.item_category]
                  + self.user_bias[:, None])
        return 1.0 / (1.0 + np.exp(-logits))


def make_world(seed: int = 42) -> World:
    rng = np.random.default_rng(seed)
    item_category = rng.integers(0, N_CATEGORIES, size=N_ITEMS)
    item_appeal = rng.normal(BASE_APPEAL_MEAN, BASE_APPEAL_SD, size=N_ITEMS)
    user_pref = rng.dirichlet(np.ones(N_CATEGORIES), size=N_USERS)
    user_bias = rng.normal(0.0, USER_BIAS_SD, size=N_USERS)
    activity = rng.lognormal(0.0, ACTIVITY_SIGMA, size=N_USERS)
    return World(item_category, item_appeal, user_pref, user_bias, activity / activity.mean())


@dataclass
class HistoricalLog:
    """What the company knows before the experiment: past views and clicks."""
    user_history: list[np.ndarray]  # item ids each user viewed
    item_views: np.ndarray          # (N_ITEMS,)
    item_clicks: np.ndarray         # (N_ITEMS,)

    def item_ctr(self, prior_views: float = 50.0) -> np.ndarray:
        """Click-through rate per item, smoothed towards the overall rate so
        rarely viewed items don't get extreme values."""
        overall = self.item_clicks.sum() / self.item_views.sum()
        return (self.item_clicks + prior_views * overall) / (self.item_views + prior_views)


def simulate_history(world: World, seed: int = 7) -> HistoricalLog:
    """Users browse before the experiment. They tend to view items from
    categories they like, so their history leaks a noisy signal of taste."""
    rng = np.random.default_rng(seed)
    views = np.zeros(N_ITEMS)
    clicks = np.zeros(N_ITEMS)
    history = []
    for u in range(N_USERS):
        weights = world.user_pref[u, world.item_category] + 0.05
        weights /= weights.sum()
        items = rng.choice(N_ITEMS, size=HISTORY_LEN, p=weights)
        history.append(items)
        for i in items:
            views[i] += 1
            clicks[i] += world.respond(u, int(i), rng)
    return HistoricalLog(history, views, clicks)
