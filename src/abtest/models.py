"""Two deliberately simple recommenders. Each picks one item to feature for a user.

Both learn only from the historical log and the catalogue (item categories).
Neither sees the hidden user tastes.
"""

import numpy as np

from .world import HistoricalLog


class PopularityModel:
    """Control (A): show one of the top-k items by historical click-through rate."""

    name = "popularity-v1"

    def __init__(self, log: HistoricalLog, top_k: int = 10):
        self.candidates = np.argsort(log.item_ctr())[::-1][:top_k]

    def recommend(self, user_id: int, rng: np.random.Generator) -> int:
        return int(rng.choice(self.candidates))

    def recommend_many(self, user_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Vectorised version, used by the offline simulations."""
        return rng.choice(self.candidates, size=len(user_ids))


class CategoryAffinityModel:
    """Treatment (B): find the category the user viewed most, then show one of
    the top-k items in that category."""

    name = "affinity-v1"

    def __init__(self, log: HistoricalLog, item_category: np.ndarray, top_k: int = 3):
        ctr = log.item_ctr()
        n_categories = int(item_category.max()) + 1
        top = []
        for c in range(n_categories):
            items = np.where(item_category == c)[0]
            ranked = items[np.argsort(ctr[items])[::-1]]
            top.append(ranked[:top_k])
        # Pad to a rectangle so recommend_many can index it in one go.
        width = max(len(t) for t in top)
        self.top_in_category = np.array([np.resize(t, width) for t in top])
        self.favourite = np.array([
            np.bincount(item_category[h], minlength=n_categories).argmax()
            for h in log.user_history
        ])

    def recommend(self, user_id: int, rng: np.random.Generator) -> int:
        row = self.top_in_category[self.favourite[user_id]]
        return int(rng.choice(row))

    def recommend_many(self, user_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        cols = rng.integers(0, self.top_in_category.shape[1], size=len(user_ids))
        return self.top_in_category[self.favourite[user_ids], cols]


def build_models(log: HistoricalLog, item_category: np.ndarray) -> dict:
    """The model registry for this project: name -> loaded model."""
    models = [PopularityModel(log), CategoryAffinityModel(log, item_category)]
    return {m.name: m for m in models}
