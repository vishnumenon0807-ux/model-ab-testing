"""Deterministic, sticky assignment of users to experiment arms.

hash(salt + user_id) -> bucket in [0, 10000) -> arm by cumulative weight.

No database lookup is needed: any server, at any time, computes the same arm
for the same user. Changing the salt reshuffles everyone, which is what you
want for a new experiment (otherwise the same users always land in
"treatment" across experiments and carry over effects from the last one).
"""

import hashlib

N_BUCKETS = 10_000


def bucket(salt: str, user_id: int | str) -> int:
    digest = hashlib.sha256(f"{salt}:{user_id}".encode()).hexdigest()
    return int(digest[:15], 16) % N_BUCKETS


def assign(salt: str, user_id: int | str, arms: list[tuple[str, float]]) -> str:
    """arms is [(name, weight), ...]; weights need not sum to 100."""
    total = sum(w for _, w in arms)
    b = bucket(salt, user_id)
    edge = 0.0
    for name, weight in arms:
        edge += weight / total * N_BUCKETS
        if b < edge:
            return name
    return arms[-1][0]
