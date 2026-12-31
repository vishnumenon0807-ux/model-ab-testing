from abtest.assignment import assign, bucket
from abtest.stats import srm_p_value

ARMS = [("control", 50), ("treatment", 50)]


def test_sticky():
    first = [assign("exp-1", u, ARMS) for u in range(1000)]
    again = [assign("exp-1", u, ARMS) for u in range(1000)]
    assert first == again


def test_split_matches_weights():
    arms = [assign("exp-1", u, ARMS) for u in range(50_000)]
    n_t = arms.count("treatment")
    assert srm_p_value([50_000 - n_t, n_t], [50, 50]) > 0.001


def test_uneven_weights():
    arms = [assign("exp-2", u, [("control", 90), ("treatment", 10)]) for u in range(50_000)]
    share = arms.count("treatment") / len(arms)
    assert 0.09 < share < 0.11


def test_new_salt_reshuffles_users():
    a = [assign("exp-1", u, ARMS) for u in range(5000)]
    b = [assign("exp-2", u, ARMS) for u in range(5000)]
    agreement = sum(x == y for x, y in zip(a, b)) / len(a)
    assert 0.45 < agreement < 0.55   # independent, not the same split again


def test_bucket_range():
    assert all(0 <= bucket("s", u) < 10_000 for u in range(2000))
