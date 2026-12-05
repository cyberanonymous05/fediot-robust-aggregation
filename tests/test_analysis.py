import numpy as np
import pandas as pd

from fedq.analysis import boot_ci, friedman_ranks, holm, paired


def test_holm_matches_known_values():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_paired_detects_shift_and_ignores_noise():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(12):
        base = rng.normal(0.8, 0.02)
        rows += [dict(dataset="d", task="t", seed=s, cond="a", f1=base + 0.1 + rng.normal(0, 0.005)),
                 dict(dataset="d", task="t", seed=s, cond="b", f1=base),
                 dict(dataset="d", task="t", seed=s, cond="c", f1=base + rng.normal(0, 0.005))]
    df = pd.DataFrame(rows)
    ab, bc = paired(df, "cond", "a", "b", "f1"), paired(df, "cond", "b", "c", "f1")
    assert ab["mean"] > 0.09 and ab["p"] < 0.01 and ab["lo"] > 0.08
    assert abs(bc["mean"]) < 0.01 and bc["p"] > 0.05


def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(1).normal(1.0, 0.2, size=40)
    lo, hi = boot_ci(x)
    assert lo < x.mean() < hi


def test_friedman_ranks_order():
    rng = np.random.default_rng(2)
    rows = []
    for s in range(10):
        for d, off in (("x", 0.0), ("y", 0.1), ("z", 0.2)):
            rows.append(dict(dataset="d", task="t", seed=s, bits="b", attack="a", frac=0.2, defense=d,
                             f1=0.5 + off + rng.normal(0, 0.01)))
    ranks, info = friedman_ranks(pd.DataFrame(rows), "f1", "defense")
    assert list(ranks.index) == ["z", "y", "x"] and info["p"] < 0.01
