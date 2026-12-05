"""Tests for BOBA (Addendum 8, src/fedq/defenses.py)."""
import numpy as np

from fedq import defenses as D


def setup(c=3, d=50, n_honest=16, n_byz=4, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(c, d))                                   # one update per class
    mix = rng.dirichlet(np.ones(c) * 0.5, size=n_honest)          # label-skewed honest clients
    honest = mix @ g + 0.01 * rng.normal(size=(n_honest, d))
    byz = 20.0 * rng.normal(size=(n_byz, d))                      # far from the honest simplex
    u = np.vstack([honest, byz])
    info = {"root_update": g + 0.01 * rng.normal(size=g.shape), "f_frac": 0.2}
    return u, info, honest, n_honest


def test_boba_weakens_outliers_and_keeps_honest():
    """Off-subspace attackers are projected (weakened) rather than always dropped, as in the paper's Sec. 4."""
    u, info, honest, nh = setup()
    agg, kept = D.boba(u, np.ones(len(u)), info, {})
    assert kept[:nh].sum() >= nh - 2
    err = np.linalg.norm(agg - honest.mean(0))
    assert err < 0.2 * np.linalg.norm(u.mean(0) - honest.mean(0))


def test_boba_drops_updates_outside_the_simplex():
    """An update on the subspace but far outside the simplex (coefficients 5, -4, 0) is dropped in stage 2."""
    u, info, honest, nh = setup()
    g = info["root_update"]
    u[nh:] = 5 * g[0] - 4 * g[1]
    agg, kept = D.boba(u, np.ones(len(u)), info, {})
    assert not kept[nh:].any() and kept[:nh].sum() >= nh - 2


def test_boba_binary_task():
    u, info, honest, nh = setup(c=2)
    agg, kept = D.boba(u, np.ones(len(u)), info, {})
    assert not kept[nh:].any() and np.isfinite(agg).all()


def test_boba_drops_diverged_update():
    u, info, _, nh = setup()
    u[0] = np.nan
    agg, kept = D.boba(u, np.ones(len(u)), info, {})
    assert np.isfinite(agg).all() and not kept[0]
