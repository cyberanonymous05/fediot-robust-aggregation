"""Model-poisoning attacks on client updates (applied to flattened updates).

Every function maps the honest updates (n_h, d) the attacker can observe
(omniscient threat model, the standard strong setting) plus the attacker's own
honest update to a malicious update (d,).
"""
from __future__ import annotations

import numpy as np


def sign_flip(own, honest, scale=4.0, **_):
    """Scaled sign flip. A plain flip (scale 1) leaves the FedAvg mean positive
    when under 50% of clients attack, so a scale above 1 is the usual setting."""
    return -scale * own


def gaussian(own, honest, std=1.0, rng=None, **_):
    rng = rng or np.random.default_rng()
    return rng.normal(0.0, std * (honest.std() + 1e-12), size=own.shape)


def ipm(own, honest, eps=0.5, **_):
    """Inner product manipulation (Xie et al., 2019)."""
    return -eps * honest.mean(0)


def alie(own, honest, n_total=None, n_byz=None, **_):
    """A little is enough (Baruch et al., 2019): mean - z * std per coordinate."""
    n = n_total or len(honest)
    f = n_byz or max(1, int(0.2 * n))
    s = int(np.floor(n / 2 + 1) - f)
    p = (n - s) / n
    from scipy.stats import norm
    z = float(norm.ppf(min(max(p, 1e-6), 1 - 1e-6)))
    return honest.mean(0) - z * honest.std(0)


def min_max(own, honest, gamma_init=10.0, **_):
    """Min-Max (Shejwalkar and Houmansadr, NDSS 2021): the largest scaling along
    the negative-std direction that keeps max distance to any honest update below
    the largest honest-honest distance."""
    mu = honest.mean(0)
    direction = -honest.std(0)
    d_hh = max(np.linalg.norm(a - b) for a in honest for b in honest)
    lo, hi, best = 0.0, gamma_init, 0.0
    for _ in range(25):
        g = (lo + hi) / 2
        cand = mu + g * direction
        if max(np.linalg.norm(cand - h) for h in honest) <= d_hh:
            best, lo = g, g
        else:
            hi = g
    return mu + best * direction


def noise_cover(own, honest, noise_energy=0.0, margin=1.0, **_):
    """Adaptive attack against naive distance filters under mixed precision.

    The attacker sits in a low-bit tier and adds a poisoned shift whose squared
    size fits inside its expected quantization noise budget, so a distance test
    that does not subtract that budget cannot tell it from honest rounding error.
    """
    mu = honest.mean(0)
    direction = -mu / (np.linalg.norm(mu) + 1e-12)
    return own + direction * np.sqrt(max(noise_energy, 0.0)) * margin


def min_sum(own, honest, gamma_init=10.0, **_):
    """Min-Sum (Shejwalkar and Houmansadr, NDSS 2021): like Min-Max, but the sum of squared distances from the
    malicious update to all honest updates must stay below the largest such sum of any honest update."""
    mu = honest.mean(0)
    direction = -honest.std(0)
    sq = lambda x: float(((honest - x) ** 2).sum())
    bound = max(sq(h) for h in honest)
    lo, hi, best = 0.0, gamma_init, 0.0
    for _ in range(25):
        g = (lo + hi) / 2
        if sq(mu + g * direction) <= bound:
            best, lo = g, g
        else:
            hi = g
    return mu + best * direction


def fang_tm(own, honest, rng=None, glob=None, b=2.0, **_):
    """Full-knowledge attack on trimmed mean and median (Fang et al., USENIX Security 2020, Sec. 3.3), in model space:
    for every parameter j, with s_j the sign of the benign mean update, the attacker samples its parameter in
    [w_max, b*w_max] (w_max > 0) or [w_max, w_max/b] if s_j < 0, and in [w_min/b, w_min] (w_min > 0) or
    [b*w_min, w_min] otherwise; w_max/w_min are over the benign local models G + u_i. Returns the update."""
    rng = rng or np.random.default_rng()
    wl = glob[None, :] + honest
    wmax, wmin = wl.max(0), wl.min(0)
    down = honest.mean(0) < 0
    lo = np.where(down, wmax, np.where(wmin > 0, wmin / b, b * wmin))
    hi = np.where(down, np.where(wmax > 0, b * wmax, wmax / b), wmin)
    return lo + rng.random(len(lo)) * (hi - lo) - glob


ATTACKS = {"sign_flip": sign_flip, "gaussian": gaussian, "ipm": ipm, "alie": alie,
           "min_max": min_max, "noise_cover": noise_cover, "min_sum": min_sum, "fang_tm": fang_tm}


def flip_labels(y, n_classes, rng):
    """Label-flipping data attack: a fixed random class permutation."""
    perm = rng.permutation(n_classes)
    return perm[y]
