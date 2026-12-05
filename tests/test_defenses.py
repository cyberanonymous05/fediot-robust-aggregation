import numpy as np
import pytest

from fedq import defenses as D
from fedq.trust import NoiseAwareTrust


def honest_updates(n=20, d=500, seed=0, scale=0.1):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=d)
    return base + scale * rng.normal(size=(n, d)), base


@pytest.mark.parametrize("name", ["fedavg", "median", "trimmed_mean", "multikrum", "cclip", "rfa"])
def test_no_attack_close_to_fedavg(name):
    u, base = honest_updates()
    w = np.ones(len(u))
    ref, _ = D.fedavg(u, w)
    agg, kept = getattr(D, {"cclip": "centered_clipping", "rfa": "geometric_median"}.get(name, name))(u, w, {}, {})
    assert np.linalg.norm(agg - ref) / np.linalg.norm(ref) < 0.05
    assert kept.sum() >= 10


def test_fedavg_is_broken_by_large_outliers_but_median_is_not():
    u, base = honest_updates()
    u[:4] = -50 * base
    w = np.ones(len(u))
    assert np.linalg.norm(D.fedavg(u, w)[0] - base) > 5
    assert np.linalg.norm(D.median(u, w)[0] - base) < 0.1 * np.linalg.norm(base)


def test_fltrust_ignores_opposed_updates():
    u, base = honest_updates()
    u[:5] = -base
    agg, kept = D.fltrust(u, np.ones(len(u)), {"root_update": base})
    assert not kept[:5].any()
    assert np.linalg.norm(agg - base) / np.linalg.norm(base) < 0.2


def test_noise_aware_score_has_equal_false_positive_rate_across_bitwidths():
    """Honest clients at 4 and 8 bits: naive score flags the 4-bit ones, noise-aware does not."""
    from fedq.quant import flatten, noise_energy, quantize_update, unflatten
    rng = np.random.default_rng(0)
    d, n = 4000, 40
    base = rng.normal(size=d) * 0.5
    shapes = [(80, 50)]
    sizes = [4000]
    n_low = 6
    bits = np.array([2] * n_low + [8] * (n - n_low))
    flagged = {True: np.zeros(n), False: np.zeros(n)}
    reps = 30
    for rep in range(reps):
        raw = base + 0.2 * rng.normal(size=(n, d))
        deq, noise = [], []
        for i in range(n):
            lay, steps, _ = quantize_update(unflatten(raw[i], shapes), [int(bits[i])])
            deq.append(flatten(lay)); noise.append(noise_energy(sizes, steps))
        deq, noise = np.stack(deq), np.array(noise)
        for aware in (True, False):
            t = NoiseAwareTrust(noise_aware=aware, n_clients=n)
            z = t.scores(deq, noise)
            flagged[aware] += z > 3.0
    low_aware = flagged[True][:n_low].sum() / (n_low * reps)
    high_aware = flagged[True][n_low:].sum() / ((n - n_low) * reps)
    low_naive = flagged[False][:n_low].sum() / (n_low * reps)
    assert low_naive > 0.5                          # naive filter punishes low-bit honest clients
    assert abs(low_aware - high_aware) < 0.03       # noise-aware: same rate at both bit-widths


def test_trust_downweights_persistent_attacker_and_keeps_honest():
    u, base = honest_updates(n=20, seed=3)
    n = len(u)
    t = NoiseAwareTrust(n_clients=n)
    noise = np.zeros(n)
    ids = np.arange(n)
    for r in range(8):
        uu = u + 0.02 * np.random.default_rng(r).normal(size=u.shape)
        uu[:4] = -3 * base
        agg, kept, T, z = t.aggregate(uu, np.ones(n), ids, noise)
    assert not kept[:4].any()
    assert kept[4:].mean() > 0.9
    assert np.linalg.norm(agg - base) / np.linalg.norm(base) < 0.2


def test_cusum_catches_slow_drift():
    d, n = 300, 20
    rng = np.random.default_rng(5)
    base = rng.normal(size=d)
    t = NoiseAwareTrust(n_clients=n, cusum_h=6.0, tau=0.0)  # tau=0 so only CUSUM can flag
    ids = np.arange(n)
    hit_round = None
    for r in range(40):
        u = base + 0.1 * rng.normal(size=(n, d))
        u[0] += 0.045 * np.sign(base) * 1.0   # small constant shift on client 0
        t.aggregate(u, np.ones(n), ids, np.zeros(n))
        if t.flagged[0] and hit_round is None:
            hit_round = r
    assert hit_round is not None and hit_round < 40
    assert not t.flagged[1:].any()
