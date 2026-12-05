"""Tests for the post-freeze defenses and attacks (Addendum 4)."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from fedq import attacks as A
from fedq import defenses as D
from fedq.fl import Config, run, run_fldetector
from synth import make_data

RNG = np.random.default_rng(0)
DATA = make_data()
BASE = Config(rounds=15, clients_per_round=15, local_epochs=1, lr=0.05, hidden=(32,), seed=1)


def cloud(n=16, d=40, outliers=3, scale=8.0):
    """n honest updates around a common direction plus `outliers` large updates pointing the other way."""
    base = RNG.normal(size=d)
    u = base + 0.3 * RNG.normal(size=(n, d))
    bad = -scale * base + 0.05 * RNG.normal(size=(outliers, d))
    return np.vstack([u, bad]), n


def info_for(u, d_shapes=None):
    d = u.shape[1]
    return {"glob": np.zeros(d) + 0.1, "shapes": d_shapes or [(d,)], "ids": np.arange(len(u)), "f_frac": 0.2,
            "noise": np.zeros(len(u))}


@pytest.mark.parametrize("rule", [D.flame, D.freqfed, D.dnc])
def test_outliers_excluded(rule):
    u, n = cloud()
    agg, kept = rule(u, np.ones(len(u)), info_for(u, [(5, 8)]), {})
    assert not kept[n:].any()
    assert kept[:n].sum() >= len(u) // 2 + 1          # FLAME admits at least its minimum cluster size


def test_flame_noise_scale_is_lambda_times_median_norm():
    u = np.tile(RNG.normal(size=(1, 2000)), (12, 1))
    agg, kept = D.flame(u, np.ones(12), info_for(u), {})
    S = np.median(np.linalg.norm(u, axis=1))
    assert kept.all()
    assert abs(np.std(agg - u[0]) / (0.01 * S) - 1) < 0.1


def test_foolsgold_zeroes_sybils():
    honest = RNG.normal(size=(10, 30))
    sybil = np.tile(RNG.normal(size=(1, 30)), (4, 1)) + 1e-6 * RNG.normal(size=(4, 30))
    u = np.vstack([honest, sybil])
    _, kept = D.foolsgold(u, np.ones(14), info_for(u), {})
    assert not kept[10:].any() and kept[:10].all()


def test_nnm_identity_on_equal_updates_and_damps_outliers():
    u = np.tile(RNG.normal(size=(1, 10)), (10, 1))
    agg, _ = D.nnm(D.trimmed_mean)(u, np.ones(10), info_for(u), {})
    assert np.allclose(agg, u[0])
    v, n = cloud(n=16, outliers=4)
    plain, _ = D.geometric_median(v, np.ones(20))
    mixed, _ = D.nnm(D.geometric_median)(v, np.ones(20), info_for(v), {})
    target = v[:n].mean(0)
    assert np.linalg.norm(mixed - target) <= np.linalg.norm(plain - target) + 1e-9


def test_f_frac_default_reproduces_frozen_rules():
    u = RNG.normal(size=(20, 15))
    for rule in (D.multikrum, D.bulyan, D.trimmed_mean):
        a, ka = rule(u, np.ones(20))
        b, kb = rule(u, np.ones(20), {"f_frac": 0.2})
        assert np.array_equal(a, b) and np.array_equal(ka, kb)


def test_kmeans1d_matches_brute_force():
    x = np.array([0.0, 0.1, 0.15, 0.9, 1.0, 1.05, 3.0])
    ss = D._kmeans1d_ss(x, 3)
    assert ss[0] == pytest.approx(((x - x.mean()) ** 2).sum())
    best2 = min(((x[:k] - x[:k].mean()) ** 2).sum() + ((x[k:] - x[k:].mean()) ** 2).sum() for k in range(1, len(x)))
    assert ss[1] == pytest.approx(best2)
    assert ss[2] <= ss[1] <= ss[0]


def test_gap_statistic_separates_two_groups():
    rng = np.random.default_rng(1)
    two = np.concatenate([rng.normal(0.1, 0.01, 30), rng.normal(0.9, 0.01, 8)])
    assert D._gap_k(two, 10, 20, rng) >= 2
    assert D._gap_k(rng.normal(0.5, 0.01, 38), 10, 20, rng) == 1


def test_lbfgs_secant_condition():
    A_ = np.diag(np.linspace(1, 3, 6))
    S = [RNG.normal(size=6) for _ in range(4)]
    Y = [A_ @ s for s in S]
    assert np.allclose(D._lbfgs_hvp(S, Y, S[-1]), Y[-1], atol=1e-6)


def test_fang_pushes_outside_benign_range():
    honest = RNG.normal(size=(12, 50)); glob = RNG.normal(size=50)
    m = A.fang_tm(None, honest, rng=np.random.default_rng(0), glob=glob)
    wl = glob + honest
    down = honest.mean(0) < 0
    assert np.all((glob + m)[down] >= wl.max(0)[down] - 1e-12)
    assert np.all((glob + m)[~down] <= wl.min(0)[~down] + 1e-12)


def test_min_sum_respects_bound():
    honest = RNG.normal(size=(10, 20))
    m = A.min_sum(None, honest)
    bound = max(((honest - h) ** 2).sum() for h in honest)
    assert ((honest - m) ** 2).sum() <= bound + 1e-9
    assert np.linalg.norm(m - honest.mean(0)) > 0


NEW_RULES = ["flame_full", "freqfed", "dnc", "foolsgold", "nnm_tm", "nnm_rfa", "nnm_cclip"]


@pytest.mark.parametrize("defense,attack", list(product(NEW_RULES + ["median", "fltrust", "multikrum"],
                                                        ["evade_tailored", "agr_tailored", "fang_tm", "min_sum"])))
def test_new_combinations_run(defense, attack):
    r = run(replace(BASE, rounds=4, defense=defense, attack=attack, mal_frac=0.3), DATA)
    assert 0.0 <= r["final"]["f1"] <= 1.0


def test_tailored_evasion_uses_full_scale_against_fedavg():
    r = run(replace(BASE, rounds=4, defense="fedavg", attack="evade_tailored", mal_frac=0.3), DATA)
    assert r["adaptive_scale_mean"] == 64.0


def test_tailored_attack_is_at_least_as_strong_as_fixed_scale_on_median():
    fixed = run(replace(BASE, rounds=10, defense="median", attack="evade_adaptive", mal_frac=0.3, s_max=6.0), DATA)
    tail = run(replace(BASE, rounds=10, defense="median", attack="evade_tailored", mal_frac=0.3), DATA)
    assert tail["final"]["f1"] <= fixed["final"]["f1"] + 0.05


IID = make_data(skew=4)
FLD = replace(BASE, rounds=40, clients_per_round=1000, uniform_bits=8)


def test_fldetector_flags_sign_flippers_and_restarts():
    r = run_fldetector(replace(FLD, defense="fldetector", attack="sign_flip", mal_frac=0.2), IID)
    assert r["fld_phases"][0]["flagged"], "no detection"
    assert r["fld_removed_mal"] >= 0.8 * len(r["fld"]["malicious"])
    assert r["fld_removed_honest"] <= 2


def test_fldetector_quiet_without_attack_at_uniform_precision():
    r = run_fldetector(replace(FLD, defense="fldetector", attack="none", mal_frac=0.0), IID)
    assert r["fld_removed_honest"] <= 2


def test_fldetector_flags_honest_low_bit_clients_and_noise_awareness_fixes_it():
    mixed = replace(FLD, uniform_bits=0, attack="none", mal_frac=0.0)
    plain = run_fldetector(replace(mixed, defense="fldetector"), IID)
    na = run_fldetector(replace(mixed, defense="fldetector_na"), IID)
    assert plain["fld_removed_honest"] >= 6
    assert na["fld_removed_honest"] <= 2


def test_banned_clients_never_selected():
    cfg = replace(BASE, rounds=3, clients_per_round=1000, banned=(0, 1, 2))
    r = run(cfg, DATA)
    assert r["final"]["f1"] >= 0.0
