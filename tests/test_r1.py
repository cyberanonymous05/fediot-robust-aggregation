"""Revision R1: final gate (Proposition 1 for the deployed update, any removal cap), rank threshold of the CVA-P basis, r-gate
(Proposition 2), family groups, model-agnostic losses, the optimisation attacker's budget, server-row sources."""
import numpy as np
import pytest
import torch

from fedq import generic as G, optattack as OA, projected as P, validated as V
from fedq.fl import Config, get_params, heldout_devices, make_model, run
from fedq.quant import flatten
from test_cva import setup
from synth import make_data


def deployed_stat(out, info, state, tail=1.0, z_groups=None):
    x, y = state["root_xy"]
    g = z_groups if z_groups is not None else y
    glob = np.asarray(info["glob"], float)
    l0 = V.loss_rows(info, glob[None, :], x, y)[0]
    d = V.loss_rows(info, (glob + out)[None, :], x, y) - l0[None, :]
    return (P.tail_z(d, g, np.unique(g), tail) if tail < 1 else V._class_z(d, g, np.unique(g))[0])[0]


def mixed_updates(seed, update, yt):
    rng = np.random.default_rng(seed)
    good = [update(yt, s=i) for i in range(3)]
    bad = [update(1 - yt, s=20 + i) for i in range(6)]
    noise = [rng.normal(size=good[0].shape) * s for s in (0.05, 1.0, 10.0)]
    u = np.stack(good + bad + noise)
    u[-1, 0] = np.nan
    return u


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("cap", [0.1, 0.5, 0.8, 1.0])
def test_final_gate_covers_the_deployed_update_for_any_cap(seed, cap):
    xt, yt, update, info, state = setup(seed=seed)
    u = mixed_updates(seed, update, yt)
    r = np.asarray(info["root_update"], float)
    out, S = V.cva(u, np.ones(len(u)), dict(info), state, mode="abs", z=-0.5, anchor=2.0, max_peel=cap, final=1)
    assert np.isfinite(out).all()
    assert np.allclose(out, r) or deployed_stat(out, info, state) <= -0.5


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("cap", [0.1, 0.8])
def test_final_gate_cvap(seed, cap):
    xt, yt, update, info, state = setup(seed=seed)
    u = mixed_updates(seed, update, yt)
    r = np.asarray(info["root_update"], float)
    out, S = P.cvap(u, np.ones(len(u)), dict(info), state, lam=0.0, tail=0.5, z=0.0, ew=1.0, max_peel=cap, final=1, rank_tol=1e-10)
    assert np.allclose(out, r) or deployed_stat(out, info, state, tail=0.5) <= 0.0


def test_without_final_gate_a_binding_cap_can_deploy_a_violation():
    """The submitted rule (final=0) can deploy an update that violates the gate when the cap binds; the final gate cannot."""
    seen = 0
    for seed in range(10):
        xt, yt, update, info, state = setup(seed=seed)
        u = mixed_updates(seed, update, yt)
        out0, _ = V.cva(u, np.ones(len(u)), dict(info), state, mode="abs", z=-0.5, anchor=2.0, max_peel=0.1)
        seen += deployed_stat(out0, info, state) > -0.5
    assert seen > 0


def test_rgate_deploys_zero_when_the_server_update_fails():
    xt, yt, update, info, state = setup(seed=0)
    info = dict(info)
    info["root_update"] = -10 * np.asarray(info["root_update"], float)          # a server update that hurts every class
    u = np.stack([update(1 - yt, s=i) for i in range(4)])
    out, S = V.cva(u, np.ones(4), info, state, mode="abs", z=-0.5, anchor=2.0, max_peel=1.0, final=1, rgate=1)
    assert not out.any() and not S.any()


def test_rank_threshold_drops_dependent_gradients():
    torch.manual_seed(0)
    m = make_model(6, 2, (5, 4)).double()
    th = flatten(get_params(m)); shapes = [tuple(p.shape) for p in m.parameters()]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(10, 6)); x = np.vstack([x, x[:4]]); y = np.array([0, 1] * 5 + [0, 1, 0, 1])    # 4 duplicated rows
    r = -0.05 * P.row_grads(th, shapes, x, y).mean(0)
    info, state, out = {"glob": th, "shapes": shapes, "root_update": r}, {"root_xy": (x, y)}, {}
    Qqr = P.basis(info, state)
    Qsv = P.basis(info, state, rank_tol=1e-10, out=out)
    assert Qqr.shape[1] == 15 and Qsv.shape[1] == out["rank"] <= 11
    assert np.allclose(Qsv.T @ Qsv, np.eye(Qsv.shape[1]), atol=1e-8)


def test_family_groups_change_what_the_gate_tests():
    xt, yt, update, info, state = setup(seed=1)
    x, y = state["root_xy"]
    groups = np.where(y == 0, 0, 1 + (np.arange(len(y)) % 3))                     # attack class split into three families
    st = dict(state, root_groups=groups)
    u = np.stack([update(yt, s=i) for i in range(4)])
    out, S = P.cvap(u, np.ones(4), dict(info), st, lam=0.0, tail=0.5, z=0.0, ew=1.0, final=1)
    r = np.asarray(info["root_update"], float)
    assert np.allclose(out, r) or deployed_stat(out, info, st, tail=0.5, z_groups=groups) <= 0.0


def test_tail_statistic_handles_a_one_row_group():
    d = np.array([[0.1, -0.2, -0.1, 0.3]]); y = np.array([0, 0, 0, 1])
    assert np.isfinite(P.tail_z(d, y, np.array([0, 1]), 0.5)).all()


@pytest.mark.parametrize("arch", ["cnn1d", "gru"])
def test_generic_models_give_finite_losses_and_matching_gradients(arch):
    torch.manual_seed(0)
    m = G.make(arch, 12, 3)
    f = G.Functional(m)
    th = flatten(get_params(m))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 12)); y = rng.integers(0, 3, 5)
    L = f.loss_rows(np.stack([th, th]), x, y)
    g = f.row_grads(th, x, y)
    assert L.shape == (2, 5) and np.isfinite(L).all() and g.shape == (5, th.size)
    e = np.zeros_like(th); e[3] = 1e-6
    fd = (f.loss_rows((th + e)[None], x[:1], y[:1]) - f.loss_rows((th - e)[None], x[:1], y[:1]))[0, 0] / 2e-6
    assert abs(fd - g[0, 3]) < 1e-5


def test_generic_matches_mlp_numpy_path():
    torch.manual_seed(0)
    m = make_model(8, 2, (6, 4))
    f = G.Functional(m)
    th = flatten(get_params(m)); shapes = [p.shape for p in m.parameters()]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7, 8)); y = rng.integers(0, 2, 7)
    assert np.allclose(f.loss_rows(th[None], x, y), V._ce_rows(th[None], shapes, x, y), atol=1e-12)
    assert np.allclose(f.row_grads(th, x, y), P.row_grads(th, shapes, x, y), atol=1e-12)


@pytest.mark.parametrize("budget", [1, 5, 17])
def test_optimiser_spends_exactly_its_budget(budget):
    rng = np.random.default_rng(0)
    d = 30
    raw = rng.normal(size=(6, d)); honest = raw[:3]
    calls = []

    def pipe(r2):
        calls.append(1)
        return r2.mean(0)

    target = rng.normal(size=d)
    loss = lambda A: ((A - target) ** 2).sum(1)
    out, best = OA.optimise(budget, raw, np.array([3, 4, 5]), honest, rng.normal(size=d), None, pipe, loss, {}, None, rng, ("t", budget))
    assert len(calls) == budget and out.shape == raw.shape
    assert best <= loss(raw.mean(0)[None])[0] + 1e-12


def test_server_row_sources_and_heldout_devices():
    data = make_data()
    for i, c in enumerate(data["clients"]):                                       # fine labels and devices as in the real loaders
        for k in ("train", "val", "test"):
            c["yf_" + k] = c["y_" + k].clone()
        c["device"] = i // 3
    for kw in ({"root_source": "val"}, {"root_seeded": True, "root_per_class": 5}, {"root_drop_fine": 1}, {"root_stratify": "fine", "gate_groups": "fine"}):
        res = run(Config(dataset="synth", rounds=2, defense="cvap:lam=0,tail=0.5,z=0,ew=1,final=1,rank_tol=1e-10", **kw), data)
        assert np.isfinite(res["final"]["f1"]) and "diag" in res
    hd = heldout_devices(data, 5)
    if hd is not None:
        res = run(Config(dataset="synth", rounds=2, defense="cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8,final=1", heldout=1,
                         root_source="heldout", root_per_class=5), data)
        assert set(res["heldout_devices"]) == set(hd)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("fz", [0.0, -0.5])
def test_final_gate_with_its_own_statistic(seed, fz):
    """CVA-P-F with a mean-class final gate (fq=1): the deployed update is r or passes that gate, whatever the loop's tail gate did."""
    xt, yt, update, info, state = setup(seed=seed)
    u = mixed_updates(seed, update, yt)
    r = np.asarray(info["root_update"], float)
    inf = dict(info); inf["diag"] = {}
    out, S = P.cvap(u, np.ones(len(u)), inf, state, lam=0.0, tail=0.5, z=0.0, ew=1.0, max_peel=0.8, final=1, rank_tol=1e-10, fq=1, fz=fz)
    assert np.allclose(out, r) or deployed_stat(out, info, state) <= fz
    assert "fstat_out" in inf["diag"] and "mstat_out" in inf["diag"]
    assert inf["diag"]["fviolates"] is False or inf["diag"]["deployed_r"]


def test_cva_final_threshold_override():
    xt, yt, update, info, state = setup(seed=2)
    u = mixed_updates(2, update, yt)
    r = np.asarray(info["root_update"], float)
    out, S = V.cva(u, np.ones(len(u)), dict(info), state, mode="abs", z=-0.5, anchor=2.0, max_peel=0.8, final=1, fz=0.0)
    assert np.allclose(out, r) or deployed_stat(out, info, state) <= 0.0


def test_dropout_keeps_attackers_and_changes_only_participation():
    data = make_data()
    base = run(Config(dataset="synth", rounds=3, defense="fedavg"), data)
    same = run(Config(dataset="synth", rounds=3, defense="fedavg", drop_tier=()), data)
    drop = run(Config(dataset="synth", rounds=3, defense="fedavg", drop_tier=(0.9, 0.9, 0.9)), data)
    assert base["final"]["f1"] == same["final"]["f1"]
    assert np.isfinite(drop["final"]["f1"])


@pytest.mark.parametrize("seed", range(4))
def test_final_gate_relative_to_server_update(seed):
    """fref=1: the deployed update is r, or no class is worse than under r by more than fz standard errors."""
    xt, yt, update, info, state = setup(seed=seed)
    u = mixed_updates(seed, update, yt)
    r = np.asarray(info["root_update"], float)
    out, S = P.cvap(u, np.ones(len(u)), dict(info), state, lam=0.0, tail=0.5, z=0.0, ew=1.0, max_peel=0.8, final=1, rank_tol=1e-10,
                    fq=1, fz=1.0, fref=1)
    if not np.allclose(out, r):
        x, y = state["root_xy"]; glob = np.asarray(info["glob"], float)
        d = V.loss_rows(info, (glob + out)[None, :], x, y) - V.loss_rows(info, (glob + r)[None, :], x, y)
        assert V._class_z(d, y, np.unique(y))[0][0] <= 1.0


def test_optimising_attacker_runs_are_independent_of_earlier_runs():
    """revision R1: the optimizer's previous-direction cache must not carry over between runs in one worker process"""
    data = make_data(seed=3)
    cfg = dict(dataset="synth", rounds=3, defense="fltrust", attack="evade_opt", mal_frac=0.6, opt_budget=30, seed=5)   # 30: phase 2 runs and caches a direction
    first = run(Config(**cfg), data)
    run(Config(**dict(cfg, root_per_class=10)), data)          # same cache key, different server rows
    again = run(Config(**cfg), data)
    assert first["final"]["f1"] == again["final"]["f1"]
    assert first["hist"]["f1"] == again["hist"]["f1"]


@pytest.mark.parametrize("rule", ["cva", "cvap", "cvap_ref"])
def test_holdout_records_the_final_test_statistic(rule):
    """R2.4 diagnostic: on a holdout identical to the server rows, the final test's statistic and verdict must agree with
    those on the server rows; on another holdout it is recorded and finite"""
    xt, yt, update, info, state = setup(seed=1)
    u = mixed_updates(1, update, yt)
    x, y = state["root_xy"]
    for hold, same in (((x, y), True), ((x[::2] + 0.3, y[::2]), False)):
        st = dict(state, holdout_xy=hold)
        inf = dict(info, diag={})
        if rule == "cva":
            V.cva(u, np.ones(len(u)), inf, st, mode="abs", z=-0.5, anchor=2.0, max_peel=0.8, final=1, fz=0.0)
        else:
            P.cvap(u, np.ones(len(u)), inf, st, lam=0.0, tail=0.5, z=0.0, ew=1.0, max_peel=0.8, final=1, rank_tol=1e-10,
                   fq=1.0, fz=-0.5, fref=float(rule == "cvap_ref"))
        dg = inf["diag"]
        assert np.isfinite([dg["fhold_out"], dg["fhold_r"]]).all()
        if same:
            assert np.isclose(dg["fhold_out"], dg["fstat_out"]) and np.isclose(dg["fhold_r"], dg["fstat_r"])
            assert dg["fhold_viol"] == dg["fviolates"]
