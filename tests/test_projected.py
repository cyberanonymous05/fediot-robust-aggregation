"""Projected validated aggregation (Addendum 17)."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq import projected as P, validated as V
from fedq.fl import make_model


def setup(seed=0):
    torch.manual_seed(seed)
    m = make_model(6, 2, (5, 4)).double()
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(20, 6)); y = np.array([0, 1] * 10)
    th = np.concatenate([p.detach().numpy().ravel() for p in m.parameters()])
    return m, x, y, th, [tuple(p.shape) for p in m.parameters()]


def test_row_gradients_match_torch():
    m, x, y, th, shapes = setup()
    G = P.row_grads(th, shapes, x, y)
    for i in range(len(y)):
        m.zero_grad(); F.cross_entropy(m(torch.from_numpy(x[i:i + 1])), torch.from_numpy(y[i:i + 1])).backward()
        assert np.allclose(np.concatenate([p.grad.numpy().ravel() for p in m.parameters()]), G[i], atol=1e-10)


def test_projection_removes_what_the_server_cannot_check():
    m, x, y, th, shapes = setup()
    G = P.row_grads(th, shapes, x, y)
    r = -0.05 * G.mean(0)
    info = {"glob": th, "shapes": shapes, "root_update": r}
    state = {"root_xy": (x, y)}
    Q = P.basis(info, state)
    rng = np.random.default_rng(1)
    pois = rng.normal(size=th.size); pois -= Q @ (Q.T @ pois); pois *= 100
    out, S = P.cvap(np.vstack([pois, r, r]), np.ones(3), info, state, lam=0.0, tail=0.25)
    assert abs(float((out - (out @ Q) @ Q.T) @ pois)) < 1e-6


def test_tail_gate_sees_a_sacrificed_group_the_mean_gate_does_not():
    y = np.array([0] * 8 + [1] * 8)
    d = np.concatenate([-np.ones(8) * 0.1, -0.2 * np.ones(4) + 0.01 * np.arange(4), 0.15 * np.ones(4) + 0.01 * np.arange(4)])[None, :]
    mean_z = V._class_z(d, y, np.array([0, 1]))[0][0]
    assert mean_z < 0 < P.tail_z(d, y, np.array([0, 1]), 0.25)[0]


def test_non_finite_updates_are_dropped():
    m, x, y, th, shapes = setup()
    G = P.row_grads(th, shapes, x, y); r = -0.05 * G.mean(0)
    u = np.vstack([r, r]); u[1, 0] = np.nan
    out, S = P.cvap(u, np.ones(2), {"glob": th, "shapes": shapes, "root_update": r}, {"root_xy": (x, y)}, lam=0.0)
    assert np.isfinite(out).all() and not S[1]


def test_evidence_weight_silences_an_update_without_descent():
    m, x, y, th, shapes = setup()
    G = P.row_grads(th, shapes, x, y); r = -0.02 * G.mean(0)
    info, state = {"glob": th, "shapes": shapes, "root_update": r}, {"root_xy": (x, y)}
    Q = P.basis(info, state)
    junk = np.random.default_rng(2).normal(size=th.size); junk -= Q @ (Q.T @ junk)
    out, S = P.cvap(np.vstack([r, r, junk]), np.ones(3), info, state, lam=0.0, ew=1.0, z=10.0, anchor=0.0)
    assert np.allclose(out, r, atol=1e-9)
