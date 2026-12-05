"""Proposition 1 of docs/cva_theory.md: with the peel cap not binding, whatever the clients send, the pre-anchor aggregate
that CVA keeps satisfies the gate on the server rows (every class has worst-class z <= z), or the server update is returned."""
import numpy as np
import pytest

from fedq import validated as V
from test_cva import setup


def gate_stat(u, w, S, info, state):
    x, y = state["root_xy"]
    r = np.asarray(info["root_update"], float)
    nrm = np.linalg.norm(u, axis=1) + 1e-12
    uc = u * np.minimum(1.0, r.dot(r) ** 0.5 / nrm)[:, None]
    A = (w * S) @ uc / (w * S).sum()
    glob, shapes = np.asarray(info["glob"], float), info["shapes"]
    l0 = V._ce_rows(glob[None, :], shapes, x, y)[0]
    d = V._ce_rows((glob + A)[None, :], shapes, x, y) - l0[None, :]
    return V._class_z(d, y, np.unique(y))[0][0]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("z", [-0.5, 0.0])
def test_kept_set_passes_the_gate_for_any_mix_of_clients(seed, z):
    xt, yt, update, info, state = setup(seed=seed)
    rng = np.random.default_rng(seed)
    good = [update(yt, s=i) for i in range(3)]
    flipped = [update(1 - yt, s=20 + i) for i in range(5)]                      # majority of clients is malicious
    noise = [rng.normal(size=good[0].shape) * s for s in (0.05, 1.0, 10.0)]     # garbage of several magnitudes
    u = np.stack(good + flipped + noise)
    w = np.ones(len(u))
    for anchor in (0.0, 2.0):
        agg, S = V.cva(u, w, info, state, mode="abs", z=z, anchor=anchor, max_peel=1.0)
        if not S.any():
            assert np.allclose(agg, info["root_update"])                       # fallback: the server update itself
        else:
            assert gate_stat(u, w, S.astype(float), info, state) <= z + 1e-9
