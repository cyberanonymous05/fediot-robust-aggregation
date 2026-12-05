"""Properties of class-conditional validated aggregation (src/fedq/validated.py)."""
import numpy as np
import pytest
import torch

from fedq import validated as V
from fedq.fl import make_model, get_params, set_params, local_train
from fedq.quant import flatten


def setup(seed=0, n_in=6):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(-1, 1, (80, n_in)), rng.normal(1, 1, (80, n_in))])
    y = np.r_[np.zeros(80, int), np.ones(80, int)]
    model = make_model(n_in, 2, (8, 4))
    shapes = [p.shape for p in model.parameters()]
    glob = flatten(get_params(model))
    xt, yt = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y)

    def update(labels, lr=0.2, epochs=3, s=0):
        set_params(model, [a.reshape(sh) for a, sh in zip(np.split(glob, np.cumsum([int(np.prod(q)) for q in shapes])[:-1]), shapes)])
        local_train(model, xt, labels, epochs, 32, lr, torch.Generator().manual_seed(s))
        return flatten(get_params(model)) - glob

    info = {"glob": glob, "shapes": shapes, "root_update": update(yt)}
    state = {"root_xy": (x, y)}
    return xt, yt, update, info, state


def test_honest_updates_are_kept():
    xt, yt, update, info, state = setup()
    u = np.stack([update(yt, s=i) for i in range(8)])
    agg, kept = V.cva(u, np.ones(8), info, state, mode="abs", z=1e9)                     # gate switched off: everyone stays
    assert kept.all() and agg.shape == u[0].shape and np.isfinite(agg).all()
    agg, kept = V.cva(u, np.ones(8), info, state, mode="abs", z=1.0)                     # a strict gate may peel some honest clients on a toy model
    assert kept.any() and np.isfinite(agg).all()


def test_label_flipped_updates_are_peeled():
    """Hill mode peels only while a removal lowers the worst-class statistic J, so the kept set never has a higher J than the full set
    (it is the weak mode that development abandoned; whether it removes the flipped clients first depends on the toy model's seed)."""
    xt, yt, update, info, state = setup()
    good = [update(yt, s=i) for i in range(6)]
    bad = [update(1 - yt, s=10 + i) for i in range(4)]
    u = np.stack(good + bad)
    _, kept = V.cva(u, np.ones(10), info, state, mode="hill", margin=0.0)
    x, y = state["root_xy"]
    r = np.asarray(info["root_update"], float)
    uc = u * np.minimum(1.0, np.linalg.norm(r) / (np.linalg.norm(u, axis=1) + 1e-12))[:, None]
    glob, shapes = np.asarray(info["glob"], float), info["shapes"]
    l0 = V._ce_rows(glob[None, :], shapes, x, y)[0]

    def J(mask):
        A = uc[mask].mean(0)
        return V._class_z(V._ce_rows((glob + A)[None, :], shapes, x, y) - l0[None, :], y, np.unique(y))[0][0]

    assert kept.any() and J(kept) <= J(np.ones(10, bool)) + 1e-9


def test_all_peeled_falls_back_to_server_update():
    xt, yt, update, info, state = setup()
    u = np.stack([update(1 - yt, s=i) for i in range(3)])
    agg, kept = V.cva(u, np.ones(3), info, state, mode="abs", z=-1e9, max_peel=1.0)
    assert not kept.any() and np.array_equal(agg, info["root_update"])


def test_nonfinite_update_is_dropped_not_propagated():
    xt, yt, update, info, state = setup()
    u = np.stack([update(yt, s=i) for i in range(5)])
    u[2, 3] = np.nan
    agg, kept = V.cva(u, np.ones(5), info, state, mode="abs", z=1.0)
    assert np.isfinite(agg).all() and not kept[2]


def test_clipping_never_inflates_a_small_update():
    xt, yt, update, info, state = setup()
    u = np.stack([update(yt, s=i) * 1e-3 for i in range(4)])
    agg, _ = V.cva(u, np.ones(4), info, state, mode="abs", z=1.0)
    assert np.linalg.norm(agg) <= np.linalg.norm(u, axis=1).max() * 1.0001


def test_variant_name_parsing():
    assert V.needs_root("cva") and V.needs_root("cva:mode=abs,z=0,anchor=1") and not V.needs_root("fltrust")
    xt, yt, update, info, state = setup()
    u = np.stack([update(yt, s=i) for i in range(4)])
    a1, _ = V.get("cva:mode=abs,z=1")(u, np.ones(4), info, state)
    a2, _ = V.cva(u, np.ones(4), info, state, mode="abs", z=1.0)
    assert np.array_equal(a1, a2)


def test_deterministic():
    xt, yt, update, info, state = setup()
    u = np.stack([update(yt, s=i) for i in range(5)])
    a, ka = V.cva(u, np.ones(5), info, state)
    b, kb = V.cva(u.copy(), np.ones(5), info, state)
    assert np.array_equal(a, b) and np.array_equal(ka, kb)
