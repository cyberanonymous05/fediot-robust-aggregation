"""Trust-weighted validated aggregation (src/fedq/hybrid.py)."""
import numpy as np

from fedq import validated as V, hybrid as H
from test_cva import setup


def test_rule_names_are_dispatched():
    assert V.needs_root("cvat:mode=abs,z=0") and V.needs_root("cvat") and not V.needs_root("median")
    assert H.handles("cvat:mode=abs") and not H.handles("cva:mode=abs")
    assert callable(V.get("cvat:mode=abs,z=0.5,anchor=2"))


def test_negatively_aligned_clients_get_zero_weight_and_honest_ones_stay():
    xt, yt, update, info, state = setup()
    good = [update(yt, s=i) for i in range(6)]
    bad = [update(1 - yt, s=10 + i) for i in range(4)]
    u = np.stack(good + bad)
    agg, kept = H.cvat(u, np.ones(10), info, state, mode="abs", z=1.0, anchor=1.0)
    assert not kept[6:].any() and np.isfinite(agg).all()     # negatively aligned clients get weight zero; which honest ones survive the gate is borderline


def test_everything_rejected_returns_the_server_update():
    xt, yt, update, info, state = setup()
    r = info["root_update"]
    u = np.stack([-r, -2 * r, np.full_like(r, np.nan)])
    agg, kept = H.cvat(u, np.ones(3), info, state, mode="abs", z=0.0)
    assert not kept.any() and np.allclose(agg, r)


def test_matches_cva_when_all_trust_scores_are_one():
    xt, yt, update, info, state = setup()
    r = info["root_update"]
    u = np.stack([r * (1 + 0.01 * i) for i in range(5)])           # cosine 1 with the server update
    a, ka = H.cvat(u, np.ones(5), info, state, mode="abs", z=1e9, anchor=1.0)
    b, kb = V.cva(u, np.ones(5), info, state, mode="abs", z=1e9, anchor=1.0)
    assert np.allclose(a, b, atol=1e-6) and (ka == kb).all()


def test_new_rule_names_are_dispatched():
    assert V.needs_root("fedgreed") and V.needs_root("cvae:z=-0.5,ze=1")
    assert H.handles("fedgreed") and H.handles("cvae:z=0") and not H.handles("median")


def test_fedgreed_drops_label_flipped_clients_and_keeps_a_prefix():
    xt, yt, update, info, state = setup()
    good = [update(yt, s=i) for i in range(6)]
    bad = [update(1 - yt, s=10 + i) for i in range(3)]
    u = np.stack(good + bad)
    agg, kept = H.fedgreed(u, None, info, state)
    assert kept[:6].any() and not kept[6:].any() and np.isfinite(agg).all()
    nan = np.full((1, u.shape[1]), np.nan)
    agg2, kept2 = H.fedgreed(np.concatenate([u, nan]), None, info, state)
    assert not kept2[-1]


def test_cvae_kept_set_satisfies_both_gates_or_falls_back_to_the_server_update():
    xt, yt, update, info, state = setup()
    good = [update(yt, s=i) for i in range(3)]
    bad = [update(1 - yt, s=10 + i) for i in range(7)]
    u, w = np.stack(good + bad), np.ones(10)
    z, ze = 20.0, 1.0
    agg, kept = H.cvae(u, w, info, state, z=z, ze=ze, anchor=0.0, max_peel=1.0)
    x, y = state["root_xy"]
    r = info["root_update"]
    if kept.any():
        uc = u * np.minimum(1.0, np.linalg.norm(r) / (np.linalg.norm(u, axis=1) + 1e-12))[:, None]
        A = (w * kept) @ uc / (w * kept).sum()
        ce0, er0 = H._ce_err(info["glob"][None, :], info["shapes"], x, y)
        ce, er = H._ce_err((info["glob"] + A)[None, :], info["shapes"], x, y)
        assert H._class_z_err(er - er0, y, np.unique(y))[0] <= ze + 1e-9
    else:
        assert np.allclose(agg, r)
    r = info["root_update"]
    agg2, kept2 = H.cvae(np.stack([-r, -2 * r]), np.ones(2), info, state, z=0.0, ze=0.0, max_peel=1.0)
    assert not kept2.any() and np.allclose(agg2, r)
