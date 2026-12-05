"""Trust-weighted validated aggregation (CVAT), post-freeze Addendum 11.

CVA (validated.py) weighs every surviving client equally. CVAT first applies FLTrust's rule to the quantized updates it
receives: a client whose update has non-positive cosine with the server's own update gets weight zero and the rest are
weighted by max(cos, 0)**power. The class-conditional gate of CVA then peels clients from that set, and the anchored,
norm-clipped weighted mean is returned. Rule name: 'cvat:key=value,...' (power plus the cva keys mode, z, margin, clip,
anchor, max_peel). The server update is used if nothing survives.
"""
from __future__ import annotations

import numpy as np

from . import validated as V


def cvat(u, w, info=None, state=None, power=1.0, **kw):
    r = np.asarray(info["root_update"], float)
    u = np.asarray(u, float)
    finite = np.isfinite(u).all(1)
    u0 = np.where(finite[:, None], u, 0.0)
    cos = (u0 @ r) / ((np.linalg.norm(u0, axis=1) + 1e-12) * (np.linalg.norm(r) + 1e-12))
    ts = np.where(finite, np.maximum(cos, 0.0), 0.0) ** power
    keep = ts > 0
    if not keep.any():
        return r.copy(), keep
    agg, S = V.cva(u0[keep], np.asarray(w, float)[keep] * ts[keep], info, state, **kw)
    mask = np.zeros(len(u), bool)
    mask[np.where(keep)[0][S]] = True
    return agg, mask


def _logits(thetas, shapes, x):
    """Logits of an MLP for a batch of flat parameter vectors: thetas (m, d) -> (m, rows, classes)."""
    m, i, h = thetas.shape[0], 0, x
    n_layers = len(shapes) // 2
    for l in range(n_layers):
        o, k = shapes[2 * l]
        W = thetas[:, i:i + o * k].reshape(m, o, k); i += o * k
        b = thetas[:, i:i + o]; i += o
        h = (np.einsum("rk,mok->mro", h, W) if h.ndim == 2 else np.einsum("mrk,mok->mro", h, W)) + b[:, None, :]
        if l < n_layers - 1:
            h = np.maximum(h, 0.0)
    return h


def _ce_err(thetas, shapes, x, y):
    h = _logits(thetas, shapes, x)
    mx = h.max(2, keepdims=True)
    lse = np.log(np.exp(h - mx).sum(2)) + mx[..., 0]
    ce = lse - np.take_along_axis(h, np.broadcast_to(y[None, :, None], (h.shape[0], len(y), 1)), 2)[..., 0]
    return ce, (h.argmax(2) != y[None, :]).astype(float)


def _class_z_err(diff, y, classes):
    """Worst-class z of the paired change in the 0/1 error. The variance is floored at 1/n_c so that a few flipped rows
    on a class where nothing else changes do not give an unbounded z."""
    z = np.zeros((diff.shape[0], len(classes)))
    for j, k in enumerate(classes):
        d = diff[:, y == k]
        n = d.shape[1]
        z[:, j] = d.mean(1) / np.sqrt(np.maximum(d.var(1, ddof=1), 1.0 / n) / n) if n > 1 else 0.0
    return z.max(1)


def cvae(u, w, info=None, state=None, z=-0.5, ze=1.0, clip=1.0, anchor=2.0, max_peel=0.5):
    """CVA whose gate also bounds the worst-class change in the 0/1 error: the violation is max(J_ce - z, J_err - ze) and
    clients are peeled until it is <= 0. Same clipping, anchor, cap and fallback as validated.cva (abs mode)."""
    x, y = state["root_xy"]
    classes = np.unique(y)
    glob, shapes = np.asarray(info["glob"], float), info["shapes"]
    r = np.asarray(info["root_update"], float)
    n = len(u)
    finite = np.isfinite(u).all(1)
    u = np.where(finite[:, None], u, 0.0)
    rn = np.linalg.norm(r) + 1e-12
    uc = u * np.minimum(1.0, clip * rn / (np.linalg.norm(u, axis=1) + 1e-12))[:, None]
    w = np.asarray(w, float).copy()
    ce0, er0 = _ce_err(glob[None, :], shapes, x, y)

    def score(masks):
        wm = masks * w[None, :]
        den = wm.sum(1, keepdims=True)
        A = (wm @ uc) / np.maximum(den, 1e-12)
        ce, er = _ce_err(glob[None, :] + A, shapes, x, y)
        jce, _ = V._class_z(ce - ce0, y, classes)
        v = np.maximum(jce - z, _class_z_err(er - er0, y, classes) - ze)
        return np.where(den[:, 0] > 0, v, np.inf)

    S = finite.copy()
    max_out, peeled = int(max_peel * n), 0
    J = score(S[None, :].astype(float))[0] if S.any() else np.inf
    while S.sum() > 1 and peeled < max_out and J > 0:
        idx = np.where(S)[0]
        masks = np.repeat(S[None, :].astype(float), len(idx), 0)
        masks[np.arange(len(idx)), idx] = 0.0
        Jc = score(masks)
        b = int(np.argmin(Jc))
        S[idx[b]] = False
        J, peeled = Jc[b], peeled + 1
    if S.sum() == 1 and J > 0 and peeled < max_out:
        S[:] = False
    if not S.any():
        return r.copy(), S
    wm = w * S
    num, den = wm @ uc, wm.sum()
    if anchor > 0:
        wa = anchor * w[S].mean()
        num, den = num + wa * r, den + wa
    return num / den, S


def fedgreed(u, w=None, info=None, state=None):
    """FedGreed (Kritharakis et al., arXiv 2508.18060): sort clients by the server-set loss of their model, then average the
    best j models for the largest prefix on which the running average keeps improving the server-set loss. Equal weights,
    no clipping, no server update. Implemented from the paper's Algorithm; the paper gives no default for the candidate cap."""
    x, y = state["root_xy"]
    glob, shapes = np.asarray(info["glob"], float), info["shapes"]
    u = np.asarray(u, float)
    n = len(u)
    finite = np.isfinite(u).all(1)
    f = lambda thetas: V.loss_rows(info, thetas, x, y).mean(1)
    if not finite.any():
        return np.zeros(u.shape[1]), finite
    sc = np.full(n, np.inf)
    sc[finite] = f(glob[None, :] + u[finite])
    order = list(np.argsort(sc, kind="stable"))
    aux, f_aux, sel = u[order[0]].copy(), sc[order[0]], [order[0]]
    for j in range(2, int(finite.sum()) + 1):
        test = ((j - 1) / j) * aux + (1.0 / j) * u[order[j - 1]]
        ft = f(glob[None, :] + test[None, :])[0]
        if ft >= f_aux:
            break
        aux, f_aux = test, ft
        sel.append(order[j - 1])
    mask = np.zeros(n, bool)
    mask[sel] = True
    return aux, mask


def get(name):
    kw = {}
    for item in name.split(":", 1)[1].split(",") if ":" in name else []:
        k, v = item.split("=")
        kw[k] = v if k == "mode" else float(v)
    head = name.split(":", 1)[0]
    if head == "fedgreed":
        return fedgreed
    if head == "cvae":
        return lambda u, w, info=None, state=None: cvae(u, w, info, state, **kw)
    return lambda u, w, info=None, state=None: cvat(u, w, info, state, **kw)


def handles(name):
    return name.split(":", 1)[0] in ("cvat", "cvae", "fedgreed")
