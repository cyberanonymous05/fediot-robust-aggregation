"""Class-conditional validated aggregation (CVA), post-freeze Addendum 10.

A server that holds a few clean labelled rows per class can measure what an aggregate does to the model instead of
guessing from update geometry. CVA applies the dequantized client updates it receives (so quantization noise at every
precision is part of the measurement) to the current global model and compares the per-class cross-entropy on the
server rows before and after. Clients are peeled greedily while removing one improves the worst class; what remains is
averaged with norm clipping. If everything is peeled the server's own update is used.

Modes:
  hill  peel the client whose removal most lowers J(S) = max_c Delta_c(S) / se_c while J drops by more than `margin`
        (Delta_c is the mean paired loss change on class c rows, se_c its standard error over those rows)
  abs   peel until J(S) <= z (no class is worse by more than z standard errors); the early rounds, where every class
        improves, then keep everyone

The attacker modelled in fl.tailored runs this rule (it reads the server rows from state['root_xy']), so it is
omniscient with respect to the gate.

Revision R1 (2026-12, docs/post_freeze_changes.md): `final=1` applies the gate statistic to the update that is actually
deployed (the anchored mean); if it violates the threshold the server update r is deployed instead, so the soundness
statement covers the deployed update whatever the removal cap. `info["diag"]` (a dict, present only in the committed call
of the simulator) receives per-round diagnostics. `info["loss_rows"]`, if present, replaces the MLP forward pass so that
the rule works for any model. Defaults reproduce the earlier behaviour exactly.

Standard error (Eq. 2 of the paper): for class c with n_c rows and paired changes d_1..d_n, se_c = s_c / sqrt(n_c) + 1e-9,
s_c the sample standard deviation with n_c - 1 in the denominator. The constant 1e-9 binds only when the n_c changes are
numerically identical (saturated predictions, duplicated rows); then J has the sign of the mean change and a large
magnitude, so an identical increase on every row of a class is rejected and an identical decrease accepted. A class with
a single row uses se_c = 1.
"""
from __future__ import annotations

import numpy as np


def _ce_rows(thetas, shapes, x, y):
    """Per-row cross-entropy of an MLP for a batch of flat parameter vectors: thetas (m, d) -> (m, rows)."""
    m = thetas.shape[0]
    i, h = 0, x
    n_layers = len(shapes) // 2
    for l in range(n_layers):
        o, k = shapes[2 * l]
        W = thetas[:, i:i + o * k].reshape(m, o, k); i += o * k
        b = thetas[:, i:i + o]; i += o
        h = (np.einsum("rk,mok->mro", h, W) if h.ndim == 2 else np.einsum("mrk,mok->mro", h, W)) + b[:, None, :]
        if l < n_layers - 1:
            h = np.maximum(h, 0.0)
    mx = h.max(2, keepdims=True)
    lse = np.log(np.exp(h - mx).sum(2)) + mx[..., 0]
    return lse - np.take_along_axis(h, np.broadcast_to(y[None, :, None], (m, len(y), 1)), 2)[..., 0]


SE_EPS = 1e-9


def _class_se(diff, y, classes):
    """Per-class mean and standard error of the paired change: (m, c) each (see the module docstring)."""
    m = diff.shape[0]
    mean = np.zeros((m, len(classes))); se = np.zeros((m, len(classes)))
    for j, k in enumerate(classes):
        d = diff[:, y == k]
        mean[:, j] = d.mean(1)
        se[:, j] = d.std(1, ddof=1) / np.sqrt(d.shape[1]) + SE_EPS if d.shape[1] > 1 else 1.0
    return mean, se


def _class_z(diff, y, classes):
    """Worst-class z-score of the paired loss change. diff (m, rows) -> (m,), plus per-class mean (m, c)."""
    mean, se = _class_se(diff, y, classes)
    return (mean / se).max(1), mean


def loss_rows(info, thetas, x, y):
    """Per-row cross-entropy for a batch of flat parameter vectors (m, d) -> (m, rows): the simulator's model if it
    supplied one (info['loss_rows']), else the MLP forward pass of _ce_rows."""
    f = info.get("loss_rows") if info is not None else None
    return f(thetas, x, y) if f is not None else _ce_rows(thetas, info["shapes"], x, y)


def holdout_stats(info, state, glob, cand, stat):
    """Gate statistic of the candidate updates cand (k, d) on the independent holdout rows (state['holdout_xy']), for
    the diagnostics of reviewer question R2.4; None if the simulator did not supply holdout rows."""
    if "holdout_xy" not in state:
        return None
    xh, yh = state["holdout_xy"]
    l0 = loss_rows(info, glob[None, :], xh, yh)[0]
    diff = loss_rows(info, glob[None, :] + np.atleast_2d(cand), xh, yh) - l0[None, :]
    return [float(v) for v in stat(diff, state.get("holdout_groups", yh))]


def cva(u, w, info=None, state=None, mode="hill", z=1.0, margin=0.5, clip=1.0, anchor=0.0, max_peel=0.5, final=0.0, rgate=0.0, fz=float("nan")):
    x, y = state["root_xy"]
    g = state.get("root_groups", y)                                   # gate groups: task classes, or malware families (revision R1)
    classes = np.unique(g)
    glob, shapes = np.asarray(info["glob"], float), info["shapes"]
    r = np.asarray(info["root_update"], float)
    n, d = u.shape
    finite = np.isfinite(u).all(1)
    u = np.where(finite[:, None], u, 0.0)
    rn = np.linalg.norm(r) + 1e-12
    nrm = np.linalg.norm(u, axis=1) + 1e-12
    uc = u * np.minimum(1.0, clip * rn / nrm)[:, None]                 # clip to the server update's norm (never inflate)
    w = np.asarray(w, float).copy()
    l0 = loss_rows(info, glob[None, :], x, y)[0]
    stat = lambda diff, yy: _class_z(diff, yy, np.unique(yy))[0]

    def stat_of(A):
        return stat(loss_rows(info, glob[None, :] + np.atleast_2d(A), x, y) - l0[None, :], g)

    def score(masks):
        wm = masks * w[None, :]
        den = wm.sum(1, keepdims=True)
        A = (wm @ uc) / np.maximum(den, 1e-12)
        J, _ = _class_z(loss_rows(info, glob[None, :] + A, x, y) - l0[None, :], g, classes)
        return np.where(den[:, 0] > 0, J, np.inf)

    S = finite.copy()
    max_out = int(max_peel * n)
    peeled = 0
    J = score(S[None, :].astype(float))[0] if S.any() else np.inf
    while S.sum() > 1 and peeled < max_out:
        if mode == "abs" and J <= z:
            break
        idx = np.where(S)[0]
        masks = np.repeat(S[None, :].astype(float), len(idx), 0)
        masks[np.arange(len(idx)), idx] = 0.0
        Jc = score(masks)
        b = int(np.argmin(Jc))
        if mode == "hill" and J - Jc[b] <= margin:
            break
        S[idx[b]] = False
        J = Jc[b]
        peeled += 1
    if mode == "abs" and S.sum() == 1 and J > z and peeled < max_out:   # the last client still violates the gate
        S[:] = False
    diag = info.get("diag") if info is not None else None
    if diag is not None:
        diag.update(n=int(n), peeled=int(peeled), cap=int(max_out), stat_S=float(J), cap_bound=bool(peeled >= max_out and J > z))
    if not S.any():
        zf0 = z if np.isnan(fz) else fz
        return _finish(_fallback(r, rgate, stat_of, zf0), S, r, glob, info, state, stat, stat_of, z, diag, "empty",
                       (stat_of, zf0, stat, False) if final > 0 and mode == "abs" else None)
    wm = w * S
    num, den = wm @ uc, wm.sum()
    if anchor > 0:
        wa = anchor * w[S].mean()
        num, den = num + wa * r, den + wa
    out = num / den
    zf = z if np.isnan(fz) else fz
    fin = (stat_of, zf, stat, False) if final > 0 and mode == "abs" else None
    if fin is not None:                                               # final gate on the deployed update (revision R1)
        if not stat_of(out)[0] <= zf:
            return _finish(_fallback(r, rgate, stat_of, zf), np.zeros_like(S), r, glob, info, state, stat, stat_of, z, diag, "final", fin)
    return _finish(out, S, r, glob, info, state, stat, stat_of, z, diag, None, fin)


def _fallback(r, rgate, stat_of, z):
    """The server update, or (rgate=1, Proposition 2 of the paper) the zero update if r itself violates the threshold."""
    if rgate > 0 and not stat_of(r)[0] <= z:
        return np.zeros_like(r)
    return r.copy()


def _finish(out, S, r, glob, info, state, stat, stat_of, z, diag, fallback, fin=None):
    """Return (deployed update, kept mask) and, in the committed call, record what the server rows and the independent
    holdout rows say about the deployed update and about r."""
    if diag is not None:
        so, sr = stat_of(np.stack([out, r]))
        diag.update(stat_out=float(so), stat_r=float(sr), violates=bool(so > z), fallback=fallback,
                    deployed_r=bool(fallback is not None), deployed_zero=bool(not np.any(out)))
        x, y = state["root_xy"]
        g = state.get("root_groups", y)
        dm = loss_rows(info, glob[None, :] + np.stack([out, r]), x, y) - loss_rows(info, glob[None, :], x, y)
        mo, mr = _class_z(dm, g, np.unique(g))[0]                  # mean-class statistic (q = 1) of the deployed update and of r
        diag.update(mstat_out=float(mo), mstat_r=float(mr))
        if fin is not None:                                         # the final gate's own statistic and threshold
            fo, fr = fin[0](np.stack([out, r]))
            diag.update(fstat_out=float(fo), fstat_r=float(fr), fviolates=bool(fo > fin[1]))
        d0 = loss_rows(info, glob[None, :] + out[None, :], x, y) - loss_rows(info, glob[None, :], x, y)
        _, se = _class_se(d0, y, np.unique(y))
        diag.update(se_min=float(se.min()), se_tiny=int((se < 1e-6).sum()))
        h = holdout_stats(info, state, glob, np.stack([out, r]), stat)
        if h is not None:
            diag.update(hold_out=h[0], hold_r=h[1])
        if fin is not None and len(fin) > 2 and "holdout_xy" in state:   # the final test's own statistic on the holdout (R2.4)
            xh, yh = state["holdout_xy"]
            base = glob + r if fin[3] else glob
            lb = loss_rows(info, base[None, :], xh, yh)[0]
            dd = loss_rows(info, glob[None, :] + np.stack([out, r]), xh, yh) - lb[None, :]
            ho, hr_ = fin[2](dd, state.get("holdout_groups", yh))
            diag.update(fhold_out=float(ho), fhold_r=float(hr_), fhold_viol=bool(ho > fin[1]))
    return out, S


RULES = {"cva": cva}


def server_only(u, w, info=None, state=None):
    """Baseline: ignore every client and apply the server's own update on its rows (no federation at all)."""
    return np.asarray(info["root_update"], float).copy(), np.zeros(len(u), bool)


def get(name):
    """'cva' or 'cva:key=value,key=value' (mode, z, margin, clip, anchor, max_peel) -> aggregation rule."""
    from . import hybrid
    if name.startswith("cvap"):                                  # Addendum 17
        from . import projected
        return projected.get(name)
    if hybrid.handles(name):
        return hybrid.get(name)
    if name == "server_only":
        return server_only
    if ":" not in name:
        return cva
    kw = {}
    for item in name.split(":", 1)[1].split(","):
        k, v = item.split("=")
        kw[k] = v if k == "mode" else float(v)
    return lambda u, w, info=None, state=None: cva(u, w, info, state, **kw)


def needs_root(name):
    from . import hybrid
    return name in ("cva", "server_only") or name.startswith(("cva:", "cvap")) or hybrid.handles(name)
