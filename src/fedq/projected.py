"""Projected validated aggregation (development, Addendum 17). The gate of CVA sees the per-class mean loss, so an update orthogonal to a few class gradients
passes it. Here every client update is first projected onto the span of the per-row loss gradients of the server rows, the only directions the server can check;
the remainder is shrunk by `lam`. The projected updates then go through CVA.

Revision R1 (2026-12, docs/post_freeze_changes.md); defaults reproduce Addendum 17 exactly:
  final=1     the gate is applied to the deployed (anchored) update; if it fails, the server update r is deployed. Its statistic is
              the tail statistic with fraction fq (0: the loop's tail) and threshold fz (nan: the loop's z); with fref=1 the
              paired change is measured against the server update (loss at theta + r) instead of theta, so the deployed update
              must not be worse than r on any class by more than fz standard errors.
  rank_tol    None/0: basis by plain Householder QR of [G; r]^T (Addendum 17). > 0: basis = left singular vectors of [G; r]^T whose
              singular value exceeds rank_tol * sigma_max (dependent gradients, e.g. duplicated or saturated rows, are dropped).
  pooled=1    ablation: the gate and the evidence weight treat all server rows as one class (class-agnostic validation).
  info['diag'] (committed call only) receives the effective rank of [G; r] and the number of basis columns used.
Worst half (tail=0.5): for each class, the rows are ranked by their paired loss change l(theta + A; x) - l(theta; x), largest
first, and the statistic is the mean of the top ceil(q n_c) changes over its standard error, maximised over classes.
Evidence weight (ew=1): e_i = max(0, max_c -Delta_c({i})) on the projected, clipped update of client i; w_i <- w_i e_i / mean_j e_j
over finite clients. If every e_i is zero the data-size weights are kept unchanged."""
from __future__ import annotations

import numpy as np

from . import validated as V


def row_grads(theta, shapes, x, y):
    """Per-row gradient of the cross-entropy of an MLP: (rows, d), in the flat parameter order of validated._ce_rows."""
    i, h, acts, layers = 0, x, [], []
    n_layers = len(shapes) // 2
    for l in range(n_layers):
        o, k = shapes[2 * l]
        W = theta[i:i + o * k].reshape(o, k); i += o * k
        b = theta[i:i + o]; i += o
        acts.append(h); layers.append(W)
        z = h @ W.T + b
        h = np.maximum(z, 0.0) if l < n_layers - 1 else z
    p = np.exp(h - h.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    g = p
    g[np.arange(len(y)), y] -= 1.0
    parts = [None] * n_layers
    for l in range(n_layers - 1, -1, -1):
        parts[l] = (np.einsum("ro,rk->rok", g, acts[l]).reshape(len(y), -1), g)
        if l > 0:
            g = (g @ layers[l]) * (acts[l] > 0)
    return np.concatenate([a for pair in parts for a in pair], axis=1)


def _row_grads(info, theta, x, y):
    f = info.get("row_grads")
    return f(theta, x, y) if f is not None else row_grads(theta, info["shapes"], x, y)


def basis(info, state, rank_tol=None, out=None):
    """Orthonormal basis (d, k) of the span of the per-row server gradients and r. out (dict) receives the numerical rank
    (numpy's default tolerance) and k."""
    x, y = state["root_xy"]
    G = _row_grads(info, np.asarray(info["glob"], float), x, y)
    r = np.asarray(info["root_update"], float)
    M = np.vstack([G, r[None, :]]).T
    if rank_tol:
        U, s, _ = np.linalg.svd(M, full_matrices=False)
        Q = U[:, s > rank_tol * s[0]] if s[0] > 0 else U[:, :0]
    else:
        Q = np.linalg.qr(M)[0]
    if out is not None:
        s = np.linalg.svd(M, compute_uv=False)
        tol = s[0] * max(M.shape) * np.finfo(float).eps if s[0] > 0 else 0.0
        out.update(rows=int(M.shape[1]), rank=int((s > tol).sum()), k=int(Q.shape[1]),
                   rank_1e6=int((s > 1e-6 * s[0]).sum()) if s[0] > 0 else 0, rank_1e3=int((s > 1e-3 * s[0]).sum()) if s[0] > 0 else 0)
    return Q


def tail_z(diff, y, classes, q):
    """Worst-class z-score of the mean paired loss change on the worst fraction q of each class's rows: a poison that sacrifices some rows of a class
    (one attack family inside the binary attack class) cannot hide behind the other rows. diff (m, rows) -> (m,)"""
    out = np.full((diff.shape[0], len(classes)), -np.inf)
    for j, c in enumerate(classes):
        d = -np.sort(-diff[:, y == c], axis=1)
        if d.shape[1] < 2:                     # a group with one row: its change itself, se 1 (as validated._class_se)
            out[:, j] = d[:, 0]
            continue
        k = max(2, int(np.ceil(q * d.shape[1])))
        top = d[:, :k]
        out[:, j] = top.mean(1) / (top.std(1, ddof=1) / np.sqrt(k) + 1e-9)
    return out.max(1)


def cvap(u, w, info=None, state=None, lam=0.1, z=-0.5, anchor=2.0, max_peel=0.8, tail=1.0, ew=0.0, final=0.0, rank_tol=0.0, pooled=0.0, rgate=0.0, fq=0.0, fz=float("nan"), fref=0.0):
    x, y = state["root_xy"]
    yg = np.zeros_like(y) if pooled else state.get("root_groups", y)   # groups the gate and the evidence weight see (task classes or families)
    classes = np.unique(yg)
    glob = np.asarray(info["glob"], float)
    r = np.asarray(info["root_update"], float)
    u = np.asarray(u, float)
    n = len(u)
    finite = np.isfinite(u).all(1)
    diag = info.get("diag")
    bdiag = {} if diag is not None else None
    v = np.where(finite[:, None], u, 0.0)
    if lam < 1:
        Q = basis(info, state, rank_tol or None, bdiag)
        inside = (v @ Q) @ Q.T
        v = inside + lam * (v - inside)
    rn = np.linalg.norm(r) + 1e-12
    uc = v * np.minimum(1.0, rn / (np.linalg.norm(v, axis=1) + 1e-12))[:, None]
    w = np.asarray(w, float).copy()
    l0 = V.loss_rows(info, glob[None, :], x, y)[0]
    if ew > 0:                                   # evidence weight: a client counts by the descent it shows on its best class, so skewed honest clients keep weight
        di = V.loss_rows(info, glob[None, :] + uc, x, y) - l0[None, :]
        best = np.stack([-di[:, yg == c].mean(1) for c in classes], 1).max(1)
        e = np.maximum(best, 0.0) * finite
        if e.sum() > 0:
            w = w * (e / e[finite].mean()) ** ew

    def stat(diff, yy):
        yy = np.zeros_like(yy) if pooled else yy
        return tail_z(diff, yy, np.unique(yy), tail) if tail < 1 else V._class_z(diff, yy, np.unique(yy))[0]

    def stat_of(A):
        return stat(V.loss_rows(info, glob[None, :] + np.atleast_2d(A), x, y) - l0[None, :], yg)

    def score(masks):
        wm = masks * w[None, :]
        den = wm.sum(1, keepdims=True)
        A = (wm @ uc) / np.maximum(den, 1e-12)
        J = stat(V.loss_rows(info, glob[None, :] + A, x, y) - l0[None, :], yg)
        return np.where(den[:, 0] > 0, J, np.inf)

    S = finite.copy()
    max_out, peeled = int(max_peel * n), 0
    J = score(S[None, :].astype(float))[0] if S.any() else np.inf
    while S.sum() > 1 and peeled < max_out and J > z:
        idx = np.where(S)[0]
        masks = np.repeat(S[None, :].astype(float), len(idx), 0)
        masks[np.arange(len(idx)), idx] = 0.0
        Jc = score(masks)
        b = int(np.argmin(Jc))                    # ties: the first client in the round's (sorted) order is removed
        S[idx[b]] = False
        J = Jc[b]
        peeled += 1
    if S.sum() == 1 and J > z and peeled < max_out:
        S[:] = False
    if diag is not None:
        diag.update(n=int(n), peeled=int(peeled), cap=int(max_out), stat_S=float(J), cap_bound=bool(peeled >= max_out and J > z))
        if bdiag:
            diag.update(basis_rows=bdiag["rows"], basis_rank=bdiag["rank"], basis_k=bdiag["k"], rank_1e6=bdiag["rank_1e6"], rank_1e3=bdiag["rank_1e3"])
    zf = z if np.isnan(fz) else fz                 # final gate: tail fraction fq (0: the loop's) and threshold fz (nan: the loop's z)
    qf = tail if fq <= 0 else fq

    lref = V.loss_rows(info, (glob + r)[None, :], x, y)[0] if fref > 0 else l0     # fref=1: paired against the server update r

    def fstat_diff(dd, yy0):
        yy = np.zeros_like(yy0) if pooled else yy0
        return tail_z(dd, yy, np.unique(yy), qf) if qf < 1 else V._class_z(dd, yy, np.unique(yy))[0]

    def fstat_of(A):
        return fstat_diff(V.loss_rows(info, glob[None, :] + np.atleast_2d(A), x, y) - lref[None, :], yg)
    fin = (fstat_of, zf, fstat_diff, fref > 0) if final > 0 else None
    if not S.any():
        return V._finish(V._fallback(r, rgate, fstat_of, zf), S, r, glob, info, state, stat, stat_of, z, diag, "empty", fin)
    wm = w * S
    wa = anchor * w[S].mean()
    out = (wm @ uc + wa * r) / (wm.sum() + wa)
    if final > 0 and not fstat_of(out)[0] <= zf:   # final gate on the deployed update (revision R1)
        return V._finish(V._fallback(r, rgate, fstat_of, zf), np.zeros_like(S), r, glob, info, state, stat, stat_of, z, diag, "final", fin)
    return V._finish(out, S, r, glob, info, state, stat, stat_of, z, diag, None, fin)


def get(name):
    kw = {}
    if ":" in name:
        for item in name.split(":", 1)[1].split(","):
            k, v = item.split("=")
            kw[k] = float(v)
    return lambda u, w, info=None, state=None: cvap(u, w, info, state, **kw)
