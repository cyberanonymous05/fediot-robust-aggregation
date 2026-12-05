"""Aggregation rules. Each takes dequantized client updates and returns the
aggregate update plus a boolean `kept` mask (which clients were counted).

updates: (n, d) float array, one flattened update per row
weights: (n,) data-volume weights
info:    dict with per-client 'noise' (expected quantization energy) and 'bits'
"""
from __future__ import annotations

import numpy as np


def _wavg(u, w):
    w = np.asarray(w, dtype=np.float64)
    return (w[:, None] * u).sum(0) / w.sum()


def fedavg(u, w, info=None, state=None):
    return _wavg(u, w), np.ones(len(u), bool)


def median(u, w, info=None, state=None):
    return np.median(u, axis=0), np.ones(len(u), bool)


def trimmed_mean(u, w, info=None, state=None, beta=0.2):
    n = len(u)
    beta = (info or {}).get("f_frac", beta)
    k = int(np.floor(beta * n))
    s = np.sort(u, axis=0)
    return s[k:n - k].mean(0), np.ones(n, bool)


def _pairwise_sq(u):
    g = u @ u.T
    d = np.diag(g)
    return np.maximum(d[:, None] + d[None, :] - 2 * g, 0.0)


def multikrum(u, w, info=None, state=None, f=None, m=None, noise_aware=False):
    """Multi-Krum. With noise_aware=True the known expected quantization energy of each
    client is removed from the pairwise squared distances: E||u_i - u_j||^2 contains
    q_i + q_j from rounding error on top of the honest difference."""
    n = len(u)
    f = f if f is not None else max(1, int((info or {}).get("f_frac", 0.2) * n))
    m = m if m is not None else max(1, n - f)
    k = max(1, n - f - 2)
    D = _pairwise_sq(u)
    if noise_aware and info is not None and info.get("noise") is not None:
        q = np.asarray(info["noise"], float)
        D = np.maximum(D - q[:, None] - q[None, :], 0.0)
    np.fill_diagonal(D, np.inf)
    scores = np.sort(D, axis=1)[:, :k].sum(1)
    sel = np.argsort(scores)[:m]
    kept = np.zeros(n, bool)
    kept[sel] = True
    return u[kept].mean(0), kept


def multikrum_na(u, w, info=None, state=None):
    return multikrum(u, w, info, state, noise_aware=True)


def centered_clipping(u, w, info=None, state=None, tau=None, iters=3):
    """Karimireddy et al. centered clipping around a running center."""
    v = state.get("cc_center") if state is not None else None
    if v is None:
        v = np.median(u, axis=0)
    if tau is None:
        tau = float(np.median(np.linalg.norm(u - v, axis=1))) + 1e-12
    for _ in range(iters):
        diff = u - v
        nrm = np.linalg.norm(diff, axis=1, keepdims=True) + 1e-12
        v = v + (diff * np.minimum(1.0, tau / nrm)).mean(0)
    if state is not None:
        state["cc_center"] = v
    return v, np.ones(len(u), bool)


def geometric_median(u, w, info=None, state=None, iters=20):
    v = u.mean(0)
    for _ in range(iters):
        dist = np.linalg.norm(u - v, axis=1) + 1e-9
        a = 1.0 / dist
        v = (a[:, None] * u).sum(0) / a.sum()
    return v, np.ones(len(u), bool)


def fltrust(u, w, info=None, state=None):
    """Cao et al. FLTrust. Needs info['root_update'] from a small clean root set."""
    r = info["root_update"]
    rn = np.linalg.norm(r) + 1e-12
    un = np.linalg.norm(u, axis=1) + 1e-12
    cos = (u @ r) / (un * rn)
    ts = np.maximum(cos, 0.0)
    kept = ts > 0
    if ts.sum() <= 0:
        return r.copy(), kept
    scaled = u * (rn / un)[:, None]
    return (ts[:, None] * scaled).sum(0) / ts.sum(), kept


def bulyan(u, w, info=None, state=None, f=None):
    """Bulyan (El Mhamdi et al. 2018): iterated Krum selection of n-2f updates, then a coordinate-wise
    trimmed mean around the median. Needs n >= 4f+3, so f is capped accordingly."""
    n = len(u)
    f = f if f is not None else max(1, int((info or {}).get("f_frac", 0.2) * n))
    f = max(0, min(f, (n - 3) // 4))
    theta = n - 2 * f
    D_all = _pairwise_sq(u)
    pool = list(range(n)); chosen = []
    for _ in range(theta):
        m = len(pool)
        k = max(1, m - f - 2)
        sub = D_all[np.ix_(pool, pool)].copy()
        np.fill_diagonal(sub, np.inf)
        sc = np.sort(sub, axis=1)[:, :k].sum(1)
        pick = pool[int(np.argmin(sc))]
        chosen.append(pick); pool.remove(pick)
    sel = u[chosen]
    beta = max(1, theta - 2 * f)
    med = np.median(sel, axis=0)
    order = np.argsort(np.abs(sel - med), axis=0)[:beta]
    agg = np.take_along_axis(sel, order, axis=0).mean(0)
    kept = np.zeros(n, bool); kept[chosen] = True
    return agg, kept


def flame_lite(u, w, info=None, state=None, noise_lambda=0.001):
    """FLAME-style (Nguyen et al., USENIX Sec 2022), simplified: cluster updates by cosine distance with
    HDBSCAN, keep the largest cluster, clip to the median norm, add small Gaussian noise. The adaptive noise
    calibration of the original is replaced by a fixed lambda; reported as 'FLAME-lite'."""
    from sklearn.cluster import HDBSCAN
    n = len(u)
    finite = np.isfinite(u).all(1)           # a diverged update (inf/NaN) is dropped, never clustered
    if not finite.all():
        u = np.where(finite[:, None], u, 0.0)
    nrm = np.linalg.norm(u, axis=1) + 1e-12
    cos = np.clip((u @ u.T) / (nrm[:, None] * nrm[None, :]), -1, 1)
    dist = 1.0 - cos
    lab = HDBSCAN(min_cluster_size=max(2, n // 2 + 1), min_samples=1, metric="precomputed",
                  allow_single_cluster=True).fit_predict(dist)
    if (lab >= 0).any():
        big = np.bincount(lab[lab >= 0]).argmax()
        kept = lab == big
    else:
        kept = np.ones(n, bool)
    kept &= finite
    if not kept.any():
        kept = finite.copy() if finite.any() else np.ones(n, bool)
    clip = float(np.median(nrm))
    us = u * np.minimum(1.0, clip / nrm)[:, None]
    agg = us[kept].mean(0)
    rng = (state or {}).setdefault("flame_rng", np.random.default_rng(0))
    agg = agg + rng.normal(0.0, noise_lambda * clip / np.sqrt(u.shape[1]), size=agg.shape)
    return agg, kept


def bucketing(base, s=2):
    """Bucketing (Karimireddy, He, Jaggi): average random groups of s updates, then apply a robust rule to the
    bucket means. Reduces the variance that client heterogeneity adds to the robust statistic. A client counts as
    kept when its bucket is kept."""
    def rule(u, w, info=None, state=None):
        n = len(u)
        rng = (state or {}).setdefault("bk_rng", np.random.default_rng(0)) if state is not None else np.random.default_rng(0)
        perm = rng.permutation(n)
        groups = [perm[i:i + s] for i in range(0, n, s)]
        means = np.stack([u[g].mean(0) for g in groups])
        wts = np.array([np.asarray(w, float)[g].sum() for g in groups])
        sub_info = dict(info or {})
        if sub_info.get("noise") is not None:
            sub_info["noise"] = np.array([np.asarray(info["noise"])[g].mean() / len(g) for g in groups])
        agg, kept_b = base(means, wts, sub_info, state)
        kept = np.zeros(n, bool)
        for g, kb in zip(groups, kept_b):
            kept[g] = kb
        return agg, kept
    return rule


# ---- post-freeze additions (docs/preregistration_extension.md, Addendum 4). Nothing above this line changed. ----

def _light_copy(state):
    """Copy of an aggregator state for a dry run: containers are copied one level deep and random generators are
    cloned; arrays are shared because no rule mutates them in place."""
    import copy
    out = {}
    for k, v in state.items():
        if isinstance(v, dict):
            out[k] = dict(v)
        elif isinstance(v, list):
            out[k] = list(v)
        elif isinstance(v, np.random.Generator):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = v
    return out


def _largest_cluster(dist, **hdb):
    from sklearn.cluster import HDBSCAN
    lab = HDBSCAN(metric="precomputed", **hdb).fit_predict(dist)
    if (lab >= 0).any():
        return lab == np.bincount(lab[lab >= 0]).argmax()
    return np.ones(len(dist), bool)


def _cos_dist(x):
    nrm = np.linalg.norm(x, axis=1) + 1e-12
    d = np.clip(1.0 - (x @ x.T) / (nrm[:, None] * nrm[None, :]), 0.0, 2.0)
    np.fill_diagonal(d, 0.0)
    return d


def flame(u, w, info=None, state=None, lam=0.01):
    """FLAME as specified in Alg. 1 of Nguyen et al. (USENIX Security 2022): HDBSCAN (min_cluster_size n/2+1,
    min_samples 1) on cosine distances between the local MODELS W_i = G + u_i; clipping bound S_t = median of all
    ||u_i||; admitted updates clipped to S_t and averaged without weights; Gaussian noise with per-coordinate
    sigma = lam * S_t, lam = 0.01 being the paper's value for its network-intrusion-detection scenario."""
    n = len(u)
    finite = np.isfinite(u).all(1)
    u = np.where(finite[:, None], u, 0.0)
    kept = _largest_cluster(_cos_dist(info["glob"][None, :] + u), min_cluster_size=n // 2 + 1, min_samples=1,
                            allow_single_cluster=True) & finite
    if not kept.any():
        kept = finite.copy() if finite.any() else np.ones(n, bool)
    e = np.linalg.norm(u, axis=1) + 1e-12
    S = float(np.median(e))
    agg = (u * np.minimum(1.0, S / e)[:, None])[kept].mean(0)
    rng = state.setdefault("flame_rng", np.random.default_rng(0)) if state is not None else np.random.default_rng(0)
    return agg + rng.normal(0.0, lam * S, size=agg.shape), kept


def freqfed(u, w, info=None, state=None):
    """FreqFed (Fereidooni et al., NDSS 2024), our reading for an MLP: orthonormal type-II DCT of every layer of each
    local model W_i = G + u_i (2-D for weight matrices, 1-D for biases), keep the low-frequency block
    i/rows + j/cols <= 1/2 (the paper's i + j <= |V|/2 for a square V), cosine distances between the kept
    coefficient vectors, HDBSCAN, unweighted mean of the largest cluster. The paper does not give HDBSCAN parameters;
    library defaults return no cluster when a majority faces a small outlier group (every point becomes noise and
    nothing would be filtered), so we use the setting of the same group's FLAME (min_cluster_size n/2+1, min_samples 1,
    single cluster allowed). A diverged update (inf/NaN) is dropped as in flame (added 2026-10-26 after runs crashed on
    such updates, docs/disclosures.md; with finite updates the result is unchanged)."""
    from scipy.fft import dct, dctn
    finite = np.isfinite(u).all(1)
    u = np.where(finite[:, None], u, 0.0)
    feats = []
    for row in info["glob"][None, :] + u:
        parts, i = [], 0
        for sh in info["shapes"]:
            k = int(np.prod(sh)); a = row[i:i + k].reshape(sh); i += k
            if a.ndim == 2:
                c = dctn(a, type=2, norm="ortho")
                r, q = np.indices(c.shape)
                parts.append(c[r / c.shape[0] + q / c.shape[1] <= 0.5])
            else:
                parts.append(dct(a, type=2, norm="ortho")[: len(a) // 2 + 1])
        feats.append(np.concatenate(parts))
    n = len(u)
    kept = _largest_cluster(_cos_dist(np.stack(feats)), min_cluster_size=n // 2 + 1, min_samples=1, allow_single_cluster=True)
    kept &= finite
    if not kept.any():
        kept = finite.copy() if finite.any() else np.ones(n, bool)
    return u[kept].mean(0), kept


def dnc(u, w, info=None, state=None, b=10000, niters=1, c=1.0):
    """Divide-and-Conquer (Shejwalkar and Houmansadr, NDSS 2021, Alg. 2) with the paper's niters=1, c=1, b=10,000:
    centre the (sub-sampled) updates, project them on their top right singular vector and drop the c*m largest
    squared projections; m = floor(f_frac * n) as for Multi-Krum. A diverged update (inf/NaN) is dropped as in flame,
    and if LAPACK's divide-and-conquer SVD does not converge the QR-iteration driver is used (both added 2026-10-26
    after runs crashed, docs/disclosures.md; with finite updates and a converging SVD the result is unchanged)."""
    n, d = u.shape
    finite = np.isfinite(u).all(1)
    u = np.where(finite[:, None], u, 0.0)
    m = max(1, int((info or {}).get("f_frac", 0.2) * n))
    rng = state.setdefault("dnc_rng", np.random.default_rng(0)) if state is not None else np.random.default_rng(0)
    good = np.ones(n, bool)
    for _ in range(niters):
        x = u[:, np.sort(rng.choice(d, size=min(b, d), replace=False))]
        xc = x - x.mean(0)
        try:
            v = np.linalg.svd(xc, full_matrices=False)[2][0]
        except np.linalg.LinAlgError:
            from scipy.linalg import svd
            v = svd(xc, full_matrices=False, lapack_driver="gesvd")[2][0]
        keep = np.zeros(n, bool)
        keep[np.argsort((xc @ v) ** 2)[: n - int(c * m)]] = True
        good &= keep
    good &= finite
    if not good.any():
        good = finite.copy() if finite.any() else np.ones(n, bool)
    return u[good].mean(0), good


def foolsgold(u, w, info=None, state=None, kappa=1.0):
    """FoolsGold (Fung et al., RAID 2020, Alg. 1) without the optional feature-importance weighting: per-client sum of
    past updates, pairwise cosine similarity of those histories with pardoning, logit re-weighting (kappa = 1) and the
    re-weighted mean of the round's updates. A client with weight 0 counts as excluded."""
    ids = [int(i) for i in info["ids"]]
    hist = state.setdefault("fg_hist", {}) if state is not None else {}
    for i, row in zip(ids, u):
        hist[i] = hist[i] + row if i in hist else row.copy()
    h = np.stack([hist[i] for i in ids])
    n = len(u)
    hn = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-12)
    cs = hn @ hn.T - np.eye(n)
    v = cs.max(1)
    for i in range(n):
        for j in range(n):
            if i != j and v[i] < v[j]:
                cs[i, j] *= v[i] / v[j]
    a = np.clip(1.0 - cs.max(1), 0.0, 1.0)
    a = a / a.max() if a.max() > 0 else a
    a[a == 1.0] = 0.99
    with np.errstate(divide="ignore"):
        a = kappa * (np.log(a / (1.0 - a)) + 0.5)
    a[np.isinf(a) | (a > 1.0)] = 1.0
    a[a < 0.0] = 0.0
    kept = a > 0
    if not kept.any():
        return np.zeros(u.shape[1]), kept
    return (a[:, None] * u).sum(0) / a.sum(), kept


def nnm(base):
    """Nearest-neighbour mixing (Allouah et al., AISTATS 2023): every update is replaced by the mean of its n - f
    nearest updates (itself included) before the base rule is applied; f = floor(f_frac * n)."""
    def rule(u, w, info=None, state=None):
        n = len(u)
        f = int((info or {}).get("f_frac", 0.2) * n)
        nn = np.argsort(_pairwise_sq(u), axis=1)[:, : n - f]
        return base(u[nn].mean(1), w, info, state)
    return rule


def _lbfgs_hvp(S, Y, v):
    """Hessian-vector product of the compact L-BFGS approximation (Byrd, Nocedal and Schnabel 1994), as in Alg. 1 of
    FLDetector: B v = sigma v - [sigma S, Y] M^-1 [sigma S^T v; Y^T v], M = [[sigma S^T S, L], [L^T, -D]]."""
    S, Y = np.stack(S, 1), np.stack(Y, 1)
    if not (np.isfinite(S).all() and np.isfinite(Y).all() and np.isfinite(v).all()):
        return np.zeros_like(v)                              # diverged history: no curvature information
    sty = S.T @ Y
    sigma = float(Y[:, -1] @ S[:, -1]) / (float(S[:, -1] @ S[:, -1]) + 1e-30)
    L, Dg = np.tril(sty, -1), np.diag(np.diag(sty))
    M = np.block([[sigma * (S.T @ S), L], [L.T, -Dg]])
    rhs = np.concatenate([sigma * (S.T @ v), Y.T @ v])
    try:
        q = np.linalg.lstsq(M, rhs, rcond=None)[0]
    except np.linalg.LinAlgError:
        return np.zeros_like(v)
    return sigma * v - np.concatenate([sigma * S, Y], 1) @ q


def _kmeans1d_ss(x, kmax):
    """Optimal within-cluster sum of squares of 1-D k-means for k = 1..kmax (dynamic programme over sorted x)."""
    x = np.sort(np.asarray(x, float)); n = len(x)
    c1, c2 = np.concatenate([[0.0], np.cumsum(x)]), np.concatenate([[0.0], np.cumsum(x * x)])
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")          # segment x[i..j]
    cnt = np.where(j >= i, j - i + 1, 1)
    seg = np.where(j >= i, (c2[j + 1] - c2[i]) - (c1[j + 1] - c1[i]) ** 2 / cnt, np.inf)
    dp, out = seg[0].copy(), [max(seg[0, -1], 0.0)]
    for _ in range(2, min(kmax, n) + 1):
        prev = np.concatenate([[np.inf], dp[:-1]])                           # best cost of x[0..i-1]
        dp = np.min(prev[:, None] + seg, axis=0)
        out.append(max(dp[-1], 0.0))
    out += [0.0] * (kmax - len(out))
    return np.array(out)


def _gap_k(s, K, B, rng):
    """Number of clusters by the gap statistic as in Alg. 2 of FLDetector (scores rescaled to [0, 1])."""
    s = np.asarray(s, float)
    if s.max() - s.min() <= 1e-12:
        return 1
    s = (s - s.min()) / (s.max() - s.min())
    lw = np.log(_kmeans1d_ss(s, K + 1) + 1e-12)
    ref = np.log(np.stack([_kmeans1d_ss(rng.random(len(s)), K + 1) for _ in range(B)]) + 1e-12)
    gap = ref.mean(0) - lw
    sk = np.sqrt(1.0 + 1.0 / B) * ref.std(0)
    for k in range(1, K + 1):
        if gap[k - 1] - gap[k] + sk[k] >= 0:
            return k
    return K


def fldetector(u, w, info=None, state=None, window=10, start=20, K=10, B=20, noise_aware=False):
    """FLDetector (Zhang et al., KDD 2022, Alg. 1-3) on top of FedAvg. Model updates are converted to gradient sign
    (g = -update). Each round, every client's update is predicted from its previous one with the L-BFGS Hessian
    estimated from the last `window` global-model and global-update differences; the suspicious score is the mean of
    the L1-normalised prediction errors over the window. From round `start` on, if the gap statistic finds more than one
    cluster, 2-means splits the scores and the higher cluster is flagged: state['stop'] tells fl.run to end the phase
    and run_fldetector restarts training without the flagged clients, as in the paper. Needs every client every round.
    noise_aware=True (our variant): rounding error inflates the prediction error of low-bit honest clients, and the gap
    statistic then reports the precision tiers as clusters. Each round, every distance is divided by the 25th
    percentile of the distances of clients with the same bit-width (info['bits']), so that tiers are compared on a
    common scale; the low quantile stays an honest reference while attackers are under 75% of a tier. (Subtracting
    the model-based noise energy over-corrects, because consecutive rounding errors are correlated.)"""
    ids = [int(i) for i in info["ids"]]
    st = state if state is not None else {}
    g = -u
    t = st.get("fld_t", 0)
    v, prev = st.get("fld_v"), st.get("fld_prev_g")
    hist = st.setdefault("fld_scores", [])
    if v is not None and prev is not None and st.get("fld_S") and all(i in prev for i in ids):
        hv = _lbfgs_hvp(st["fld_S"], st["fld_Y"], v)
        d2 = ((np.stack([prev[i] for i in ids]) + hv - g) ** 2).sum(1)
        d = np.sqrt(d2)
        bad_row = ~np.isfinite(d)                            # a diverged or non-finite update is maximally inconsistent
        if bad_row.any():
            d[bad_row] = 10.0 * (d[~bad_row].max() if (~bad_row).any() else 1.0)
        if noise_aware:
            bits = np.asarray(info["bits"])
            for b in np.unique(bits):
                m = bits == b
                d[m] = d[m] / (np.quantile(d[m], 0.25) + 1e-30)
        hist.append(dict(zip(ids, d / (d.sum() + 1e-12))))
        del hist[:-window]
    agg = _wavg(u, w)
    kept = np.ones(len(u), bool)
    if t + 1 >= start and len(hist) == window:
        s = np.array([np.mean([h.get(i, 0.0) for h in hist]) for i in ids])
        rng = st.setdefault("fld_rng", np.random.default_rng(0))
        if _gap_k(s, K, B, rng) > 1:
            order = np.sort(s)
            cut = int(np.argmin([np.var(order[:k]) * k + np.var(order[k:]) * (len(s) - k) for k in range(1, len(s))])) + 1
            bad = s >= order[cut]
            st["fld_flagged"], st["fld_round"], st["stop"] = [i for i, b in zip(ids, bad) if b], t + 1, True
            kept = ~bad
    gg = -agg
    if v is not None and st.get("fld_prev_gg") is not None:
        st["fld_S"] = (st.get("fld_S") or [])[-(window - 1):] + [v]
        st["fld_Y"] = (st.get("fld_Y") or [])[-(window - 1):] + [gg - st["fld_prev_gg"]]
    st["fld_prev_gg"], st["fld_v"], st["fld_prev_g"], st["fld_t"] = gg, agg, dict(zip(ids, g)), t + 1
    return agg, kept


def fldetector_na(u, w, info=None, state=None):
    return fldetector(u, w, info, state, noise_aware=True)


# ---- Addendum 8 (2026-10-26, docs/preregistration_extension.md). Nothing above this line changed. ----

def boba(u, w, info=None, state=None, p_min=-0.5, max_iter=20):
    """BOBA (Bao, Wu and He, AISTATS 2024, Alg. 1), our reading for model updates. Stage 1 fits a (c-1)-dimensional
    affine subspace by trimmed truncated SVD, starting from the subspace of the c server class updates and alternating
    between keeping the n - f updates closest to the subspace and refitting on them. Stage 2 writes every projected
    update as an affine combination of the projected class updates, drops clients whose smallest coefficient is below
    p_min = -0.5 (the paper's value; if fewer than n - f remain, the n - f with the largest smallest coefficient are
    kept) and averages the projected updates it keeps. info['root_update'] holds the c class updates, each trained by
    the server on one class of FLTrust's root rows with the clients' local training; f = floor(f_frac * n). A diverged
    update (inf/NaN) is dropped as in flame; if the server's own class updates are not finite (the global model has
    diverged), the round's aggregate is zero."""
    n, d = u.shape
    finite = np.isfinite(u).all(1)
    u = np.where(finite[:, None], u, 0.0)
    g = np.asarray(info["root_update"], float)
    if not np.isfinite(g).all():
        return np.zeros(d), finite
    c = len(g)
    f = int((info or {}).get("f_frac", 0.2) * n)

    def fit(x):
        m = x.mean(0)
        return m, np.linalg.svd(x - m, full_matrices=False)[2][: c - 1].T

    m, basis = fit(g)
    sel = None
    for _ in range(max_iter):
        z = (u - m) @ basis
        res = np.linalg.norm((u - m) - z @ basis.T, axis=1)
        res[~finite] = np.inf
        new = np.sort(np.argsort(res, kind="stable")[: n - f])
        if sel is not None and np.array_equal(new, sel):
            break
        sel = new
        m, basis = fit(u[sel])
    z, zg = (u - m) @ basis, (g - m) @ basis
    p = np.linalg.solve(np.vstack([zg.T, np.ones(c)]), np.vstack([z.T, np.ones(n)])).T
    lo = np.where(finite, p.min(1), -np.inf)
    kept = lo >= p_min
    if kept.sum() < n - f:
        kept = np.zeros(n, bool)
        kept[np.argsort(-lo, kind="stable")[: n - f]] = True
    kept &= finite
    if not kept.any():
        return np.zeros(d), kept
    return z[kept].mean(0) @ basis.T + m, kept
