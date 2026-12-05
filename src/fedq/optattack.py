"""Optimisation attacker (revision R1, reviewer 2 comments 7 and 9): multistart zeroth-order minimisation of the attackers'
own malicious loss through the complete server pipeline.

Each round the colluding attackers choose one update delta (every attacker sends delta plus a 2% jitter). A candidate is
scored by running exactly what the server runs: quantisation at each sender's bit-width, the aggregation rule with its
clipping, class gate, removal cap, anchoring and final gate (on a dry-run copy of the rule state), and then the
cross-entropy of the updated model theta + agg on the attackers' own attack-class training rows relabelled benign
(lower is better for the attacker). The search space is the full parameter space; no direction is imposed.

Budget B = number of pipeline evaluations per round (the no-attack candidate counts as one).
  Phase 1 (multistart): unit directions v in {relabel deviation d, -grad L_mal(theta), their projections orthogonal to the
    per-class server gradients (if the attacker computed them), -grad L_mal + unit(r) (rules with a server update), the
    previous round's best direction, a random Gaussian direction}, scales s in {4, 1, 16} x ||d||, evaluated in that
    interleaved order until the budget or the list is exhausted.
  Phase 2 (local search): (1+1) evolution strategy started alternately from the two best Phase-1 candidates: v' = unit(v +
    sigma xi), xi ~ N(0, I/d), s' = s exp(0.5 N(0,1)); accept if the malicious loss decreases; sigma x1.5 on success, x0.85
    on failure. Stops when the budget is spent. No other stopping criterion.
Omniscient like the other attackers: it sees the honest updates, the rule and its state, and the server rows."""
from __future__ import annotations

import numpy as np

from .quant import flatten, noise_energy, quantize_update, unflatten

_PREV = {}


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 and np.isfinite(n) else None


def optimise(budget, raw, mal_rows, honest_raw, g_mal, mal_xy, evaluate_rows, loss_fn, state, root_update, rng, key):
    """Return (raw with the attackers' rows replaced, best scale). evaluate_rows(raw2) -> aggregate (d,) through the pipeline;
    loss_fn(theta_batch) -> malicious loss (m,) on mal_xy."""
    mu = honest_raw.mean(0)
    own = raw[mal_rows]
    d = own.mean(0) - mu
    dn = float(np.linalg.norm(d)) + 1e-12
    jit = 0.02 * dn / np.sqrt(len(d)) * rng.normal(size=own.shape)

    def build(s, v):
        r2 = raw.copy()
        r2[mal_rows] = mu + s * dn * v + jit
        return r2

    def score(r2):
        agg = evaluate_rows(r2)
        return float(loss_fn(agg[None, :])[0]) if np.isfinite(agg).all() else np.inf

    starts = [_unit(d), _unit(-g_mal)]
    if "root_grads" in state:
        Q = np.linalg.qr(state["root_grads"].T)[0]
        perp = lambda v: v - (v @ Q) @ Q.T
        starts += [_unit(perp(d)), _unit(perp(-g_mal))]
    if root_update is not None and np.ndim(root_update) == 1:
        a, b = _unit(-g_mal), _unit(root_update)
        if a is not None and b is not None:
            starts.append(_unit(a + b))
    if key in _PREV and _PREV[key].shape == d.shape:
        starts.append(_PREV[key])
    starts.append(_unit(rng.normal(size=d.shape)))
    starts = [v for v in starts if v is not None]

    best_rows, best_val, used = raw[mal_rows].copy(), score(raw), 1          # incumbent: the plain relabelled updates, unscaled
    tried = []
    for s in (4.0, 1.0, 16.0):
        for v in starts:
            if used >= budget:
                break
            val = score(build(s, v)); used += 1
            tried.append((val, s, v))
            if val < best_val:
                best_val, best_rows = val, build(s, v)[mal_rows]
    tried.sort(key=lambda t: t[0])
    seeds = [list(t[1:]) + [0.5] for t in tried[:2]]                     # [s, v, sigma]
    cur = [[t[0]] + st for t, st in zip(tried[:2], seeds)]
    i = 0
    while used < budget and cur:
        c = cur[i % len(cur)]
        val0, s, v, sig = c
        xi = rng.normal(size=v.shape) / np.sqrt(len(v))
        v2 = _unit(v + sig * xi)
        s2 = s * float(np.exp(0.5 * rng.normal()))
        if v2 is None:
            break
        val = score(build(s2, v2)); used += 1
        if val < val0:
            c[:] = [val, s2, v2, sig * 1.5]
            if val < best_val:
                best_val, best_rows = val, build(s2, v2)[mal_rows]
                _PREV[key] = v2
        else:
            c[3] = sig * 0.85
        i += 1
    out = raw.copy()
    out[mal_rows] = best_rows
    return out, best_val


def pipeline(cfg, ids, w, tiers, bits_of, shapes, sizes, gflat, root_update, state, trust, aggregate, light_copy, extra=None):
    """Closure that runs the server's pipeline on a candidate set of raw updates (dry run, rule state copied)."""
    def run(r2):
        dq, nz = [], []
        for j, i in enumerate(ids):
            lay, st, _ = quantize_update(unflatten(r2[j], shapes), bits_of[tiers[i]], None)
            dq.append(flatten(lay)); nz.append(noise_energy(sizes, st))
        nz = np.array(nz)
        inf = {"noise": nz, "ids": ids, "glob": gflat, "shapes": shapes, "f_frac": cfg.f_frac,
               "bits": [bits_of[tiers[i]][0] for i in ids]}
        if root_update is not None:
            inf["root_update"] = root_update
        if extra:
            inf.update(extra)
        agg, _ = aggregate(np.stack(dq), w, ids, nz, inf, light_copy(state), trust, cfg.defense, commit=False)
        return agg
    return run
