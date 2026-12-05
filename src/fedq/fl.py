"""Federated simulator: mixed-precision clients, Byzantine attackers, pluggable aggregation."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, asdict, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from . import attacks as A
from . import defenses as D
from . import validated as V
from .quant import flatten, noise_energy, quantize_update, unflatten
from .trust import NoiseAwareTrust

torch.set_num_threads(1)

# bit-width per tier for every layer tensor
TIER_BITS = {"mcu": 4, "pi": 8, "phone": 16}


@dataclass
class Config:
    dataset: str = "nbaiot"
    seed: int = 0
    rounds: int = 100                # frozen protocol (docs/frozen_protocol.md): chosen on validation F1
    clients_per_round: int = 20
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 0.2
    hidden: tuple = (64, 32)
    defense: str = "fedavg"          # fedavg median trimmed_mean multikrum cclip rfa fltrust nat nat_naive
    attack: str = "none"             # none sign_flip gaussian ipm alie min_max noise_cover label_flip
    mal_frac: float = 0.2
    budget_bits: int = 0             # noise_cover control: size the hiding budget as if the attacker used this many bits
    mal_tier: str = "any"            # any | mcu (attackers concentrated in the lowest-bit tier)
    tier_mix: tuple = (0.4, 0.4, 0.2)  # share of mcu, pi, phone clients
    tier_bits: dict = field(default_factory=lambda: dict(TIER_BITS))
    uniform_bits: int = 0            # if > 0 every client uses this many bits
    stochastic: bool = False
    s_max: float = 6.0               # adaptive evasion attacker: largest poisoning scale searched
    eval_split: str = "val"          # "val" for all tuning; "test" only for the frozen final grid
    prox_mu: float = 0.0             # FedProx proximal weight (0 = plain local SGD)
    downlink_bits: int = 0           # if > 0 the broadcast global model is quantized to this many bits
    boost: float = 1.0               # backdoor model-replacement scale applied to attacker updates
    poison_frac: float = 0.5         # share of an attacker's attack-class rows that carry the trigger
    root_per_class: int = 40         # FLTrust root set size per class
    root_source: str = "pooled"       # pooled | single_device | attack_only (post-freeze)
    max_excl: float = 0.0            # nat2: cap on the share of clients a round may exclude
    trust: dict = field(default_factory=dict)  # kwargs for NoiseAwareTrust
    # post-freeze additions (Addendum 4); the defaults reproduce the frozen behaviour exactly
    f_frac: float = 0.2              # attacker share assumed by Multi-Krum, Bulyan, trimmed mean, DnC and NNM
    banned: tuple = ()               # clients removed from training (FLDetector restarts)
    attacker_knows_root: bool = True  # tailored attacks against FLTrust may use the server's root update
    root_flip: float = 0.0           # Addendum 10 stress test: share of the server rows whose label is flipped (contaminated root)
    # revision R1 additions (2026-12). Defaults reproduce the earlier behaviour; fields at their default are left out of the run
    # hash (scripts/run_grid.cid), so earlier run files keep their names.
    arch: str = "mlp"                # mlp | cnn1d | gru (fedq.generic)
    root_seeded: bool = False        # draw the server rows per run seed (stream 11) instead of the loader's fixed draw
    root_drop_fine: int = -1         # fine class left out of the server rows (missing malware family)
    heldout: int = 0                 # 1: the devices that supply the server rows (root_source='heldout') leave the federation
    holdout_per_class: int = 40      # diagnostics only: independent holdout rows per class drawn from pooled validation rows
    opt_budget: int = 32             # evade_opt: pipeline evaluations per round
    tailor_k: int = 8                # rule-in-the-loop attackers: number of scales searched (1, 2, 4 or 8)
    root_stratify: str = ""          # "fine": root_per_class server rows per malware family (fine class) instead of per task class
    drop_tier: tuple = ()            # revision R1: per-round non-response probability of honest MCU, Pi and phone clients
    gate_groups: str = ""            # "fine": the gate (and the gate-aware attacker) test every malware family of the server rows separately


R1_DEFAULTS = {"arch": "mlp", "root_seeded": False, "root_drop_fine": -1, "heldout": 0, "holdout_per_class": 40,
               "opt_budget": 32, "tailor_k": 8, "root_stratify": "", "gate_groups": "", "drop_tier": ()}
RELABEL = ("evade", "evade_adaptive", "evade_tailored", "evade_gate", "evade_span", "evade_opt")
_FUN = None             # model-agnostic loss functions of the current run (None: the MLP NumPy path)
_SPAN_DIMS = []         # feasible dimension of the projection-aware attacker, per round (diagnostics)


def make_model(n_in, n_out, hidden, arch="mlp"):
    if arch != "mlp":
        from . import generic
        return generic.make(arch, n_in, n_out)
    dims = [n_in, *hidden, n_out]
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def get_params(model):
    return [p.detach().cpu().numpy().astype(np.float64).copy() for p in model.parameters()]


def set_params(model, arrays):
    with torch.no_grad():
        for p, a in zip(model.parameters(), arrays):
            p.copy_(torch.from_numpy(np.asarray(a, dtype=np.float32)))


def stream(seed, *keys):
    """Independent, reproducible RNG stream. Separate streams for tiers, attackers, client selection and
    attack noise keep runs that share a seed paired: changing the attack or the precision setting does not
    change who is selected, who attacks, or the order of local mini-batches."""
    return np.random.default_rng([int(seed), *[int(k) for k in keys]])


def local_train(model, x, y, epochs, bs, lr, gen, prox_mu=0.0, ref=None):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    n = len(x)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            F.cross_entropy(model(x[idx]), y[idx]).backward()
            if prox_mu > 0.0 and ref is not None:
                for p_, r_ in zip(model.parameters(), ref):
                    p_.grad.add_(prox_mu * (p_.detach() - r_))
            opt.step()


# ---- backdoor trigger (tabular): a fixed pattern on a few standardized features ----
TRIGGER_K, TRIGGER_VAL = 8, 4.0


def trigger_idx(n_features):
    return np.random.default_rng(1234).choice(n_features, size=min(TRIGGER_K, n_features), replace=False)


def apply_trigger(x, idx):
    x = x.clone()
    x[:, idx] = TRIGGER_VAL
    return x


@torch.no_grad()
def predict(model, x):
    model.eval()
    return model(x).argmax(1).numpy()


def assign_tiers(n, mix, rng):  # always called, also in uniform-precision runs, so attackers match across settings
    names = ["mcu", "pi", "phone"]
    counts = np.floor(np.array(mix) * n).astype(int)
    counts[1] += n - counts.sum()
    tiers = np.repeat(names, counts)
    rng.shuffle(tiers)
    return list(tiers)


def pick_malicious(tiers, cfg, rng):
    n = len(tiers)
    k = int(round(cfg.mal_frac * n))
    if cfg.attack == "none" or k == 0:
        return np.zeros(n, bool)
    pool = [i for i, t in enumerate(tiers) if cfg.mal_tier == "any" or t == cfg.mal_tier]
    if not pool:  # e.g. uniform precision has no low-bit tier: attackers are drawn from everyone
        pool = list(range(n))
    k = min(k, len(pool))
    mal = np.zeros(n, bool)
    mal[rng.choice(pool, size=k, replace=False)] = True
    return mal


def evaluate(model, data, tiers, split="val"):
    tidx = trigger_idx(data["n_features"])
    preds, ys, tier_of = [], [], []
    for c, t in zip(data["clients"], tiers):
        xe, ye = c["x_" + split], c["y_" + split]
        if len(xe) == 0:
            continue
        preds.append(predict(model, xe))
        ys.append(ye.numpy())
        tier_of.append(np.full(len(xe), t))
    p, y, t = np.concatenate(preds), np.concatenate(ys), np.concatenate(tier_of)
    out = {"f1": f1_score(y, p, average="macro", zero_division=0), "acc": float((p == y).mean())}
    atk = y > 0
    out["miss"] = float((p[atk] == 0).mean()) if atk.any() else 0.0   # attack traffic called benign
    out["fpr"] = float((p[~atk] > 0).mean()) if (~atk).any() else 0.0
    # backdoor success: attack-class rows carrying the trigger that are called benign
    xa = torch.cat([apply_trigger(c["x_" + split], tidx)[c["y_" + split] > 0] for c in data["clients"] if len(c["x_" + split])])
    out["asr"] = float((predict(model, xa) == 0).mean()) if len(xa) else 0.0
    for name in ("mcu", "pi", "phone"):
        m = t == name
        if m.any():
            out["f1_" + name] = f1_score(y[m], p[m], average="macro", zero_division=0)
    if all("yf_" + split in c for c in data["clients"]):        # per fine class: share called benign (post-freeze)
        yf = np.concatenate([c["yf_" + split].numpy() for c in data["clients"] if len(c["x_" + split])])
        out["benign_rate_by_class"] = {int(k): float((p[yf == k] == 0).mean()) for k in np.unique(yf)}
        C = int(data["n_classes"])                                 # revision R1: per-family predictions
        out["pred_by_fine"] = {int(k): np.bincount(p[yf == k], minlength=C).tolist() for k in np.unique(yf)}
    C = int(data["n_classes"])                                     # revision R1: confusion matrix of the task classes
    cm = np.zeros((C, C), int)
    np.add.at(cm, (y.astype(int), p.astype(int)), 1)
    out["confusion"] = cm.tolist()
    out["recall_by_class"] = {int(k): float(cm[k, k] / cm[k].sum()) for k in range(C) if cm[k].sum()}
    if all("fresh_" + split in c for c in data["clients"]):    # revision R1: rows of this realization that no earlier realization used
        fm = np.concatenate([c["fresh_" + split] for c in data["clients"] if len(c["x_" + split])])
        if fm.any():
            fa = atk[fm]
            out["fresh"] = {"n": int(fm.sum()), "n_attack": int(fa.sum()), "f1": f1_score(y[fm], p[fm], average="macro", zero_division=0),
                            "miss": float((p[fm][fa] == 0).mean()) if fa.any() else float("nan"),
                            "fpr": float((p[fm][~fa] > 0).mean()) if (~fa).any() else float("nan")}
    return out


def aggregate(deq, w, ids, noise, info, state, trust, defense, commit=True):
    """Apply the named aggregation rule. commit=False probes without changing trust state."""
    if trust is not None:
        t = trust if commit else copy.deepcopy(trust)
        agg, kept, _, _ = t.aggregate(deq, w, ids, noise)
        return agg, kept
    fnd = {"bulyan": D.bulyan, "flame": D.flame_lite, "fedavg": D.fedavg, "median": D.median, "trimmed_mean": D.trimmed_mean,
           "multikrum": D.multikrum, "multikrum_na": D.multikrum_na, "cclip": D.centered_clipping, "rfa": D.geometric_median,
           "fltrust": D.fltrust}
    fnd.update({"bk_median": D.bucketing(D.median), "bk_multikrum": D.bucketing(D.multikrum),
                "bk_rfa": D.bucketing(D.geometric_median), "bk_cclip": D.bucketing(D.centered_clipping)})
    fnd.update({"flame_full": D.flame, "freqfed": D.freqfed, "dnc": D.dnc, "foolsgold": D.foolsgold,
                "fldetector": D.fldetector, "fldetector_na": D.fldetector_na, "nnm_tm": D.nnm(D.trimmed_mean), "nnm_rfa": D.nnm(D.geometric_median),
                "nnm_cclip": D.nnm(D.centered_clipping), "boba": D.boba})
    if _FUN is not None:
        info.setdefault("loss_rows", _FUN.loss_rows)
        info.setdefault("row_grads", _FUN.row_grads)
    if V.needs_root(defense):
        return V.get(defense)(deq, w, info, state)
    return fnd[defense](deq, w, info, state)


TAILOR_SCALES = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
TAILOR_SUBSETS = {1: (8.0,), 2: (2.0, 16.0), 4: (1.0, 4.0, 16.0, 64.0), 8: TAILOR_SCALES}   # revision R1: search-budget curve


def tailored(cfg, raw, is_mal, ids, honest_raw, w, tiers, bits_of, shapes, sizes, root_update, gflat, state, trust, rng):
    """Rule-in-the-loop attacks (omniscient: honest updates, rule and server state are known). Each round the attackers
    try every candidate below, quantize it as the server would, run the defense on a copy of its state, and keep the
    candidate that maximizes the objective.
    evade_tailored: targeted evasion. Attackers trained on relabelled data (attack -> benign); candidate updates are
      mu_h + s * d with d their mean deviation from the honest mean (colluding, with small jitter) or their own
      deviations (independent), s in TAILOR_SCALES; objective = component of the aggregate along d.
    agr_tailored: untargeted AGR-tailored attack of Shejwalkar and Houmansadr (NDSS 2021): mu_h + g * |mu_h| * p for
      p in {-unit(mu_h), -unit(std), -unit(sign(mu_h))}, g in TAILOR_SCALES; objective = ||aggregate - mu_h||.
    Against FLTrust (attacker_knows_root) every candidate is also tried with b * |d| * unit(root update), b in {1, 3},
    added, to raise its trust score. Scale 0 (no attack) is always a candidate."""
    mu_h = honest_raw.mean(0)
    mal_rows = np.where(is_mal)[0]
    refs = [0.0]
    if (cfg.defense == "fltrust" or cfg.defense.startswith(("cvat", "cvae"))) and cfg.attacker_knows_root and root_update is not None:
        ru = root_update / (np.linalg.norm(root_update) + 1e-12)
        refs += [1.0 * ru, 3.0 * ru]
    elif cfg.attack == "evade_span" and cfg.defense.startswith("cvap") and root_update is not None:   # Addendum 17: buy descent with the server update
        refs += [root_update / (np.linalg.norm(root_update) + 1e-12)]
    if cfg.attack in ("evade_tailored", "evade_gate", "evade_span"):
        own = raw[mal_rows]
        d = own.mean(0) - mu_h
        dn = float(np.linalg.norm(d)) + 1e-12
        jit = 0.02 * dn / np.sqrt(len(d)) * rng.normal(size=own.shape)
        bases = {"collude": np.repeat(d[None, :], len(mal_rows), 0) + jit, "indep": own - mu_h}
        if cfg.attack in ("evade_gate", "evade_span") and "root_grads" in state:     # Addendum 10: poison orthogonal to the gate's per-class loss gradients
            Q = np.linalg.qr(state["root_grads"].T)[0]
            proj = lambda v: v - (v @ Q) @ Q.T
            bases["collude_perp"] = np.repeat(proj(d)[None, :], len(mal_rows), 0) + jit
            bases["indep_perp"] = proj(own - mu_h)
            if cfg.attack == "evade_span" and "root_xy" in state and root_update is not None:   # Addendum 17: stay inside the projection, invisible to the class means
                from . import projected as PJ
                binfo = {"glob": gflat, "shapes": shapes, "root_update": root_update}
                if _FUN is not None:
                    binfo["row_grads"] = _FUN.row_grads
                rt = float(dict(kv.split("=") for kv in cfg.defense.split(":", 1)[1].split(",") if "=" in kv).get("rank_tol", 0)) if ":" in cfg.defense else 0.0
                Qs = PJ.basis(binfo, state, rt or None)                 # revision R1: the attacker uses the defense's own basis
                inside = lambda v: (v @ Qs) @ Qs.T
                PQ = Qs.T @ Q                                    # feasible set: span(Qs) orthogonal to the class gradients
                _SPAN_DIMS.append([int(Qs.shape[1]), int(Qs.shape[1] - np.linalg.matrix_rank(PQ))])
                bases["collude_span"] = np.repeat(proj(inside(d))[None, :], len(mal_rows), 0) + jit
                bases["indep_span"] = proj(inside(own - mu_h))
        cands = [(0.0, "collude", 0)] + [(s_, m_, k) for s_ in TAILOR_SUBSETS[cfg.tailor_k] for m_ in bases for k in range(len(refs))]
        build = lambda s_, m_, k: mu_h + s_ * bases[m_] + (refs[k] * s_ * dn if k else 0.0)
        score = lambda agg: float(agg @ (d / dn))
    else:
        nm = float(np.linalg.norm(mu_h)) + 1e-12
        unit = lambda x: x / (np.linalg.norm(x) + 1e-12)
        perts = {"unit": -unit(mu_h), "std": -unit(honest_raw.std(0)), "sign": -unit(np.sign(mu_h))}
        jit = 0.02 * nm / np.sqrt(len(mu_h)) * rng.normal(size=(len(mal_rows), len(mu_h)))
        cands = [(0.0, "unit", 0)] + [(s_, m_, k) for s_ in TAILOR_SUBSETS[cfg.tailor_k] for m_ in perts for k in range(len(refs))]
        build = lambda s_, m_, k: mu_h + jit + s_ * nm * perts[m_] + (refs[k] * s_ * nm if k else 0.0)
        score = lambda agg: float(np.linalg.norm(agg - mu_h))
    best, best_val, best_rows = 0.0, -np.inf, None
    for s_, m_, k in cands:
        r2 = raw.copy()
        r2[mal_rows] = build(s_, m_, k)
        dq, nz = [], []
        for j, i in enumerate(ids):
            lay, st, _ = quantize_update(unflatten(r2[j], shapes), bits_of[tiers[i]], None)
            dq.append(flatten(lay)); nz.append(noise_energy(sizes, st))
        nz = np.array(nz)
        inf = {"noise": nz, "ids": ids, "glob": gflat, "shapes": shapes, "f_frac": cfg.f_frac,
               "bits": [bits_of[tiers[i]][0] for i in ids]}
        if root_update is not None:
            inf["root_update"] = root_update
        agg, _ = aggregate(np.stack(dq), w, ids, nz, inf, D._light_copy(state), trust, cfg.defense, commit=False)
        val = score(agg) if np.isfinite(agg).all() else -np.inf
        if val > best_val:
            best, best_val, best_rows = s_, val, r2[mal_rows]
    raw = raw.copy()
    raw[mal_rows] = best_rows
    return raw, best


def run_fldetector(cfg: Config, data: dict, max_phases: int = 5):
    """FLDetector protocol: train with detection; when clients are flagged, remove them and restart training from
    scratch; stop when a phase finishes all rounds without a detection (or after max_phases)."""
    banned, phases = set(cfg.banned), []
    for _ in range(max_phases):
        res = run(replace(cfg, banned=tuple(sorted(banned))), data)
        f = res["fld"]
        phases.append({"banned": sorted(banned), "flagged": f["flagged"], "round": f["round"]})
        if not f["flagged"]:
            break
        banned |= set(f["flagged"])
    mal = set(res["fld"]["malicious"])
    removed = set().union(*[set(p["flagged"]) for p in phases]) if phases else set()
    res["fld_phases"] = phases
    res["fld_removed_mal"], res["fld_removed_honest"] = len(removed & mal), len(removed - mal)
    res["fld_total_rounds"] = int(sum(p["round"] or cfg.rounds for p in phases))
    return res


def heldout_devices(data, k_rows):
    """Revision R1 (server rows from outside the federation): the smallest-first set of devices whose training rows hold at
    least k_rows rows of every task class, while the remaining clients still hold every class. Deterministic."""
    devs = sorted({c["device"] for c in data["clients"]})
    size = {d: sum(len(c["y_train"]) for c in data["clients"] if c["device"] == d) for d in devs}
    classes = range(int(data["n_classes"]))
    count = lambda ds: {k: sum(int((c["y_train"] == k).sum()) for c in data["clients"] if c["device"] in ds) for k in classes}
    chosen = []
    for d in sorted(devs, key=lambda d: (size[d], d)):
        rest = set(devs) - set(chosen) - {d}
        if min(count(rest).values()) == 0:
            continue
        chosen.append(d)
        if min(count(set(chosen)).values()) >= k_rows:
            return chosen
    return None


def draw_root(cfg, data):
    """Revision R1 server rows: source pooled (federation training rows), val (pooled validation rows: later in every
    stream, never trained on), or heldout (training rows of devices outside the federation); per-seed draw (stream 11) of
    root_per_class rows per task class; root_drop_fine removes one fine class (a malware family the server never saw)."""
    src = data["heldout_clients"] if cfg.root_source == "heldout" else data["clients"]
    part = "val" if cfg.root_source == "val" else "train"
    x = torch.cat([c["x_" + part] for c in src]); y = torch.cat([c["y_" + part] for c in src])
    yf = torch.cat([c["yf_" + part] for c in src])
    keep = (yf != cfg.root_drop_fine).numpy()
    rng = stream(cfg.seed, 11)
    lab = (yf if cfg.root_stratify == "fine" else y).numpy()
    idx = np.concatenate([rng.choice(np.where((lab == k) & keep)[0], size=min(cfg.root_per_class, int(((lab == k) & keep).sum())),
                                     replace=False) for k in np.unique(lab[keep])])
    return {"x": x[idx], "y": y[idx], "yf": yf[idx]}


def run(cfg: Config, data: dict, log=None):
    global _FUN
    t0 = time.time()
    if cfg.heldout:                                        # revision R1: devices supplying the server rows leave the federation
        hd = heldout_devices(data, cfg.root_per_class)
        if hd is None:
            raise ValueError("no held-out device set covers every class")
        data = dict(data, clients=[c for c in data["clients"] if c["device"] not in hd],
                    heldout_clients=[c for c in data["clients"] if c["device"] in hd])
    _SPAN_DIMS.clear()
    from . import optattack as _OA
    _OA._PREV.clear()                                      # revision R1: no state of the optimizing attacker crosses runs
    sel_rng, tier_rng, mal_rng = stream(cfg.seed, 3), stream(cfg.seed, 1), stream(cfg.seed, 2)
    torch.manual_seed(cfg.seed)
    tidx = trigger_idx(data["n_features"])
    rsrc = data["root"] if cfg.root_source in ("pooled", "attack_only") else data.get("root_single", data["root"])
    if cfg.root_source == "attack_only":                 # server holds public attack traffic only (post-freeze option)
        rsrc = {"x": rsrc["x"][rsrc["y"] > 0], "y": rsrc["y"][rsrc["y"] > 0]}
    ry = rsrc["y"].numpy()
    keep = np.concatenate([np.where(ry == k)[0][:cfg.root_per_class] for k in np.unique(ry)])
    root = {"x": rsrc["x"][keep], "y": rsrc["y"][keep]}
    if cfg.root_seeded or cfg.heldout or cfg.root_drop_fine >= 0 or cfg.root_source in ("val", "heldout") or cfg.root_stratify or cfg.gate_groups:
        root = draw_root(cfg, data)
    if cfg.root_flip > 0:                                # contaminated server rows: random labels moved to another class
        fr = stream(cfg.seed, 9)
        sel = fr.choice(len(root["y"]), size=int(round(cfg.root_flip * len(root["y"]))), replace=False)
        yy = root["y"].clone(); k = int(data["n_classes"])
        yy[sel] = (yy[sel] + 1 + torch.from_numpy(fr.integers(0, k - 1, size=len(sel)))) % k
        root = {"x": root["x"], "y": yy}
    n_clients = len(data["clients"])
    model = make_model(data["n_features"], data["n_classes"], cfg.hidden, cfg.arch)
    if cfg.arch != "mlp":
        from . import generic
        _FUN = generic.Functional(copy.deepcopy(model))
    else:
        _FUN = None
    shapes = [p.shape for p in model.parameters()]
    sizes = [int(np.prod(s)) for s in shapes]
    glob = get_params(model)

    tiers = assign_tiers(n_clients, cfg.tier_mix, tier_rng)
    bits_of = {t: [cfg.uniform_bits or cfg.tier_bits[t]] * len(shapes) for t in set(tiers)}
    mal = pick_malicious(tiers, cfg, mal_rng)
    trust = None
    if cfg.defense in ("nat", "nat_naive", "nat2"):
        kw = dict(cfg.trust)
        kw.setdefault("noise_aware", cfg.defense != "nat_naive")
        if cfg.defense == "nat2":
            kw.setdefault("latch", False); kw.setdefault("max_excl", cfg.max_excl or 0.3)
        trust = NoiseAwareTrust(n_clients=n_clients, **kw)
    state = {}
    if V.needs_root(cfg.defense):                       # Addendum 10: the gate validates on the server rows
        state["root_xy"] = (root["x"].numpy().astype(np.float64), root["y"].numpy())
        if cfg.gate_groups == "fine":                   # revision R1: family-level gate on the same rows
            state["root_groups"] = root["yf"].numpy()
        if cfg.holdout_per_class > 0:                   # revision R1 diagnostics: independent trusted holdout (pooled validation rows)
            xv = torch.cat([c["x_val"] for c in data["clients"]]).numpy().astype(np.float64)
            yv = torch.cat([c["y_val"] for c in data["clients"]]).numpy()
            yvf = torch.cat([c["yf_val"] for c in data["clients"]]).numpy()
            hl = yvf if cfg.gate_groups == "fine" else yv          # one holdout draw per gate group
            hr = stream(cfg.seed, 12)
            hi = np.concatenate([hr.choice(np.where(hl == k)[0], size=min(cfg.holdout_per_class, int((hl == k).sum())), replace=False)
                                 for k in np.unique(hl)])
            state["holdout_xy"] = (xv[hi], yv[hi])
            if cfg.gate_groups == "fine":
                state["holdout_groups"] = yvf[hi]
    diag_rounds = []
    qrng = stream(cfg.seed, 5) if cfg.stochastic else None

    hist = {"round": [], "f1": [], "acc": []}
    excl = {t: [0, 0] for t in ("mcu", "pi", "phone")}      # honest excluded / honest seen
    det = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
    up_bytes = 0
    down_bytes = 0
    srv_time = 0.0
    adapt_scales = []

    for r in range(cfg.rounds):
        rng = stream(cfg.seed, 4, r)                          # attack randomness, fresh each round
        ids = np.sort(sel_rng.choice(n_clients, size=min(cfg.clients_per_round, n_clients), replace=False))
        if cfg.banned:
            ids = np.array([i for i in ids if int(i) not in set(cfg.banned)])
        if cfg.drop_tier:                                       # revision R1: honest clients of a tier fail to respond with its probability
            dr = stream(cfg.seed, 14, r)                        # (attackers always respond: worst case)
            pdrop = dict(zip(("mcu", "pi", "phone"), cfg.drop_tier))
            keep = np.array([bool(mal[i]) or dr.random() >= pdrop.get(tiers[i], 0.0) for i in ids])
            if keep.sum() >= 2:
                ids = ids[keep]
        # the model every client receives (optionally quantized on the downlink)
        if cfg.downlink_bits:
            q_layers, _, nb_down = quantize_update(glob, [cfg.downlink_bits] * len(shapes))
            recv = [np.asarray(a, float) for a in q_layers]
            down_bytes += nb_down * len(ids)
        else:
            recv = glob
            down_bytes += sum(sizes) * 4 * len(ids)             # float32 broadcast
        # honest local updates for everyone selected (attackers train honestly first)
        raw, w = [], []
        for i in ids:
            c = data["clients"][i]
            set_params(model, recv)
            ref = [torch.from_numpy(np.asarray(a, np.float32)) for a in recv] if cfg.prox_mu > 0 else None
            x, y = c["x_train"], c["y_train"]
            if mal[i] and cfg.attack == "label_flip":
                y = torch.from_numpy(A.flip_labels(y.numpy(), data["n_classes"], stream(cfg.seed, 6, i)))
            elif mal[i] and cfg.attack in RELABEL:
                y = torch.zeros_like(y)                      # relabel every sample as benign (class 0)
            elif mal[i] and cfg.attack in ("backdoor", "backdoor_mr", "dba"):
                am = np.where(y.numpy() > 0)[0]              # trigger attack-class rows, label them benign
                if len(am):
                    pick = stream(cfg.seed, 7, i, r).choice(am, size=max(1, int(cfg.poison_frac * len(am))), replace=False)
                    ti = tidx if cfg.attack != "dba" else np.array_split(tidx, 4)[int(i) % 4]
                    xp = x[pick].clone(); xp[:, ti] = TRIGGER_VAL
                    x, y = torch.cat([x, xp]), torch.cat([y, torch.zeros(len(pick), dtype=y.dtype)])
            gen = torch.Generator().manual_seed(int(cfg.seed) * 1_000_003 + r * 1009 + int(i))
            local_train(model, x, y, cfg.local_epochs, cfg.batch_size, cfg.lr, gen, cfg.prox_mu, ref)
            upd = flatten([a - b for a, b in zip(get_params(model), recv)])
            if mal[i] and cfg.attack == "backdoor_mr":
                upd = upd * cfg.boost                        # model replacement: boost the poisoned update
            raw.append(upd)
            w.append(len(c["x_train"]))
        raw = np.stack(raw)
        w = np.array(w, float)
        root_update = None
        if cfg.defense == "fltrust" or V.needs_root(cfg.defense):
            rc = root
            set_params(model, recv)
            gen = torch.Generator().manual_seed(int(cfg.seed) * 1_000_003 + r * 1009 + 99_991)
            local_train(model, rc["x"], rc["y"], cfg.local_epochs, cfg.batch_size, cfg.lr, gen)
            root_update = flatten([a - b for a, b in zip(get_params(model), recv)])
        elif cfg.defense == "boba":                         # Addendum 8: one server update per class of the root rows
            cls = []
            for k in np.unique(root["y"].numpy()):
                rk = root["y"] == int(k)
                set_params(model, recv)
                gen = torch.Generator().manual_seed(int(cfg.seed) * 1_000_003 + r * 1009 + 99_991 + 7 * (int(k) + 1))
                local_train(model, root["x"][rk], root["y"][rk], cfg.local_epochs, cfg.batch_size, cfg.lr, gen)
                cls.append(flatten([a - b for a, b in zip(get_params(model), recv)]))
            root_update = np.stack(cls)                     # c x d; passed to the rule as info['root_update']
        if cfg.attack in ("evade_gate", "evade_span", "evade_opt") and "root_xy" in state:   # per-class gradients of the server-row loss at the model clients received
            set_params(model, recv); gs = []
            grp = torch.from_numpy(state["root_groups"]) if "root_groups" in state else root["y"]
            for k in np.unique(grp.numpy()):
                rk = grp == int(k)
                model.zero_grad(); F.cross_entropy(model(root["x"][rk]), root["y"][rk]).backward()
                gs.append(flatten([p.grad.numpy().astype(np.float64) for p in model.parameters()]))
            state["root_grads"] = np.stack(gs)
        is_mal = mal[ids]
        honest_raw = raw[~is_mal] if (~is_mal).any() else raw

        # attackers craft updates
        adaptive = cfg.attack == "evade_adaptive"
        if is_mal.any() and cfg.attack in A.ATTACKS:
            for j, i in enumerate(ids):
                if not is_mal[j]:
                    continue
                fn = A.ATTACKS[cfg.attack]
                kw = dict(rng=rng, n_total=len(ids), n_byz=int(is_mal.sum()))
                if cfg.attack == "fang_tm":
                    kw["glob"] = flatten(recv)
                if cfg.attack == "noise_cover":
                    steps_i = quantize_update(unflatten(raw[j], shapes), [cfg.budget_bits] * len(shapes) if cfg.budget_bits else bits_of[tiers[i]])[1]
                    kw["noise_energy"] = noise_energy(sizes, steps_i)
                raw[j] = fn(raw[j], honest_raw, **kw)
        if adaptive and is_mal.any():
            mu_h = honest_raw.mean(0)
            dirs = raw[is_mal].mean(0) - mu_h          # evasion-trained direction (relabel attack->benign)
            jitter = 0.02 * np.linalg.norm(dirs) / np.sqrt(len(dirs))

            def build(scale):
                r2 = raw.copy()
                for j in np.where(is_mal)[0]:
                    r2[j] = mu_h + scale * dirs + jitter * rng.normal(size=len(dirs))
                return r2

            def excluded_share(scale):
                r2 = build(scale)
                dq, nz = [], []
                for j, i in enumerate(ids):
                    lay, st, _ = quantize_update(unflatten(r2[j], shapes), bits_of[tiers[i]], None)
                    dq.append(flatten(lay)); nz.append(noise_energy(sizes, st))
                dq, nz = np.stack(dq), np.array(nz)
                inf = {"noise": nz, "ids": ids, "glob": flatten(glob), "shapes": shapes, "f_frac": cfg.f_frac,
                       "bits": [bits_of[tiers[i]][0] for i in ids]}
                if cfg.defense in ("fltrust", "boba") or V.needs_root(cfg.defense):
                    inf["root_update"] = root_update
                _, kp = aggregate(dq, w, ids, nz, inf, copy.deepcopy(state), trust, cfg.defense, commit=False)
                return float((~kp[is_mal]).mean())

            if cfg.defense in ("fedavg", "median", "trimmed_mean", "cclip", "rfa"):
                best = cfg.s_max                            # no exclusion rule to evade: use the full budget
            else:
                lo, hi = 0.0, cfg.s_max
                if excluded_share(hi) <= 0.5:
                    best = hi
                else:
                    for _ in range(7):
                        mid = (lo + hi) / 2
                        if excluded_share(mid) <= 0.5:
                            lo = mid
                        else:
                            hi = mid
                    best = lo
            raw = build(best)
            adapt_scales.append(best)

        if cfg.attack in ("agr_tailored", "evade_tailored", "evade_gate", "evade_span") and is_mal.any():
            raw, best = tailored(cfg, raw, is_mal, ids, honest_raw, w, tiers, bits_of, shapes, sizes, root_update,
                                 flatten(glob), state, trust, rng)
            adapt_scales.append(best)
        if cfg.attack == "evade_opt" and is_mal.any():   # revision R1: optimise the malicious loss through the whole pipeline
            from . import optattack as OA
            mal_ids = [int(i) for i, m_ in zip(ids, is_mal) if m_]
            xm = torch.cat([data["clients"][i]["x_train"][data["clients"][i]["y_train"] > 0] for i in mal_ids])
            if len(xm) == 0:
                xm = torch.cat([data["clients"][i]["x_train"] for i in mal_ids])
            pick = stream(cfg.seed, 13, r).choice(len(xm), size=min(256, len(xm)), replace=False)
            xm = xm[np.sort(pick)]
            ym = torch.zeros(len(xm), dtype=torch.long)
            set_params(model, recv); model.zero_grad()
            F.cross_entropy(model(xm), ym).backward()
            g_mal = flatten([p_.grad.numpy().astype(np.float64) for p_ in model.parameters()])
            gfl = flatten(glob)
            xmn, ymn = xm.numpy().astype(np.float64), ym.numpy()
            lossf = (lambda A: _FUN.loss_rows(gfl[None, :] + A, xmn, ymn).mean(1)) if _FUN is not None else \
                    (lambda A: V._ce_rows(gfl[None, :] + A, shapes, xmn, ymn).mean(1))
            pipe = OA.pipeline(cfg, ids, w, tiers, bits_of, shapes, sizes, gfl, root_update, state, trust, aggregate, D._light_copy)
            raw, best = OA.optimise(cfg.opt_budget, raw, np.where(is_mal)[0], honest_raw, g_mal, (xmn, ymn), pipe, lossf, state,
                                    root_update, rng, (cfg.seed, cfg.dataset, cfg.defense, cfg.mal_frac, cfg.opt_budget))
            adapt_scales.append(best)

        # quantize each update at its tier's bit-widths (this is what the server receives)
        deq, noise = [], []
        for j, i in enumerate(ids):
            lay, steps, nb = quantize_update(unflatten(raw[j], shapes), bits_of[tiers[i]], qrng)
            deq.append(flatten(lay))
            noise.append(noise_energy(sizes, steps, cfg.stochastic))
            up_bytes += nb
        deq, noise = np.stack(deq), np.array(noise)

        ts = time.time()
        info = {"noise": noise, "ids": ids, "glob": flatten(glob), "shapes": shapes, "f_frac": cfg.f_frac,
                "bits": [bits_of[tiers[i]][0] for i in ids]}
        if root_update is not None:
            info["root_update"] = root_update
        if V.needs_root(cfg.defense):
            info["diag"] = {}
        agg, kept = aggregate(deq, w, ids, noise, info, state, trust, cfg.defense, commit=True)
        srv_time += time.time() - ts
        if info.get("diag"):
            dg = info.pop("diag")
            dg.update(round=r + 1, kept_mal=int((kept & is_mal).sum()), kept_honest=int((kept & ~is_mal).sum()),
                      n_mal=int(is_mal.sum()), agg_norm=float(np.linalg.norm(agg)), r_norm=float(np.linalg.norm(root_update)))
            diag_rounds.append(dg)

        for j, i in enumerate(ids):
            if is_mal[j]:
                det["tp" if not kept[j] else "fn"] += 1
            else:
                det["fp" if not kept[j] else "tn"] += 1
                excl[tiers[i]][1] += 1
                excl[tiers[i]][0] += int(not kept[j])

        glob = [g + d for g, d in zip(glob, unflatten(agg, shapes))]
        if state.get("stop"):                                 # FLDetector flagged clients: run_fldetector restarts
            break
        if (r + 1) % 5 == 0 or r == cfg.rounds - 1:
            set_params(model, glob)
            ev = evaluate(model, data, tiers, cfg.eval_split)
            hist["round"].append(r + 1); hist["f1"].append(ev["f1"]); hist["acc"].append(ev["acc"])
            if log:
                log(f"round {r + 1:3d} f1={ev['f1']:.4f} acc={ev['acc']:.4f}")

    set_params(model, glob)
    final = evaluate(model, data, tiers, cfg.eval_split)
    res = {"config": asdict(cfg), "final": final, "hist": hist,
           "honest_excl": {t: (a / b if b else None) for t, (a, b) in excl.items()},
           "honest_excl_all": (sum(a for a, _ in excl.values()) / max(1, sum(b for _, b in excl.values()))),
           "detection": det,
           "mal_tpr": det["tp"] / max(1, det["tp"] + det["fn"]),
           "adaptive_scale_mean": (float(np.mean(adapt_scales)) if adapt_scales else None),
           "bytes_up": up_bytes, "bytes_down": down_bytes, "server_s": srv_time, "wall_s": time.time() - t0}
    if diag_rounds:
        res["diag"] = diag_rounds
    if _SPAN_DIMS:
        res["span_dims"] = list(_SPAN_DIMS)
    if cfg.heldout:
        res["heldout_devices"] = [int(d) for d in heldout_devices(data | {"clients": data["clients"] + data["heldout_clients"]}, cfg.root_per_class)]
    res["n_params"] = int(sum(sizes))
    if cfg.defense in ("fldetector", "fldetector_na"):
        res["fld"] = {"flagged": state.get("fld_flagged", []), "round": state.get("fld_round"),
                      "rounds_run": (state.get("fld_round") or cfg.rounds), "malicious": [int(i) for i in np.where(mal)[0]]}
    return res
