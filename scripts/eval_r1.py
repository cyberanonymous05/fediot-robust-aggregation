"""Verdicts and descriptive tables of the revision tests (docs/preregistration_extension.md, Addendum 19), written and hashed
before any of their test runs. Failures are reported as computed. Every comparison is paired by seed within one grid (one machine).
Usage: python3 -I scripts/eval_r1.py [study ...]  -> results/tables/r1_eval.json and a printed report
Studies: t8 (confirmatory), t9 (multiclass), t10 (server data), t11 (attack budget), t12 (ablation), t13 (architectures), s2 (sensitivity), s3 (availability)."""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_r1 as R  # noqa: E402

DS4 = R.DS4R2
MAJ = (0.5, 0.6)


# ---------------------------------------------------------------- loading
RUNS = {}          # tests may fill this with {grid: [run dicts]} instead of files


def load(grid):
    """list of flat records, one per finished run of the grid"""
    runs = RUNS[grid] if grid in RUNS else [json.loads(p.read_text()) for p in (ROOT / "results" / "runs" / grid).glob("*.json")]
    out = []
    for r in runs:
        if "error" in r:
            continue
        c, f, d = r["config"], r["final"], r.get("diag", [])
        rec = dict(grid=grid, task=r["task"], **{k: c.get(k) for k in ("dataset", "seed", "defense", "attack", "mal_frac", "s_max", "opt_budget",
                   "tailor_k", "root_source", "root_per_class", "root_seeded", "root_drop_fine", "heldout", "arch", "gate_groups", "root_stratify", "drop_tier")})
        fr = f.get("fresh") or {}
        rec.update(fresh_miss=fr.get("miss", float("nan")), fresh_f1=fr.get("f1", float("nan")), fresh_fpr=fr.get("fpr", float("nan")))
        rec.update(f1=f["f1"], miss=f["miss"], fpr=f["fpr"], recall=f.get("recall_by_class", {}), confusion=f.get("confusion"),
                   benign_by_fine=f.get("benign_rate_by_class", {}), excl=r.get("honest_excl_all"), mal_tpr=r.get("mal_tpr"))
        if d:
            z = 0.0 if c["defense"].startswith("cvap") else -0.5
            dep = [x for x in d if not x["deployed_r"]]
            rec.update(diag=dict(
                rounds=len(d), cap_bound=float(np.mean([x["cap_bound"] for x in d])), fallback=float(np.mean([x["deployed_r"] for x in d])),
                fallback_final=float(np.mean([x["fallback"] == "final" for x in d])), fallback_empty=float(np.mean([x["fallback"] == "empty" for x in d])),
                deployed_violation=float(np.mean([x["violates"] and not x["deployed_r"] for x in d])),
                r_violation=float(np.mean([x["stat_r"] > z for x in d])), zero=float(np.mean([x.get("deployed_zero", False) for x in d])),
                hold_violation=float(np.mean([x["hold_out"] > z for x in dep])) if dep and "hold_out" in dep[0] else None,
                hold_minus_server=float(np.mean([x["hold_out"] - x["stat_out"] for x in dep])) if dep and "hold_out" in dep[0] else None,
                hold_r_violation=float(np.mean([x["hold_r"] > z for x in d])) if "hold_r" in d[0] else None,
                hold_out_lt_r=float(np.mean([x["hold_out"] < x["hold_r"] for x in dep])) if dep and "hold_out" in dep[0] else None,
                se_tiny=int(sum(x.get("se_tiny", 0) for x in d)), kept_mal=float(np.mean([x["kept_mal"] / x["n_mal"] for x in d if x["n_mal"]])) if any(x["n_mal"] for x in d) else None,
                kept_honest=float(np.mean([x["kept_honest"] / max(1, x["n"] - x["n_mal"]) for x in d])),
                basis_rank=float(np.mean([x["basis_rank"] for x in d])) if "basis_rank" in d[0] else None,
                basis_k=float(np.mean([x["basis_k"] for x in d])) if "basis_k" in d[0] else None,
                # revision R1: the final test's own statistic (Proposition 1 is about this test, not the loop's)
                final_violation=float(np.mean([x["fviolates"] and not x["deployed_r"] for x in d])) if "fviolates" in d[0] else None,
                fhold_violation=float(np.mean([x["fhold_viol"] for x in dep])) if dep and "fhold_viol" in dep[0] else None,
                fhold_gap=float(np.mean([(not x["fviolates"]) and x["fhold_viol"] for x in dep])) if dep and "fhold_viol" in dep[0] else None,
                fhold_minus_server=float(np.mean([x["fhold_out"] - x["fstat_out"] for x in dep])) if dep and "fhold_out" in dep[0] else None))
        if r.get("span_dims"):
            rec["span_dims"] = np.mean(np.array(r["span_dims"]), 0).tolist()
        out.append(rec)
    return out


def sel(recs, **kw):
    """records matching every given field (None in kw = do not filter)"""
    return [r for r in recs if all(v is None or r.get(k) == v for k, v in kw.items())]


def per_seed(recs, m="miss"):
    return {r["seed"]: r[m] for r in recs}


def family(recs, d, frac, attacks, m="miss", **kw):
    """per-seed maximum of metric m over the listed attackers (each an (attack, extra-filter) pair); {} if a member is missing"""
    fam = []
    for a, extra in attacks:
        fam.append(per_seed(sel(recs, defense=d, attack=a, mal_frac=frac, **{**kw, **extra}), m))
    seeds = set.intersection(*[set(x) for x in fam]) if fam and all(fam) else set()
    return {s: max(x[s] for x in fam) for s in seeds}


def maj_attacks(d, opt=True, adaptive=True, span=None):
    a = []
    if adaptive:
        a.append(("evade_adaptive", {"s_max": 6.0}))
    a += [("evade_tailored", {"tailor_k": 8}), ("evade_gate", {"tailor_k": 8})]
    if opt:
        a.append(("evade_opt", {"opt_budget": 32}))
    if (span if span is not None else d.startswith("cvap")):
        a.append(("evade_span", {"tailor_k": 8}))
    return a


def mean(x):
    return float(np.mean(list(x.values()))) if x else float("nan")


def paired_less(a, b):
    s = sorted(set(a) & set(b))
    if len(s) < 5:
        return float("nan")
    x, y = np.array([a[i] for i in s]), np.array([b[i] for i in s])
    return 1.0 if np.all(x == y) else float(wilcoxon(x, y, alternative="less").pvalue)


def tost_paired(a, b, margin):
    """paired TOST of |mean(a - b)| < margin: the larger of the two one-sided t-test p-values (nan if < 5 pairs)"""
    from scipy import stats
    s = sorted(set(a) & set(b))
    if len(s) < 5:
        return float("nan")
    d = np.array([a[i] - b[i] for i in s])
    if np.all(d == d[0]):
        return 0.0 if abs(d[0]) < margin else 1.0
    p_lo = stats.ttest_1samp(d, -margin, alternative="greater").pvalue
    p_hi = stats.ttest_1samp(d, margin, alternative="less").pvalue
    return float(max(p_lo, p_hi))


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: (np.isnan(ps[i]), ps[i]))
    rej = [False] * len(ps)
    for rank, i in enumerate(order):
        if np.isnan(ps[i]) or ps[i] > alpha / (len(ps) - rank):
            break
        rej[i] = True
    return rej


def diff_ci(a, b):
    """mean paired difference a - b, 95% t interval, Cohen's d_z"""
    from scipy import stats
    s = sorted(set(a) & set(b))
    if len(s) < 3:
        return None
    d = np.array([a[i] - b[i] for i in s])
    m, sd = float(d.mean()), float(d.std(ddof=1))
    h = stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d))
    return {"n": len(d), "mean": m, "lo": m - h, "hi": m + h, "dz": (m / sd if sd > 0 else 0.0)}


def diag_summary(recs):
    out = defaultdict(list)
    for r in recs:
        for k, v in (r.get("diag") or {}).items():
            if v is not None:
                out[k].append(v)
    return {k: float(np.mean(v)) for k, v in out.items()}


def holm_block(tests):
    rej = holm([p for _, p in tests])
    return {n: {"p": p, "reject": bool(x)} for (n, p), x in zip(tests, rej)}


# ---------------------------------------------------------------- test 8: confirmatory, second realization
def t8():
    recs = load("r1_t8")
    out, tests, cells = {}, [], {}
    rules = (R.CVAPF, R.CVAP, R.CVAHF, R.CVAH, R.FL, R.FG)
    for ds in DS4:
        so = per_seed(sel(recs, dataset=ds, defense=R.SO, attack="none"))
        for f in MAJ:
            k = f"{ds}@{f}"
            w = {d: family(recs, d, f, maj_attacks(d), dataset=ds) for d in rules}
            nopt = family(recs, R.CVAPF, f, maj_attacks(R.CVAPF, opt=False), dataset=ds)
            cells[k] = {d: mean(w[d]) for d in rules} | {"server_only": mean(so), "cvapf_without_opt": mean(nopt)}
            tests += [(f"H8.1 {k} CVA-P-F<FLTrust", paired_less(w[R.CVAPF], w[R.FL])), (f"H8.2 {k} CVA-P-F<server", paired_less(w[R.CVAPF], so))]
            out.setdefault("ci", {})[k] = {"cvapf-fltrust": diff_ci(w[R.CVAPF], w[R.FL]), "cvapf-server": diff_ci(w[R.CVAPF], so),
                                           "cvapf-cvap": diff_ci(w[R.CVAPF], w[R.CVAP]), "cvahf-cvah": diff_ci(w[R.CVAHF], w[R.CVAH]),
                                           "cvapf-fedgreed": diff_ci(w[R.CVAPF], w[R.FG])}
    out["majority"] = cells
    out["H8.1"] = {"n_cells": sum(v[R.CVAPF] < v[R.FL] for v in cells.values()), "need": 7}
    out["H8.2"] = {"n_cells": sum(v[R.CVAPF] < v["server_only"] for v in cells.values()), "need": 7}
    out["H8.3"] = {"n_cells": sum(v[R.CVAPF] <= v[R.CVAP] + 0.03 for v in cells.values()), "need": 6}
    out["H8.5"] = {"n_cells": sum(v[R.CVAPF] - v["cvapf_without_opt"] <= 0.10 for v in cells.values()), "need": 6,
                   "rise": {k: v[R.CVAPF] - v["cvapf_without_opt"] for k, v in cells.items()}}
    out["H8.6"] = {"n_cells": sum(v[R.CVAHF] <= v[R.CVAH] for v in cells.values()), "need": 6}
    clean = {ds: {d: mean(per_seed(sel(recs, dataset=ds, defense=d, attack="none"), "f1")) for d in (*rules, R.SO, "fedavg")} for ds in DS4}
    out["clean_f1"] = clean
    out["clean_fpr"] = {ds: {d: mean(per_seed(sel(recs, dataset=ds, defense=d, attack="none"), "fpr")) for d in (*rules, R.SO, "fedavg")} for ds in DS4}
    out["H8.4"] = {"n_ok": sum(clean[ds][R.CVAPF] >= clean[ds][R.CVAP] - 0.02 for ds in DS4), "need": 3}
    out["H8.7"] = {"n_ok": sum(clean[ds][R.CVAPF] >= clean[ds][R.SO] + 0.02 for ds in DS4), "need": 3}
    # H8.9 (added after r1_dev1b, before the freeze): clean macro-F1 of CVA-P-F practically equivalent to server only (TOST, +-0.02)
    tost = {ds: tost_paired(per_seed(sel(recs, dataset=ds, defense=R.CVAPF, attack="none"), "f1"),
                            per_seed(sel(recs, dataset=ds, defense=R.SO, attack="none"), "f1"), 0.02) for ds in DS4}
    out["H8.9"] = {"n_ok": sum(p < 0.05 for p in tost.values()), "need": 3, "p_tost": tost}
    wc30 = {}
    for ds in DS4:
        for d in rules:
            att = [("evade_adaptive", {"s_max": 1.0, "root_source": "pooled"}), ("evade_adaptive", {"s_max": 6.0}), ("evade_tailored", {"tailor_k": 8}), ("evade_gate", {"tailor_k": 8})]
            wc30.setdefault(ds, {})[d] = mean(family(recs, d, 0.3, att, dataset=ds))
    out["worst30"] = wc30
    chk = [r for r in recs if r["defense"] in (R.CVAPF, R.CVAHF) and r.get("diag")]
    viol = lambda dg: dg["final_violation"] if dg.get("final_violation") is not None else dg["deployed_violation"]
    out["H8.8_check"] = {"runs": len(chk), "runs_with_deployed_violation": sum(viol(r["diag"]) > 0 for r in chk),
                         "statistic": "final test" if chk and chk[0]["diag"].get("final_violation") is not None else "loop test"}
    out["diagnostics"] = {d: {f"{a}@{f}": diag_summary(sel(recs, defense=d, attack=a, mal_frac=f)) for a, f in
                              (("none", 0.0), ("evade_gate", 0.6), ("evade_span", 0.6), ("evade_opt", 0.6), ("evade_tailored", 0.6))}
                          for d in (R.CVAPF, R.CVAP, R.CVAHF, R.CVAH)}
    out["diagnostics_by_dataset"] = {d: {ds: diag_summary(sel(recs, defense=d, dataset=ds)) for ds in DS4} for d in (R.CVAPF, R.CVAP, R.CVAHF, R.CVAH)}
    out["span_dims"] = {ds: [float(np.mean([r["span_dims"][i] for r in sel(recs, dataset=ds, attack="evade_span") if "span_dims" in r])) for i in (0, 1)]
                        if sel(recs, dataset=ds, attack="evade_span") else None for ds in DS4}
    out["holm"] = holm_block(tests)
    for h in ("H8.1", "H8.2", "H8.3", "H8.5", "H8.6"):
        out[h]["pass"] = bool(out[h]["n_cells"] >= out[h]["need"])
    for h in ("H8.4", "H8.7", "H8.9"):
        out[h]["pass"] = bool(out[h]["n_ok"] >= out[h]["need"])
    out["fresh_rows"] = {f"{ds}@{f}": {d: mean(family(recs, d, f, maj_attacks(d), m="fresh_miss", dataset=ds)) for d in rules}
                         | {"server_only": mean(per_seed(sel(recs, dataset=ds, defense=R.SO, attack="none"), "fresh_miss"))}
                         for ds in DS4 for f in MAJ}
    out["fresh_rows_clean_f1"] = {ds: {d: mean(per_seed(sel(recs, dataset=ds, defense=d, attack="none"), "fresh_f1")) for d in (*rules, R.SO, "fedavg")} for ds in DS4}
    out["H8.8_check"]["pass"] = out["H8.8_check"]["runs_with_deployed_violation"] == 0 and out["H8.8_check"]["runs"] > 0
    out["n_seeds"] = {f"{ds}@{f}": len(family(recs, R.CVAPF, f, maj_attacks(R.CVAPF), dataset=ds)) for ds in DS4 for f in MAJ}
    return out


# ---------------------------------------------------------------- test 9: multiclass
def t9():
    recs = load("r1_t9")
    out, tests, cells = {}, [], {}
    rules = (R.CVAPF, R.CVAP, R.CVAHF, R.FL, R.FG)                   # CVA-P descriptive (added before the freeze)
    for ds in DS4:
        so = sel(recs, dataset=ds, defense=R.SO, attack="none")
        for f in MAJ[1:]:
            k = f"{ds}@{f}"
            w = {d: family(recs, d, f, maj_attacks(d), dataset=ds) for d in rules}
            cells[k] = {d: mean(w[d]) for d in rules} | {"server_only": mean(per_seed(so))}
            tests += [(f"H9.1 {k} CVA-P-F<FLTrust", paired_less(w[R.CVAPF], w[R.FL]))]
    out["majority"] = cells
    out["H9.1"] = {"n_cells": sum(v[R.CVAPF] < v[R.FL] for v in cells.values()), "need": 3}
    out["H9.2"] = {"n_cells": sum(v[R.CVAPF] < v["server_only"] for v in cells.values()), "need": 3}
    clean = {ds: {d: mean(per_seed(sel(recs, dataset=ds, defense=d, attack="none"), "f1")) for d in (*rules, R.SO, "fedavg")} for ds in DS4}
    out["clean_f1"] = clean
    out["H9.3"] = {"n_ok": sum(clean[ds][R.CVAPF] >= clean[ds][R.SO] + 0.02 for ds in DS4), "need": 3}

    def min_attack_recall(rs):
        return {r["seed"]: min(v for k, v in r["recall"].items() if int(k) > 0) for r in rs if r["recall"]}
    mr = {ds: {d: mean(min_attack_recall(sel(recs, dataset=ds, defense=d, attack="none"))) for d in (*rules, R.SO, "fedavg")} for ds in DS4}
    out["min_family_recall_clean"] = mr
    out["H9.4"] = {"n_ok": sum(mr[ds][R.CVAPF] >= mr[ds][R.FG] for ds in DS4), "need": 3}
    # per-class recall and confusion matrices (mean over seeds) for the clean runs and the strongest attacker at 60%
    conf = {}
    for ds in DS4:
        for d in (*rules, R.SO, "fedavg"):
            for a in ("none", "evade_gate", "evade_span", "evade_opt"):
                rs = sel(recs, dataset=ds, defense=d, attack=a, mal_frac=(0.0 if a == "none" else 0.6))
                rs = [r for r in rs if r["confusion"]]
                if rs:
                    cm = np.mean([np.array(r["confusion"], float) / np.maximum(np.array(r["confusion"]).sum(1, keepdims=True), 1) for r in rs], 0)
                    conf[f"{ds}|{d}|{a}"] = np.round(cm, 4).tolist()
    out["confusion_row_normalised"] = conf
    out["holm"] = holm_block(tests)
    for h in ("H9.1", "H9.2"):
        out[h]["pass"] = bool(out[h]["n_cells"] >= out[h]["need"])
    for h in ("H9.3", "H9.4"):
        out[h]["pass"] = bool(out[h]["n_ok"] >= out[h]["need"])
    return out


# ---------------------------------------------------------------- test 10: server data
def t10():
    recs = load("r1_t10")
    out = {}
    rules = (R.CVAPF, R.CVAP, R.FL, R.FG)                             # CVA-P: size and held-out cells only (nan elsewhere)
    att = lambda d: [("evade_tailored", {"tailor_k": 8}), ("evade_gate", {"tailor_k": 8})] + ([("evade_span", {"tailor_k": 8})] if d.startswith("cvap") else [])

    def cell(ds, **kw):
        res = {}
        for d in rules:
            res[d] = {"miss60": mean(family(recs, d, 0.6, att(d), dataset=ds, **kw)), "f1": mean(per_seed(sel(recs, dataset=ds, defense=d, attack="none", **kw), "f1")),
                      "fpr": mean(per_seed(sel(recs, dataset=ds, defense=d, attack="none", **kw), "fpr"))}
        so = sel(recs, dataset=ds, defense=R.SO, attack="none", **kw)
        res["server_only"] = {"miss60": mean(per_seed(so)), "f1": mean(per_seed(so, "f1")), "fpr": mean(per_seed(so, "fpr"))}
        return res
    size = {ds: {n: cell(ds, root_per_class=n, root_seeded=True, root_source="pooled", heldout=0, root_drop_fine=-1) for n in R.SIZES} for ds in R.DS_T10}
    out["size"] = size
    out["H10.1"] = {"n_ok": sum(size[ds][10][R.CVAPF]["f1"] >= size[ds][10]["server_only"]["f1"] + 0.05 for ds in R.DS_T10), "need": 3}
    out["H10.2"] = {"n_ok": sum(size[ds][10][R.CVAPF]["miss60"] <= size[ds][10]["server_only"]["miss60"] for ds in R.DS_T10), "need": 3}
    val = {ds: cell(ds, root_source="val", root_per_class=40) for ds in R.DS_T10}
    out["val_source"] = val
    out["H10.3"] = {"n_ok": sum(val[ds][R.CVAPF]["miss60"] <= size[ds][40][R.CVAPF]["miss60"] + 0.05 for ds in R.DS_T10), "need": 3}
    held = {ds: {"pooled_reduced": cell(ds, heldout=1, root_source="pooled"), "heldout_devices": cell(ds, heldout=1, root_source="heldout")} for ds in R.DS_HELD}
    out["heldout"] = held
    out["H10.4"] = {"n_ok": sum(held[ds]["heldout_devices"][R.CVAPF]["miss60"] <= held[ds]["heldout_devices"][R.FL]["miss60"] for ds in R.DS_HELD), "need": 2}
    miss_fam = {}
    for ds in R.DS_T10:
        k = R.DROP[ds]
        base = [r for r in sel(recs, dataset=ds, defense=R.CVAPF, root_per_class=40, root_seeded=True, root_drop_fine=-1, root_source="pooled", heldout=0) if r["attack"] != "none"]
        drop = [r for r in sel(recs, dataset=ds, defense=R.CVAPF, root_drop_fine=k) if r["attack"] != "none"]
        fam_miss = lambda rs: {s: max(r["benign_by_fine"].get(str(k), np.nan) for r in rs if r["seed"] == s and r["mal_frac"] == 0.6) for s in {r["seed"] for r in rs}}
        miss_fam[ds] = {"family": k, "with": mean(fam_miss(base)), "without": mean(fam_miss(drop)), "cell": cell(ds, root_drop_fine=k)}
    out["missing_family"] = miss_fam
    out["H10.5"] = {"n_ok": sum(v["without"] - v["with"] >= 0.10 for v in miss_fam.values()), "need": 3}
    fam = {}
    for ds in R.DS_T10:
        fam[ds] = {"class_gate": cell(ds, root_stratify="fine", gate_groups=""), "family_gate": cell(ds, root_stratify="fine", gate_groups="fine")}
    out["family_gate_exploratory"] = fam
    for h in ("H10.1", "H10.2", "H10.3", "H10.4", "H10.5"):
        out[h]["pass"] = bool(out[h]["n_ok"] >= out[h]["need"])
    return out


# ---------------------------------------------------------------- test 11: attack budget (descriptive + one hypothesis)
def t11():
    recs = load("r1_t11") + load("r1_t8")              # 8 scales and 32 evaluations are runs of test 8
    out = {"tailored": {}, "span": {}, "opt": {}}
    for ds in DS4:
        for d in (R.CVAPF, R.CVAHF, R.FL, R.FG):
            out["tailored"][f"{ds}|{d}"] = {k: mean(per_seed(sel(recs, dataset=ds, defense=d, attack="evade_tailored", tailor_k=k, mal_frac=0.6))) for k in (1, 2, 4, 8)}
            out["opt"][f"{ds}|{d}"] = {b: mean(per_seed(sel(recs, dataset=ds, defense=d, attack="evade_opt", opt_budget=b, mal_frac=0.6))) for b in R.BUDGETS}
        out["span"][ds] = {k: mean(per_seed(sel(recs, dataset=ds, defense=R.CVAPF, attack="evade_span", tailor_k=k, mal_frac=0.6))) for k in (1, 2, 4, 8)}
    o = {ds: out["opt"][f"{ds}|{R.CVAPF}"] for ds in DS4}
    out["H11.1"] = {"n_ok": sum(o[ds][128] - o[ds][32] <= 0.05 for ds in DS4), "need": 3, "rise": {ds: o[ds][128] - o[ds][32] for ds in DS4}}
    out["H11.1"]["pass"] = bool(out["H11.1"]["n_ok"] >= 3)
    return out


# ---------------------------------------------------------------- test 12: CVA-P ablation
def t12():
    recs = load("r1_t12")
    out, cells = {}, {}
    att = [("evade_tailored", {"tailor_k": 8}), ("evade_gate", {"tailor_k": 8}), ("evade_span", {"tailor_k": 8})]
    for ds in DS4:
        w = {name: family(recs, d, 0.6, att, dataset=ds) for name, d in R.ABLATION.items()}
        cells[ds] = {name: mean(v) for name, v in w.items()}
        cells[ds]["clean_f1"] = {name: mean(per_seed(sel(recs, dataset=ds, defense=d, attack="none"), "f1")) for name, d in R.ABLATION.items()}
        cells[ds]["ci_vs_full"] = {name: diff_ci(v, w["full"]) for name, v in w.items() if name != "full"}
        cells[ds]["server_only"] = mean(per_seed(sel(recs, dataset=ds, defense=R.SO, attack="none")))
        cells[ds]["fltrust"] = mean(family(recs, R.FL, 0.6, att[:2], dataset=ds))
    out["cells"] = cells
    rise = lambda name: {ds: cells[ds][name] - cells[ds]["full"] for ds in DS4}
    for h, name, need in (("H12.1", "no_projection", 3), ("H12.2", "no_tail", 2), ("H12.3", "no_evidence", 2), ("H12.4", "pooled_gate", 2), ("H12.5", "no_anchor", 2)):
        rr = rise(name)
        out[h] = {"n_ok": sum(v >= 0.05 for v in rr.values()), "need": need, "rise": rr}
        out[h]["pass"] = bool(out[h]["n_ok"] >= need)
    return out


# ---------------------------------------------------------------- test 13: architectures
def t13():
    recs = load("r1_t13")
    out, cells = {}, {}
    rules = (R.CVAPF, R.CVAP, R.CVAHF, R.FL, R.FG)
    att = lambda d: [("evade_adaptive", {"s_max": 6.0}), ("evade_tailored", {"tailor_k": 8}), ("evade_gate", {"tailor_k": 8})] + ([("evade_span", {"tailor_k": 8})] if d.startswith("cvap") else [])
    for arch in R.ARCHS:
        for ds in R.DS_ARCH:
            k = f"{arch}|{ds}"
            w = {d: family(recs, d, 0.6, att(d), dataset=ds, arch=arch) for d in rules}
            cells[k] = {d: mean(w[d]) for d in rules}
            cells[k]["server_only"] = mean(per_seed(sel(recs, dataset=ds, defense=R.SO, attack="none", arch=arch)))
            cells[k]["clean_f1"] = {d: mean(per_seed(sel(recs, dataset=ds, defense=d, attack="none", arch=arch), "f1")) for d in (*rules, R.SO, "fedavg")}
            cells[k]["ci_cvapf_fltrust"] = diff_ci(w[R.CVAPF], w[R.FL])
    out["cells"] = cells
    out["H13.1"] = {"n_ok": sum(v[R.CVAPF] < v[R.FL] for v in cells.values()), "need": 3}
    out["H13.2"] = {"n_ok": sum(v["clean_f1"][R.CVAPF] >= v["clean_f1"]["fedavg"] - 0.03 for v in cells.values()), "need": 3}
    out["H13.3"] = {"n_ok": sum(v[R.CVAPF] <= v["server_only"] + 0.03 for v in cells.values()), "need": 3}
    for h in ("H13.1", "H13.2", "H13.3"):
        out[h]["pass"] = bool(out[h]["n_ok"] >= out[h]["need"])
    return out


# ---------------------------------------------------------------- sensitivity (descriptive)
def s2():
    recs = load("r1_s2") + load("r1_t8")               # q = 0.5 and plain QR are CVA-P of test 8
    att = [("evade_tailored", {"tailor_k": 8}), ("evade_gate", {"tailor_k": 8}), ("evade_span", {"tailor_k": 8})]
    out = {}
    for name, d in R.SENS.items():
        out[name] = {ds: {"miss60": mean(family(recs, d, 0.6, att, dataset=ds)), "f1": mean(per_seed(sel(recs, dataset=ds, defense=d, attack="none"), "f1")),
                          "diag": diag_summary(sel(recs, dataset=ds, defense=d))} for ds in DS4}
    return out


def s3():
    """availability (descriptive): with and without tier-dependent non-response, same seeds and data"""
    recs = load("r1_s3") + load("r1_t8")
    out = {}
    for ds in DS4:
        for d in ("fedavg", R.SO, R.CVAPF, R.CVAHF, R.FL, R.FG):
            for lab, dt in (("full", ()), ("tiered", R.DROP_TIER)):
                rs = [r for r in recs if tuple(r.get("drop_tier") or ()) == tuple(dt)]
                cell = {"f1": mean(per_seed(sel(rs, dataset=ds, defense=d, attack="none"), "f1")),
                        "miss30": mean(per_seed(sel(rs, dataset=ds, defense=d, attack="evade_tailored", mal_frac=0.3))),
                        "miss60_gate": mean(per_seed(sel(rs, dataset=ds, defense=d, attack="evade_gate", mal_frac=0.6)))}
                out.setdefault(ds, {}).setdefault(d, {})[lab] = cell
    return out


STUDIES = {"t8": t8, "t9": t9, "t10": t10, "t11": t11, "t12": t12, "t13": t13, "s2": s2, "s3": s3}


def denominators(n, out):
    """'of': the number of cells or datasets each count hypothesis is taken over (for reporting only)"""
    for k, v in out.items():
        if not (k.startswith("H") and isinstance(v, dict) and "need" in v) or "of" in v:
            continue
        if "n_cells" in v:
            v["of"] = len(out.get("majority", out.get("cells", {})))
        elif "rise" in v:
            v["of"] = len(v["rise"])
        elif "p_tost" in v:
            v["of"] = len(v["p_tost"])
        elif n == "t10":
            v["of"] = len(R.DS_HELD) if k == "H10.4" else len(out["missing_family"]) if k == "H10.5" else len(R.DS_T10)
        elif n == "t13":
            v["of"] = len(out["cells"])
        else:
            v["of"] = len(DS4)


def main():
    names = sys.argv[1:] or list(STUDIES)
    path = ROOT / "results" / "tables" / "r1_eval.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for n in names:
        res[n] = STUDIES[n]()
        denominators(n, res[n])
        for k, v in res[n].items():
            if isinstance(v, dict) and "pass" in v:
                print(n, k, "PASS" if v["pass"] else "FAIL", json.dumps({a: b for a, b in v.items() if a != "pass"}, default=float)[:300])
    path.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
