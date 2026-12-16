"""Evaluate the pre-registered hypotheses H1-H8 (docs/preregistration_final.md) mechanically.

Usage:
  python scripts/eval_hypotheses.py final     # test split, frozen final grids (the result that counts)
  python scripts/eval_hypotheses.py val       # dry run on the validation grids (debugging only)

Each hypothesis returns PASS / FAIL / N/A with the numbers behind it. Verdict rules are the ones written in the
pre-registration; nothing here is tuned after seeing test results. Output: results/tables/hypotheses_<mode>.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs, holm, boot_ci

ROOT = Path(__file__).resolve().parents[1]
MODE = sys.argv[1] if len(sys.argv) > 1 else "final"
G = dict(main="final_main", evade="final_evade", ctrl="final_ctrl", iid="final_iid", root="final_root") if MODE == "final" \
    else dict(main="bench_main", evade="bench_evade", ctrl="bench_nc", iid="bench_iid", root="bench_root")


def load(name):
    try:
        d = load_runs(G[name])
        return d if len(d) else None
    except Exception:
        return None


def paired_by_seed(df, col, a, b, metric, keys=("dataset", "task", "seed")):
    pa = df[df[col] == a].groupby(list(keys))[metric].mean()
    pb = df[df[col] == b].groupby(list(keys))[metric].mean()
    j = pa.to_frame("a").join(pb.to_frame("b"), how="inner").dropna()
    return (j.a - j.b)


def wil(x):
    x = np.asarray(x, float)
    return wilcoxon(x).pvalue if len(x) > 1 and np.any(x != 0) else 1.0


res = {}
main, evade, ctrl, iid, root = (load(k) for k in ("main", "evade", "ctrl", "iid", "root"))

# ---- H1 heterogeneity cost
if main is not None and iid is not None:
    rules = ["median", "bulyan", "multikrum", "trimmed_mean", "rfa", "nat2"]
    rows = []
    for (ds, task), g in main[(main.attack == "none") & (main.bits == "mixed") & (main.dataset == "iot23")].groupby(["dataset", "task"]):
        for r in rules:
            if r in g.defense.values:
                d = paired_by_seed(g, "defense", r, "fedavg", "f1")
                rows.append(dict(task=task, rule=r, gap=d.mean(), n=len(d), ok=bool(d.mean() <= -0.05)))
    irows = []
    for (ds, task), g in iid[(iid.dataset == "iot23_iid") & (iid.attack == "none")].groupby(["dataset", "task"]):
        for r in rules:
            if r in g.defense.values:
                d = paired_by_seed(g, "defense", r, "fedavg", "f1")
                irows.append(dict(task=task, rule=r, gap=d.mean(), ok=bool(abs(d.mean()) < 0.02)))
    res["H1"] = dict(verdict="PASS" if all(r["ok"] for r in rows) and all(r["ok"] for r in irows) else "FAIL",
                     non_iid=rows, iid=irows)

# ---- H2 precision non-inferiority
if main is not None:
    rows = []
    for (ds, task, d), g in main.groupby(["dataset", "task", "defense"]):
        for b in ("mixed", "mixed2"):
            x = paired_by_seed(g, "bits", b, "uniform8", "f1", keys=("dataset", "task", "seed", "attack"))
            per_seed = x.groupby(["dataset", "task", "seed"]).mean()
            tol = 0.02 if ds == "nbaiot" else 0.03
            rows.append(dict(dataset=ds, task=task, defense=d, contrast=f"{b}-uniform8", mean=per_seed.mean(),
                             lo=boot_ci(per_seed)[0], hi=boot_ci(per_seed)[1], tol=tol, ok=bool(abs(per_seed.mean()) <= tol)))
    bad = [r for r in rows if not r["ok"]]
    harmful = [r for r in bad if r["mean"] < 0]     # two-sided rule decides the verdict; direction is reported
    res["H2"] = dict(verdict="PASS" if not bad else "FAIL", cells=len(rows), violations=bad,
                     harmful_violations=len(harmful), beneficial_violations=len(bad) - len(harmful))

# ---- H3 low-bit exclusion bias (no attack)
if main is not None:
    rows = []
    for d in ("multikrum", "bulyan"):
        g = main[(main.attack == "none") & (main.defense == d)]
        for ds, gg in g.groupby("dataset"):
            u = gg[gg.bits == "uniform8"].excl_mcu.mean(); m2 = gg[gg.bits == "mixed2"].excl_mcu.mean()
            allu = gg[gg.bits == "uniform8"].excl_all.mean(); all2 = gg[gg.bits == "mixed2"].excl_all.mean()
            rows.append(dict(defense=d, dataset=ds, mcu_uniform8=u, mcu_mixed2=m2, ratio=m2 / u, overall_uniform8=allu,
                             overall_mixed2=all2, ok=bool(m2 / u >= 1.5)))
    res["H3"] = dict(verdict="PASS" if rows and all(r["ok"] for r in rows) else "FAIL", rows=rows)

# ---- H4 noise-cover is a budget effect
if main is not None and ctrl is not None:
    rows = []
    if MODE == "final":
        base = main[main.defense.isin(ctrl.defense.unique())]
        for (ds, task, d), g in base.groupby(["dataset", "task", "defense"]):
            none = g[(g.attack == "none")].set_index(["bits", "seed"]).f1
            nc = g[(g.attack == "noise_cover")].set_index(["bits", "seed"]).f1
            c = ctrl[(ctrl.dataset == ds) & (ctrl.task == task) & (ctrl.defense == d)].set_index("seed").f1
            drop2 = (none.xs("mixed2", level="bits") - nc.xs("mixed2", level="bits"))
            dropc = none.xs("uniform8", level="bits") - c
            diff = (drop2 - dropc).dropna()
            rows.append(dict(dataset=ds, task=task, defense=d, diff=diff.mean(), p=wil(diff)))
    else:
        for (ds, task, d), g in ctrl.groupby(["dataset", "task", "defense"]):
            none = g[g.attack == "none"].set_index(["bits", "seed"]).f1
            nc = g[g.attack == "noise_cover"].set_index(["bits", "seed"]).f1
            c = g[g.bits == "budget2_uniform8"].set_index("seed").f1
            drop2 = none.xs("mixed2", level="bits") - nc.xs("mixed2", level="bits")
            dropc = none.xs("uniform8", level="bits") - c
            diff = (drop2 - dropc).dropna()
            rows.append(dict(dataset=ds, task=task, defense=d, diff=diff.mean(), p=wil(diff)))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p)
    viol = t[(t.p_holm < 0.05) & (t["diff"] > 0)]
    res["H4"] = dict(verdict="PASS" if len(viol) == 0 else "FAIL", cells=len(t), violations=viol.round(4).to_dict("records"))

# ---- H5 backdoor
if main is not None:
    rows = []
    for d in ("fedavg", "median", "trimmed_mean", "multikrum", "rfa", "cclip", "bulyan", "nat2"):
        for ds, g in main[(main.defense == d) & (main.bits == "mixed")].groupby("dataset"):
            a = g[g.attack == "backdoor_mr"].asr.mean(); n0 = g[g.attack == "none"].asr.mean()
            exp_hi = d in ("fedavg", "median", "trimmed_mean", "multikrum", "rfa", "cclip")
            ok = (a >= 0.9) if exp_hi else (a < 0.2 if ds == "nbaiot" else True)
            rows.append(dict(defense=d, dataset=ds, asr=a, asr_clean=n0, net=a - n0, expected="high" if exp_hi else "low on nbaiot", ok=bool(ok)))
    res["H5"] = dict(verdict="PASS" if rows and all(r["ok"] for r in rows) else "FAIL", rows=rows)

# ---- H6 adaptive evasion, worst case over s_max
if evade is not None:
    e = evade[(evade.frac == 0.3)]
    w = e.groupby(["dataset", "task", "bits", "defense", "seed"]).miss.max().reset_index()
    t = w.groupby(["dataset", "defense"]).miss.mean().unstack(0)
    iot = t["iot23"] if "iot23" in t else None
    out = dict(table=t.round(3).to_dict())
    if iot is not None:
        cl = [r for r in ("fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "flame", "nat_naive", "nat2") if r in iot.index]
        n_bad = int((iot[cl] > 0.5).sum())
        out.update(iot23_rules_above_0_5=n_bad, fltrust=float(iot.get("fltrust", np.nan)),
                   ok_iot=bool(n_bad >= 6 and iot.get("fltrust", 1) < 0.3))
    e2 = evade[(evade.dataset == "nbaiot") & evade.frac.isin([0.2, 0.3])]
    w2 = e2.groupby(["frac", "defense", "bits", "seed"]).miss.max().reset_index().groupby(["frac", "defense"]).miss.mean()
    chk = {}
    for d in ("median", "bulyan", "cclip", "rfa"):
        if (0.2, d) in w2.index and (0.3, d) in w2.index:
            chk[d] = dict(at20=float(w2[(0.2, d)]), at30=float(w2[(0.3, d)]), ok=bool(w2[(0.2, d)] < 0.05 and w2[(0.3, d)] < 0.35))
    out["nbaiot_check"] = chk
    out["verdict"] = "PASS" if out.get("ok_iot") and chk and all(v["ok"] for v in chk.values()) else "FAIL"
    res["H6"] = out

# ---- H7 bucketing trade-off
if main is not None:
    bm = main[(main.bits == "mixed")]
    c1 = bm[(bm.dataset == "iot23") & (bm.task == "behavior") & (bm.attack == "none")]
    out = {}
    if {"bk_rfa", "rfa", "bk_cclip", "cclip"} <= set(c1.defense):
        d1 = paired_by_seed(c1, "defense", "bk_rfa", "rfa", "f1").mean()
        d2 = paired_by_seed(c1, "defense", "bk_cclip", "cclip", "f1").mean()
        out.update(bk_rfa_minus_rfa=float(d1), bk_cclip_minus_cclip=float(d2), ok_clean=bool(d1 >= 0.08 and abs(d2) <= 0.02))
    if evade is not None:
        e = evade[(evade.dataset == "nbaiot") & (evade.frac == 0.3) & (evade.bits == "mixed")]
        w = e.groupby(["defense", "seed"]).miss.max().reset_index().groupby("defense").miss.mean()
        if {"bk_rfa", "rfa", "bk_cclip", "cclip"} <= set(w.index):
            out.update(evade_bk_rfa_minus_rfa=float(w["bk_rfa"] - w["rfa"]), evade_bk_cclip_minus_cclip=float(w["bk_cclip"] - w["cclip"]),
                       ok_evade=bool(w["bk_rfa"] - w["rfa"] >= 0.3 and w["bk_cclip"] - w["cclip"] >= 0.3))
    out["verdict"] = "PASS" if out.get("ok_clean") and out.get("ok_evade") else ("N/A" if not out else "FAIL")
    res["H7"] = out

# ---- H8 root-set assumption
if root is not None:
    out = {}
    clean = root[root.attack == "none"]
    fa = None
    if main is not None:
        fa = main[(main.defense == "fedavg") & (main.bits == "mixed") & (main.attack == "none")].groupby(["dataset", "task"]).f1.mean()
    t = clean.groupby(["dataset", "task", "root_source", "root_per_class"]).f1.mean()
    rows = []
    for (ds, task), _ in clean.groupby(["dataset", "task"]):
        if fa is None:
            continue
        f20 = t.get((ds, task, "pooled", 20), np.nan); f2 = t.get((ds, task, "pooled", 2), np.nan)
        fs = t.get((ds, task, "single_device", 20), np.nan)
        tol = 0.05 if (ds, task) == ("iot23", "behavior") else 0.02
        rows.append(dict(dataset=ds, task=task, fedavg=float(fa[(ds, task)]), pooled20=float(f20), pooled2=float(f2), single20=float(fs),
                         ok20=bool(fa[(ds, task)] - f20 <= tol),
                         ok2=bool((fa[(ds, task)] - f2 >= 0.10) if ds == "iot23" else True),
                         ok_single=bool((fa[(ds, task)] - fs >= 0.5) if ds == "iot23" else (fa[(ds, task)] - fs < 0.01 + 0.005))))
    out["rows"] = rows
    out["verdict"] = "PASS" if rows and all(r["ok20"] and r["ok2"] and r["ok_single"] for r in rows) else ("N/A" if not rows else "FAIL")
    res["H8"] = out

path = ROOT / "results" / "tables" / f"hypotheses_{MODE}.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(res, indent=1, default=float))
for h in sorted(res):
    print(h, res[h]["verdict"])
print("details:", path)
