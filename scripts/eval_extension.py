"""Mechanical verdicts for X1-X3 of docs/preregistration_extension.md. Writes results/tables/hypotheses_ext.json
and results/tables/ext_dose.csv. Usage: python3 -I scripts/eval_extension.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs, holm

ROOT = Path(__file__).resolve().parents[1]
res = {}
wil = lambda x: wilcoxon(x).pvalue if len(x) > 1 and np.any(np.asarray(x) != 0) else 1.0

# ---- X1
dose = load_runs("ext_dose")
LAM = {"iot23": 0.0, "iot23_mix25": 0.25, "iot23_mix50": 0.5, "iot23_mix75": 0.75, "iot23_iid": 1.0}
dose["lam"] = dose.dataset.map(LAM)
t = dose.groupby(["task", "defense", "lam"]).f1.mean().unstack("lam")
t.to_csv(ROOT / "results" / "tables" / "ext_dose.csv")
rows = []
for r in ("median", "bulyan", "multikrum", "trimmed_mean", "rfa"):
    gap = (t.loc[("behavior", r)] - t.loc[("behavior", "fedavg")])
    rho = spearmanr(gap.index, gap.values)[0]
    rows.append(dict(rule=r, gaps={str(k): float(v) for k, v in gap.items()}, change=float(gap[1.0] - gap[0.0]), rho=float(rho),
                     ok=bool(gap[1.0] - gap[0.0] >= 0.05 and rho >= 0.8)))
res["X1"] = dict(verdict="PASS" if sum(x["ok"] for x in rows) >= 4 else "FAIL", rows=rows)

# ---- X2
place = load_runs("ext_place")
cells = []
for (ds, task, d, a), g in place.groupby(["dataset", "task", "defense", "attack"]):
    metric = "miss" if a == "evade_adaptive" else "f1"
    if a == "evade_adaptive":   # worst case over s_max per seed and precision
        g = g.groupby(["bits", "seed"])[metric].max().reset_index()
    piv = g.pivot_table(index="seed", columns="bits", values=metric)
    for b in ("mixed", "mixed2"):
        diff = (piv[b] - piv["uniform8"]).dropna().to_numpy()
        cells.append(dict(dataset=ds, task=task, defense=d, attack=a, metric=metric, contrast=f"{b}-uniform8", mean=float(diff.mean()), p=wil(diff)))
c = pd.DataFrame(cells); c["p_holm"] = holm(c.p)
c.to_csv(ROOT / "results" / "tables" / "ext_place_contrasts.csv", index=False)
sig = c[c.p_holm < 0.05]
res["X2"] = dict(verdict="PASS" if len(sig) == 0 else "FAIL", contrasts=len(c), significant=sig.round(4).to_dict("records"),
                 min_p_holm=float(c.p_holm.min()))

# ---- X3
arch = load_runs("ext_arch")
arch["hid"] = arch.hidden.astype(str)
out = {}
ok_all = True
for hid, g in arch.groupby("hid"):
    cl = g[g.attack == "none"]
    beh = cl[(cl.dataset == "iot23") & (cl.task == "behavior")].groupby("defense").f1.mean()
    gaps = {r: float(beh["fedavg"] - beh[r]) for r in ("median", "bulyan")}
    ev = g[(g.attack == "evade_adaptive") & (g.dataset == "iot23")]
    w = ev.groupby(["defense", "seed"]).miss.max().reset_index().groupby("defense").miss.mean()
    roots = {r: float(w[r]) for r in ("median", "trimmed_mean", "multikrum", "cclip", "rfa")}
    ok = all(v >= 0.05 for v in gaps.values()) and sum(v > 0.5 for v in roots.values()) >= 4 and float(w["fltrust"]) < 0.3
    out[hid] = dict(clean_gap_vs_fedavg=gaps, fedavg_f1=float(beh["fedavg"]), evade_miss_30=roots, fltrust_miss=float(w["fltrust"]), ok=bool(ok))
    ok_all &= ok
res["X3"] = dict(verdict="PASS" if ok_all else "FAIL", models=out)

(ROOT / "results" / "tables" / "hypotheses_ext.json").write_text(json.dumps(res, indent=1, default=float))
for h in sorted(res):
    print(h, res[h]["verdict"])
