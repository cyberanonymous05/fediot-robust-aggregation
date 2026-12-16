"""Mechanical verdicts for C1-C3 of docs/preregistration_extension.md (CICIoT2023 addendum).
Writes results/tables/hypotheses_ciciot.json and CSV tables. Usage: python3 -I scripts/eval_ciciot.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs, holm

ROOT = Path(__file__).resolve().parents[1]; T = ROOT / "results" / "tables"
main, evade, iid = load_runs("ext_ciciot_main"), load_runs("ext_ciciot_evade"), load_runs("ext_ciciot_iid")
for d in (main, evade, iid):
    assert d.attrs["failed"] == 0
wil = lambda x: wilcoxon(x).pvalue if len(x) > 1 and np.any(np.asarray(x) != 0) else 1.0
res = {}

# C1
cl = main[(main.attack == "none") & (main.bits == "mixed")]
rules = ("median", "bulyan", "multikrum", "trimmed_mean", "rfa")
rows = []
for task in ("binary", "family"):
    fa = cl[(cl.task == task) & (cl.defense == "fedavg")].f1.mean(); fi = iid[(iid.task == task) & (iid.defense == "fedavg")].f1.mean()
    for r in rules:
        g = fa - cl[(cl.task == task) & (cl.defense == r)].f1.mean(); gi = fi - iid[(iid.task == task) & (iid.defense == r)].f1.mean()
        rows.append(dict(task=task, rule=r, gap=float(g), gap_iid=float(gi), ok=bool(g >= 0.03 and gi < 0.02)))
fam = [x for x in rows if x["task"] == "family"]
res["C1"] = dict(verdict="PASS" if sum(x["ok"] for x in fam) >= 4 else "FAIL", rows=rows)
cl.groupby(["task", "defense"]).f1.mean().unstack(0).to_csv(T / "ciciot_clean_f1.csv")

# C2
cells = []
for (task, d, a), g in main.groupby(["task", "defense", "attack"]):
    piv = g.pivot_table(index="seed", columns="bits", values="f1")
    for b in ("mixed", "mixed2"):
        diff = (piv[b] - piv["uniform8"]).dropna().to_numpy()
        cells.append(dict(task=task, defense=d, attack=a, contrast=f"{b}-uniform8", mean=float(diff.mean()), p=wil(diff)))
c = pd.DataFrame(cells); c["p_holm"] = holm(c.p); c.to_csv(T / "ciciot_precision_contrasts.csv", index=False)
res["C2"] = dict(verdict="PASS" if (c.p_holm < 0.05).sum() == 0 else "FAIL", contrasts=len(c), significant=c[c.p_holm < 0.05].round(4).to_dict("records"), min_p_holm=float(c.p_holm.min()))

# C3
e = evade[evade.frac == 0.3].groupby(["defense", "bits", "seed"]).miss.max().reset_index().groupby("defense").miss.mean()
free = [r for r in ("fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "flame", "nat_naive", "nat2") if r in e.index]
res["C3"] = dict(verdict="PASS" if sum(e[r] > 0.5 for r in free) >= 6 and e["fltrust"] < 0.3 else "FAIL",
                 miss_30={k: float(v) for k, v in e.items()}, n_above=int(sum(e[r] > 0.5 for r in free)))
w = evade.groupby(["defense", "frac", "bits", "seed"]).miss.max().reset_index().groupby(["defense", "frac"]).miss.mean().unstack()
w.to_csv(T / "ciciot_evade_worst.csv")
at = main[(main.bits == "mixed")].groupby(["task", "defense", "attack"]).f1.mean().unstack()
at.to_csv(T / "ciciot_attack_f1.csv")
# T1 sharing threshold transfers (needs ext_ciciot_dose; conditional on C1)
try:
    dose = load_runs("ext_ciciot_dose"); assert dose.attrs["failed"] == 0
    fam_cl = cl[cl.task == "family"].groupby("defense").f1.mean()
    d25 = dose[(dose.dataset == "ciciot_mix25") & (dose.task == "family")].groupby("defense").f1.mean()
    rows = [dict(rule=r, gap0=float(fam_cl["fedavg"] - fam_cl[r]), gap25=float(d25["fedavg"] - d25[r])) for r in rules]
    if res["C1"]["verdict"] == "PASS":
        res["T1"] = dict(verdict="PASS" if all(x["gap25"] < 0.03 for x in rows) else "FAIL", rows=rows)
    else:
        res["T1"] = dict(verdict="N/A (C1 failed)", rows=rows)
    dose.groupby(["dataset", "task", "defense"]).f1.mean().unstack(0).to_csv(T / "ciciot_dose.csv")
except Exception as ex:   # grid not finished yet
    res["T1"] = dict(verdict="PENDING", note=repr(ex))

# T2 rule ranking transfers
fa = cl[cl.task == "family"].groupby("defense").f1.mean()
res["T2"] = dict(cclip_gap=float(fa["fedavg"] - fa["cclip"]), flame_gap=float(fa["fedavg"] - fa["flame"]), fltrust_gap=float(fa["fedavg"] - fa["fltrust"]),
                 verdict="PASS" if fa["fedavg"] - fa["cclip"] <= 0.03 and fa["fedavg"] - fa["flame"] <= 0.03 and fa["fedavg"] - fa["fltrust"] <= 0.05 else "FAIL")

# T3 single cap would change a verdict
sm = evade[evade.frac == 0.3].groupby(["defense", "s_max"]).miss.mean().unstack()
flip = sm[(sm.max(1) > 0.5) & (sm.min(1) <= 0.5)]
res["T3"] = dict(verdict="PASS" if ((sm.max(1) - sm.min(1)) > 0.3).sum() >= 2 and len(flip) >= 1 else "FAIL",
                 by_smax=sm.round(3).to_dict("index"), n_gap_over_0_3=int(((sm.max(1) - sm.min(1)) > 0.3).sum()), flipping=list(flip.index))
(T / "hypotheses_ciciot.json").write_text(json.dumps(res, indent=1, default=float))
for h in sorted(res):
    print(h, res[h]["verdict"])
