"""Mechanical verdicts for R1-R3 of Addendum 9 (docs/preregistration_extension.md): FLTrust with and without the
attack-class pool on fresh seeds 420-429. Writes results/tables/hypotheses_a9.json and a9_confirm.csv.
Usage: python3 -I scripts/eval_a9.py"""
import json, sys
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from fedq.analysis import load_runs
import run_a9 as A9

T = ROOT / "results" / "tables"
need, have = len(A9.a9_confirm()), len(list((ROOT / "results" / "runs" / "a9_confirm").glob("*.json")))
out = {}
if have < need:
    out = {h: {"verdict": f"pending ({have}/{need})"} for h in ("R1", "R2", "R3")}
else:
    df = load_runs("a9_confirm")
    out["failed_runs"] = df.attrs.get("failed", 0)
    ev = df[(df.task == "binary") & (df.frac == 0.3) & (((df.attack == "evade_adaptive") & df.s_max.isin([1.0, 6.0])) | (df.attack == "evade_tailored"))]
    w = ev.groupby(["dataset", "seed"]).miss.max()                     # worst case over F_full per seed
    mean = w.groupby("dataset").mean()
    r1 = {ds: float(mean[ds + "_acs20"]) for ds in ("iot23", "medbiot")}
    out["R1"] = {"miss_with_pool": r1, "verdict": "PASS" if all(v <= 0.30 for v in r1.values()) else "FAIL"}
    a, b = w.loc["iot23"], w.loc["iot23_acs20"]
    diff = (a - b).reindex(a.index)
    p = float(wilcoxon(diff, alternative="greater").pvalue) if (diff != 0).any() else 1.0
    out["R2"] = {"mean_without": float(a.mean()), "mean_with": float(b.mean()), "p_one_sided": p, "verdict": "PASS" if p < 0.05 else "FAIL"}
    cl = df[(df.task == "binary") & (df.attack == "none")].groupby("dataset")[["f1", "fpr"]].mean()
    r3 = {ds: {"fpr_with_pool": float(cl.loc[ds + "_acs20", "fpr"]), "f1_change": float(cl.loc[ds + "_acs20", "f1"] - cl.loc[ds, "f1"])} for ds in A9.A.DS4}
    out["R3"] = {"cells": r3, "verdict": "PASS" if all(v["fpr_with_pool"] <= 0.15 and v["f1_change"] >= -0.03 for v in r3.values()) else "FAIL"}
    pd.DataFrame({"worst_full": mean}).join(cl).to_csv(T / "a9_confirm.csv")
(T / "hypotheses_a9.json").write_text(json.dumps(out, indent=1, default=float))
for k, v in out.items():
    if isinstance(v, dict) and "verdict" in v:
        print(k, v["verdict"])
