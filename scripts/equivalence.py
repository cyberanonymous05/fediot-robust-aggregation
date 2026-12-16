"""Equivalence (TOST-style) analysis of the precision effect. 'No significant difference' is not evidence of no effect, so for each
(dataset, task, rule, contrast) the per-seed macro-F1 difference to uniform8 (averaged over the nine attack settings, as in H2) gets a
90% bootstrap interval (two one-sided tests at 5%); the cell is EQUIVALENT if the interval lies inside the pre-registered margin
(0.02 on N-BaIoT, 0.03 on IoT-23). Sensitivity analysis on the frozen H2 data; the margins come from the pre-registration.
Usage: python3 -I scripts/equivalence.py [grid=final_main]  -> results/tables/equivalence.csv, equivalence.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs, boot_ci

ROOT = Path(__file__).resolve().parents[1]
GRID = sys.argv[1] if len(sys.argv) > 1 else "final_main"
df = load_runs(GRID)
rows = []
for (ds, task, d), g in df.groupby(["dataset", "task", "defense"]):
    piv = g.pivot_table(index=["seed", "attack"], columns="bits", values="f1")
    for b in ("mixed", "mixed2"):
        per_seed = (piv[b] - piv["uniform8"]).groupby("seed").mean().to_numpy()
        lo, hi = boot_ci(per_seed, level=0.90)
        tol = 0.02 if ds == "nbaiot" else 0.03
        rows.append(dict(dataset=ds, task=task, defense=d, contrast=f"{b}-uniform8", mean=per_seed.mean(), lo90=lo, hi90=hi, margin=tol,
                         equivalent=bool(lo > -tol and hi < tol)))
t = pd.DataFrame(rows); t.to_csv(ROOT / "results" / "tables" / "equivalence.csv", index=False)
summ = {"cells": len(t), "equivalent": int(t.equivalent.sum()),
        "by_contrast": t.groupby("contrast").equivalent.agg(["sum", "count"]).astype(int).to_dict("index"),
        "by_dataset": t.groupby("dataset").equivalent.agg(["sum", "count"]).astype(int).to_dict("index"),
        "not_equivalent": t[~t.equivalent].round(4).to_dict("records"),
        "smallest_margin_for_all": float(np.maximum(t.lo90.abs(), t.hi90.abs()).max())}
(ROOT / "results" / "tables" / "equivalence.json").write_text(json.dumps(summ, indent=1))
print(summ["cells"], "cells,", summ["equivalent"], "equivalent;", summ["by_contrast"], summ["by_dataset"])
print("margin that would make every cell equivalent:", round(summ["smallest_margin_for_all"], 3))
for r in summ["not_equivalent"]:
    print("  NOT equivalent:", r["dataset"], r["task"], r["defense"], r["contrast"], round(r["mean"], 3), (round(r["lo90"], 3), round(r["hi90"], 3)))
