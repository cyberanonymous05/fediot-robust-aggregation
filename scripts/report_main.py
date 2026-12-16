"""Tables for the main benchmark grid (bench_main, validation split unless a final_main grid is requested).

Usage: python scripts/report_main.py [grid]   (default bench_main)

Writes CSVs to results/tables/<grid>_*.csv and prints compact summaries. All contrasts are paired by
(dataset, task, seed); p-values are Wilcoxon signed-rank, Holm-corrected within (dataset, task).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs, holm, friedman_ranks, boot_ci
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
GRID = sys.argv[1] if len(sys.argv) > 1 else "bench_main"
OUT = ROOT / "results" / "tables"; OUT.mkdir(parents=True, exist_ok=True)
df = load_runs(GRID)
print(f"{GRID}: {len(df)} runs, {df.attrs['failed']} failed")
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)

# 1. clean accuracy of every rule by precision setting
clean = df[df.attack == "none"]
t1 = clean.pivot_table(index=["dataset", "task", "defense"], columns="bits", values="f1", aggfunc="mean")
t1.to_csv(OUT / f"{GRID}_clean_f1.csv")
print("\n== Clean macro-F1 by defense and precision (mean over seeds)"); print(t1.round(3))

# 2. attack matrix, mixed precision
for (ds, task), g in df.groupby(["dataset", "task"]):
    m = g[g.bits == "mixed"].pivot_table(index="defense", columns="attack", values="f1", aggfunc="mean")
    m.to_csv(OUT / f"{GRID}_attack_f1_{ds}_{task}.csv")
    print(f"\n== {ds}/{task}: macro-F1 under attack, mixed precision"); print(m.round(3))
    asr = g[(g.bits == "mixed") & g.attack.isin(["backdoor_mr", "dba", "none"])].pivot_table(
        index="defense", columns="attack", values="asr", aggfunc="mean")
    print(f"-- backdoor success rate (attack rows with trigger called benign)"); print(asr.round(3))

# 3. does the precision setting change anything? paired contrasts per (dataset, task, defense, attack)
rows = []
for (ds, task), g in df.groupby(["dataset", "task"]):
    res = []
    for (d, a), s in g.groupby(["defense", "attack"]):
        piv = s.pivot_table(index="seed", columns="bits", values="f1")
        for b in ("mixed", "mixed2"):
            if b in piv and "uniform8" in piv:
                diff = (piv[b] - piv["uniform8"]).dropna().to_numpy()
                if len(diff) >= 2:
                    p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                    res.append(dict(dataset=ds, task=task, defense=d, attack=a, contrast=f"{b}-uniform8",
                                    mean_diff=diff.mean(), p=p, n=len(diff)))
    t = pd.DataFrame(res)
    if len(t):
        t["p_holm"] = holm(t.p)   # family: all contrasts within this (dataset, task)
        rows.append(t)
prec = pd.concat(rows) if rows else pd.DataFrame()
prec.to_csv(OUT / f"{GRID}_precision_contrasts.csv", index=False)
if len(prec):
    print("\n== Precision effect on macro-F1 (paired by seed; negative = lower than uniform INT8)")
    print(prec.groupby(["dataset", "task", "contrast"]).apply(lambda x: pd.Series({
        "cells": len(x), "mean_diff": x.mean_diff.mean(), "worst": x.mean_diff.min(),
        "significant_holm_0.05": int((x.p_holm < 0.05).sum()), "sig_negative": int(((x.p_holm < 0.05) & (x.mean_diff < 0)).sum())})).round(4))
    print("\nCells with a significant NEGATIVE precision effect:")
    print(prec[(prec.p_holm < 0.05) & (prec.mean_diff < 0)].sort_values("mean_diff").round(4).head(25).to_string(index=False))

# 4. honest-client exclusion (fairness to low-bit clients), no-attack runs
ex = clean[clean.defense.isin(["multikrum", "bulyan", "fltrust", "flame", "nat2"])].pivot_table(
    index=["dataset", "task", "defense"], columns="bits", values=["excl_all", "excl_mcu"], aggfunc="mean")
ex.to_csv(OUT / f"{GRID}_honest_exclusion.csv")
print("\n== Honest-client exclusion rate, no attack"); print(ex.round(3))

# 5. overall ranking across blocks
ranks, info = friedman_ranks(df[df.attack != "none"], "f1", "defense",
                             blocks=("dataset", "task", "seed", "bits", "attack"))
print(f"\n== Friedman average rank over {info['n_blocks']} blocks (1 = best), chi2={info['chi2']:.1f}, p={info['p']:.2g}")
print(ranks.round(2))
ranks.to_frame("avg_rank").to_csv(OUT / f"{GRID}_friedman_ranks.csv")

# 6. uplink cost
cost = df[df.attack == "none"].groupby(["dataset", "task", "bits"]).bytes_up.mean().unstack()
cost.to_csv(OUT / f"{GRID}_uplink_bytes.csv")
print("\n== Mean uplink bytes per run (100 rounds)"); print(cost.round(0))
