"""Adaptive evasion grid: miss rate (attack traffic classified benign) and macro-F1 by defense, attacker share and
precision; honest exclusion; attacker scale reached. Usage: python scripts/report_evade.py [grid]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs, holm
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
GRID = sys.argv[1] if len(sys.argv) > 1 else "bench_evade"
OUT = ROOT / "results" / "tables"; OUT.mkdir(parents=True, exist_ok=True)
df = load_runs(GRID)
print(f"{GRID}: {len(df)} runs, {df.attrs['failed']} failed")
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
order = ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "fltrust", "flame", "nat_naive", "nat", "nat2"]
for (ds, task), g in df.groupby(["dataset", "task"]):
    for metric in ("miss", "f1"):
        t = g.pivot_table(index="defense", columns=["bits", "frac"], values=metric, aggfunc="mean").reindex(order)
        t.to_csv(OUT / f"{GRID}_{metric}_{ds}_{task}.csv")
        print(f"\n== {ds}/{task}: {metric} (mean over seeds) by precision and attacker share"); print(t.round(3))
    s = g[g.frac == 0.3].pivot_table(index="defense", columns="bits", values="scale", aggfunc="mean").reindex(order)
    print(f"-- attacker scale reached at 30% (s_max cap 6)"); print(s.round(2))

# paired precision contrast on miss rate
rows = []
for (ds, task), g in df.groupby(["dataset", "task"]):
    for (d, f), s in g.groupby(["defense", "frac"]):
        piv = s.pivot_table(index="seed", columns="bits", values="miss")
        for b in ("mixed", "mixed2"):
            diff = (piv[b] - piv["uniform8"]).dropna().to_numpy()
            if len(diff) >= 2:
                p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                rows.append(dict(dataset=ds, task=task, defense=d, frac=f, contrast=f"{b}-uniform8", mean_diff=diff.mean(), p=p, n=len(diff)))
t = pd.DataFrame(rows)
t["p_holm"] = holm(t.p)
t.to_csv(OUT / f"{GRID}_precision_miss_contrasts.csv", index=False)
print("\n== Precision effect on miss rate: summary per contrast"); print(t.groupby("contrast").agg(cells=("p", "size"), mean_diff=("mean_diff", "mean"),
      worst_increase=("mean_diff", "max"), sig=("p_holm", lambda x: int((x < 0.05).sum()))).round(4))
