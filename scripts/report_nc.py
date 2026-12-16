"""Confirmatory noise_cover test + budget-matched control (bench_nc, seeds 100-109, validation).
H2': 2-bit attackers (mixed2) cause >= 0.10 more macro-F1 drop than uniform INT8.
Control: 8-bit clients with the attacker given the 2-bit hiding budget (budget2_uniform8).
Holm correction is applied across the defenses within each (dataset, task)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs, paired, holm

ROOT = Path(__file__).resolve().parents[1]
df = load_runs("bench_nc")
print(len(df), "runs;", df.attrs["failed"], "failed")
rows = []
for (ds, task), g in df.groupby(["dataset", "task"]):
    res = []
    for d in sorted(g.defense.unique()):
        s = g[g.defense == d]
        none = s[s.attack == "none"].set_index(["bits", "seed"]).f1
        nc = s[s.attack == "noise_cover"].set_index(["bits", "seed"]).f1
        drop = {}
        for b in ("uniform8", "mixed", "mixed2"):
            drop[b] = (none.xs(b, level="bits") - nc.xs(b, level="bits")).dropna()
        drop["budget2_uniform8"] = (none.xs("uniform8", level="bits") - nc.xs("budget2_uniform8", level="bits")).dropna()
        def cmp(a, b):
            j = pd.concat([drop[a], drop[b]], axis=1, keys=["a", "b"]).dropna()
            diff = (j.a - j.b).to_numpy()
            from scipy.stats import wilcoxon
            p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            return diff.mean(), p
        d_m2, p_m2 = cmp("mixed2", "uniform8")
        d_ct, p_ct = cmp("mixed2", "budget2_uniform8")
        res.append(dict(dataset=ds, task=task, defense=d, drop_uniform8=drop["uniform8"].mean(), drop_mixed=drop["mixed"].mean(),
                        drop_mixed2=drop["mixed2"].mean(), drop_ctrl=drop["budget2_uniform8"].mean(),
                        mixed2_minus_uniform=d_m2, p_vs_uniform=p_m2, mixed2_minus_ctrl=d_ct, p_vs_ctrl=p_ct))
    t = pd.DataFrame(res)
    t["p_vs_uniform_holm"] = holm(t.p_vs_uniform); t["p_vs_ctrl_holm"] = holm(t.p_vs_ctrl)
    rows.append(t)
out = pd.concat(rows)
out.to_csv(ROOT / "results" / "tables" / "nc_confirmatory.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print(out.round(3).to_string(index=False))
