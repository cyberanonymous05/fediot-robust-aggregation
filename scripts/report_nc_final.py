"""Noise-cover on the frozen test split: macro-F1 drop with 8-bit attackers, with 2-bit attackers (mixed2) and with
8-bit clients whose attacker is given the 2-bit hiding budget (budget-matched control). Paired by (dataset, task, seed);
Holm within (dataset, task). Reads final_main and final_ctrl. Writes results/tables/final_nc.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs, holm

ROOT = Path(__file__).resolve().parents[1]
main, ctrl = load_runs("final_main"), load_runs("final_ctrl")
rows = []
for (ds, task), g in main[main.defense.isin(ctrl.defense.unique())].groupby(["dataset", "task"]):
    res = []
    for d, s in g.groupby("defense"):
        none = s[s.attack == "none"].set_index(["bits", "seed"]).f1
        nc = s[s.attack == "noise_cover"].set_index(["bits", "seed"]).f1
        c = ctrl[(ctrl.dataset == ds) & (ctrl.task == task) & (ctrl.defense == d)].set_index("seed").f1
        drop = {b: none.xs(b, level="bits") - nc.xs(b, level="bits") for b in ("uniform8", "mixed", "mixed2")}
        dctrl = none.xs("uniform8", level="bits") - c
        def cmp(a, b):
            diff = (a - b).dropna().to_numpy()
            return diff.mean(), (wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0)
        m_u, p_u = cmp(drop["mixed2"], drop["uniform8"]); m_c, p_c = cmp(drop["mixed2"], dctrl)
        res.append(dict(dataset=ds, task=task, defense=d, drop_uniform8=drop["uniform8"].mean(), drop_mixed2=drop["mixed2"].mean(),
                        drop_ctrl=dctrl.mean(), mixed2_minus_uniform=m_u, p_u=p_u, mixed2_minus_ctrl=m_c, p_c=p_c, n=len(drop["mixed2"])))
    t = pd.DataFrame(res); t["p_u_holm"] = holm(t.p_u); t["p_c_holm"] = holm(t.p_c); rows.append(t)
out = pd.concat(rows)
out.to_csv(ROOT / "results" / "tables" / "final_nc.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print(out.round(3).to_string(index=False))
