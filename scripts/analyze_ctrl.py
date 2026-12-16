"""Budget-matched control for H2': does the noise_cover damage at 2-bit come from precision heterogeneity or
simply from the larger hiding budget? Compare, per defense and seed (100-109, validation):
  drop_mixed2 = F1(mixed2, none)   - F1(mixed2, noise_cover)
  drop_ctrl   = F1(uniform8, none) - F1(uniform8 + 2-bit budget, noise_cover)"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
cell = {}
for g in ("iot23_nc", "iot23_ctrl"):
    for p in (ROOT / "results" / "runs" / g).glob("*.json"):
        r = json.loads(p.read_text())
        if "error" in r: continue
        c = r["config"]; cell[(r["task"], c["defense"], c["attack"], r["bits_setting"], c["seed"])] = r["final"]["f1"]
out = {}
for task in ("behavior", "binary"):
    print(f"\n## {task}: F1 drop, mean±sd over 10 seeds (positive = attack hurts)")
    print("defense".ljust(13) + "mixed2(2-bit clients)".ljust(24) + "ctrl(8-bit, 2-bit budget)".ljust(26) + "mixed2-ctrl   p")
    for d in ["fedavg", "median", "trimmed_mean", "multikrum", "cclip", "rfa", "fltrust"]:
        a = np.array([cell[(task, d, "none", "mixed2", s)] - cell[(task, d, "noise_cover", "mixed2", s)] for s in range(100, 110)])
        b = np.array([cell[(task, d, "none", "uniform8", s)] - cell[(task, d, "noise_cover", "budget2_uniform8", s)] for s in range(100, 110)])
        diff = a - b
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else float("nan")
        out[f"{task}|{d}"] = {"drop_mixed2": float(a.mean()), "drop_ctrl": float(b.mean()), "diff": float(diff.mean()), "p": float(p)}
        print(d.ljust(13) + f"{a.mean():+.3f}±{a.std():.3f}".ljust(24) + f"{b.mean():+.3f}±{b.std():.3f}".ljust(26) + f"{diff.mean():+.3f}  {p:.3f}")
(ROOT / "results" / "iot23_ctrl_summary.json").write_text(json.dumps(out, indent=2))
