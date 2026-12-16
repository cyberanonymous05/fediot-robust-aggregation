"""Summarize the adaptive-evasion grid: miss rate (attack traffic classified benign) by defense,
precision setting and attacker share. Validation split only."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
runs = [json.loads(p.read_text()) for p in (ROOT / "results" / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "evade")).glob("*.json")]
bad = [r for r in runs if "error" in r]; runs = [r for r in runs if "error" not in r]
print(f"{len(runs)} ok, {len(bad)} failed")
cell = defaultdict(list)
for r in runs: cell[(r["config"]["defense"], r["bits_setting"], r["config"]["mal_frac"])].append(r)
defs = ["fedavg", "median", "trimmed_mean", "multikrum", "cclip", "rfa", "fltrust", "nat_naive", "nat"]
fr = (0.1, 0.2, 0.3, 0.4); sets = ["uniform8", "mixed", "mixed2"]
def m(k, f):
    v = [f(r) for r in cell[k]]; return (np.mean(v), np.std(v)) if v else (np.nan, np.nan)
miss = lambda r: r["final"]["miss"]
for s in sets:
    print(f"\nMISS RATE (attack traffic called benign), precision={s}, mean±sd over 3 seeds")
    print("defense".ljust(14) + "".join(f"frac={f}".ljust(16) for f in fr))
    for d in defs:
        print(d.ljust(14) + "".join(f"{m((d, s, f), miss)[0]:.3f}±{m((d, s, f), miss)[1]:.3f}".ljust(16) for f in fr))
print("\nHONEST EXCLUSION RATE (all honest clients), mean over seeds, frac=0.3")
for d in defs: print(d.ljust(14) + "".join(f"{s}: {m((d, s, 0.3), lambda r: r['honest_excl_all'])[0]:.2f}".ljust(18) for s in sets))
print("\nATTACKER MEAN SCALE (largest scale not excluded; s_max=6), frac=0.3")
for d in defs: print(d.ljust(14) + "".join(f"{s}: {m((d, s, 0.3), lambda r: r['adaptive_scale_mean'])[0]:.2f}".ljust(18) for s in sets))
