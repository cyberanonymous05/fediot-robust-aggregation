"""Summarize a results/runs/<grid> directory: mean over seeds per (dataset, defense, attack, s_max).
For the worst-case protocol the per-seed maximum miss over the attacker family is also printed.
Usage: python3 -I scripts/dev_summary.py <grid> [<grid> ...]"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = defaultdict(list)
per_seed = defaultdict(lambda: defaultdict(list))
for g in sys.argv[1:]:
    for f in (ROOT / "results" / "runs" / g).glob("*.json"):
        r = json.loads(f.read_text())
        if "error" in r:
            print("ERROR", r["config"]["defense"], r["error"][:200]); continue
        c, fi = r["config"], r["final"]
        att = c["attack"] + (f"@{c['s_max']:g}" if c["attack"] == "evade_adaptive" else "") + (f"/{c['mal_frac']:g}" if c["attack"] != "none" else "")
        key = (c["dataset"], c["defense"], att)
        rows[key].append((fi["f1"], fi["miss"], fi["fpr"], r["honest_excl_all"], r["mal_tpr"], r["wall_s"]))
        if c["attack"].startswith("evade"):
            per_seed[(c["dataset"], c["defense"])][c["seed"]].append(fi["miss"])
print(f"{'dataset':9s} {'defense':44s} {'attack':22s} n   f1    miss  fpr   excl  tpr   s")
for k in sorted(rows):
    a = np.array(rows[k]).mean(0)
    print(f"{k[0]:9s} {k[1]:44s} {k[2]:22s} {len(rows[k]):<3d} " + " ".join(f"{v:5.3f}" for v in a[:5]) + f" {a[5]:4.0f}")
print("\nworst-case miss over the attacker family (per-seed max, mean over seeds)")
for k in sorted(per_seed):
    print(f"{k[0]:9s} {k[1]:44s} {np.mean([max(v) for v in per_seed[k].values()]):.3f}  (seeds {len(per_seed[k])})")
