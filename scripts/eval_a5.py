"""Mechanical verdicts for Addendum 5 (out-of-distribution attack-class sharing). Written before the grid was opened.
Usage: python3 -I scripts/eval_a5.py -> results/tables/hypotheses_a5.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import eval_a4 as E
import run_a5 as A5

out = {}
n = len(list((ROOT / "results" / "runs" / "a5_ood").glob("*.json")))
if n < len(A5.a5_ood()):
    out = {k: {"verdict": f"pending ({n}/{len(A5.a5_ood())})"} for k in ("O1", "O2", "O3")}
else:
    d = E.load("a5_ood")
    wo, wf = E.worst(d, ("adaptive",)), E.worst(d, ("adaptive", "tailored"))
    g = lambda w, ds: {r: float(w[(ds, r)]) for r in E.R6}
    o1 = {b: {"ood": g(wo, b + "_red_acsood20"), "unshared": g(wo, b + "_red")} for b in ("iot23", "medbiot")}
    ok1 = all(sum(v < 0.3 for v in o1[b]["ood"].values()) >= 3 and sum(v > 0.5 for v in o1[b]["unshared"].values()) >= 4 for b in o1)
    out["O1"] = {**o1, "verdict": "PASS" if ok1 else "FAIL"}
    o2 = {b: g(wo, b + "_red_acsin20") for b in ("iot23", "medbiot")}
    out["O2"] = {"in": o2, "verdict": "PASS" if all(sum(v < 0.3 for v in o2[b].values()) >= 4 for b in o2) else "FAIL"}
    cl = d[d.attack == "none"].groupby(["dataset", "task", "defense"]).f1.mean()
    o3 = {f"{b}/{t}": float(cl[(b + "_red_acsood20", t, "fedavg")] - cl[(b + "_red", t, "fedavg")])
          for b, t in (("iot23", "binary"), ("iot23", "behavior"), ("medbiot", "binary"), ("medbiot", "family"))}
    out["O3"] = {"fedavg_change": o3, "verdict": "PASS" if all(v > -0.02 for v in o3.values()) else "FAIL"}
    pd.DataFrame({"orig": wo, "full": wf}).reset_index().to_csv(ROOT / "results" / "tables" / "a5_ood_evasion.csv", index=False)
    cl.unstack("defense").to_csv(ROOT / "results" / "tables" / "a5_ood_clean_f1.csv")
(ROOT / "results" / "tables" / "hypotheses_a5.json").write_text(json.dumps(out, indent=1, default=float))
for k, v in out.items():
    print(k, v["verdict"])
