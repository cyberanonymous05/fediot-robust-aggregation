"""Development summary for revision R1 (validation split, dev seeds): miss, F1 and per-round diagnostics by rule."""
import json, sys, collections
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
grid = sys.argv[1] if len(sys.argv) > 1 else "r1_dev"
rows = collections.defaultdict(list)
for p in (ROOT / "results" / "runs" / grid).glob("*.json"):
    r = json.loads(p.read_text())
    if "error" in r:
        print("ERROR", r["config"]["defense"], r["error"][:200]); continue
    c = r["config"]; d = r.get("diag", [])
    late = [x for x in d if x["round"] > 20]
    rec = dict(f1=r["final"]["f1"], miss=r["final"]["miss"], fpr=r["final"]["fpr"], wall=r["wall_s"],
               fallback=np.mean([x["deployed_r"] for x in d]) if d else np.nan,
               fb_late=np.mean([x["deployed_r"] for x in late]) if late else np.nan,
               capb=np.mean([x["cap_bound"] for x in d]) if d else np.nan,
               viol=np.mean([x["violates"] and not x["deployed_r"] for x in d]) if d else np.nan,
               r_viol=np.mean([x["stat_r"] > (0 if "cvap" in c["defense"] else -0.5) for x in d]) if d else np.nan,
               hold_viol=np.mean([(x.get("hold_out", np.nan) > (0 if "cvap" in c["defense"] else -0.5)) for x in d if not x["deployed_r"]]) if d else np.nan,
               keptmal=np.mean([x["kept_mal"] / max(1, x["n_mal"]) for x in d if x["n_mal"]]) if d and any(x["n_mal"] for x in d) else np.nan,
               m_out=np.mean([x["mstat_out"] > 0 for x in d if not x["deployed_r"]]) if d and "mstat_out" in d[0] and any(not x["deployed_r"] for x in d) else np.nan,
               m_r=np.mean([x["mstat_r"] > 0 for x in d]) if d and "mstat_r" in d[0] else np.nan,
               m_r5=np.mean([x["mstat_r"] > -0.5 for x in d]) if d and "mstat_r" in d[0] else np.nan,
               rank=np.mean([x.get("basis_rank", np.nan) for x in d]) if d else np.nan, k=np.mean([x.get("basis_k", np.nan) for x in d]) if d else np.nan)
    rows[(c["dataset"], c["defense"].replace("cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8", "CVAH").replace("cvap:lam=0,tail=0.5,z=0,ew=1", "CVAP").replace(",final=1,rank_tol=1e-10", "-F"), c["attack"], c["mal_frac"])].append(rec)
keys = ["f1", "miss", "fpr", "fallback", "fb_late", "capb", "viol", "r_viol", "hold_viol", "keptmal", "m_out", "m_r", "m_r5", "k", "wall"]
print("dataset defense attack frac n | " + " ".join(keys))
for k in sorted(rows):
    v = rows[k]
    print(*k, len(v), "|", " ".join(f"{np.nanmean([x[m] for x in v]):.3f}" if not np.all(np.isnan([x[m] for x in v])) else "  -  " for m in keys))
