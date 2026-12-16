"""Share of each client's training rows that the attack-class pool makes up (descriptive, for the repairs text).
Writes results/tables/acs_pool_share.json. Usage: python3 -I scripts/acs_pool_share.py"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import run_grid as rg

out = {}
for base in ("nbaiot", "iot23", "ciciot", "medbiot"):
    n0 = np.array([len(c["x_train"]) for c in rg.get_data("binary", base)["clients"]])
    n1 = np.array([len(c["x_train"]) for c in rg.get_data("binary", base + "_acs20")["clients"]])
    share = (n1 - n0) / n1
    out[base] = {"pool_rows": sorted(set((n1 - n0).tolist())), "own_rows_median": float(np.median(n0)),
                 "share_median": float(np.median(share)), "share_min": float(share.min()), "share_max": float(share.max())}
(ROOT / "results" / "tables" / "acs_pool_share.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
