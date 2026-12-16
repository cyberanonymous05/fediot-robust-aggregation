"""Verdicts S1-S4 (docs/preregistration_extension.md, addendum 3). Writes results/tables/hypotheses_share.json, share_miss.csv, share_asr.csv.
Usage: python3 -I scripts/eval_share.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs

ROOT = Path(__file__).resolve().parents[1]; T = ROOT / "results" / "tables"
d = load_runs("ext_share"); assert d.attrs["failed"] == 0
LAM = {"iot23": 0, "iot23_mix10": .1, "iot23_mix25": .25, "iot23_mix50": .5, "iot23_iid": 1, "ciciot": 0, "ciciot_mix10": .1, "ciciot_mix25": .25, "ciciot_iid": 1}
d["lam"] = d.dataset.map(LAM); d["family"] = d.dataset.str.split("_").str[0]
ev = d[d.attack == "evade_adaptive"].groupby(["family", "lam", "defense", "seed"]).miss.max().reset_index().groupby(["family", "lam", "defense"]).miss.mean().unstack("lam")
ev.to_csv(T / "share_miss.csv")
asr = d[d.attack == "backdoor_mr"].groupby(["family", "lam", "defense"]).asr.mean().unstack("lam"); asr.to_csv(T / "share_asr.csv")
ipm = d[d.attack == "ipm"].groupby(["family", "lam", "defense"]).f1.mean().unstack("lam"); ipm.to_csv(T / "share_ipm_f1.csv")
R6 = ["median", "bulyan", "cclip", "rfa", "multikrum", "flame"]
res = {}
e = ev.loc["iot23"]
res["S1"] = dict(verdict="PASS" if all(e.loc[r, 0.25] < 0.3 and e.loc[r, 0.0] > 0.5 for r in R6) else "FAIL", miss={r: {str(k): float(v) for k, v in e.loc[r].items()} for r in R6})
c = ev.loc["ciciot"]
app = all(c.loc[r, 0.0] > 0.5 for r in R6)
res["S2"] = dict(verdict=("PASS" if all(c.loc[r, 0.25] < 0.3 for r in R6) else "FAIL") if app else "N/A (rules not above 0.5 at lam=0)",
                 miss={r: {str(k): float(v) for k, v in c.loc[r].items()} for r in R6})
res["S3"] = dict(verdict="PASS" if all(asr.loc[(f, r), 0.25] >= 0.9 for f in ("iot23", "ciciot") for r in ("fedavg", "median", "trimmed_mean", "rfa")) else "FAIL",
                 asr_at_0_25={f"{f}/{r}": float(asr.loc[(f, r), 0.25]) for f in ("iot23", "ciciot") for r in ("fedavg", "median", "trimmed_mean", "rfa")})
res["S4"] = {f"{f}/{r}": next((float(l) for l in sorted(ev.loc[f].columns) if ev.loc[(f, r), l] < 0.3), None) for f in ("iot23", "ciciot") for r in R6}
(T / "hypotheses_share.json").write_text(json.dumps(res, indent=1, default=float))
for h in sorted(res):
    print(h, res[h]["verdict"] if isinstance(res[h], dict) and "verdict" in res[h] else "")
