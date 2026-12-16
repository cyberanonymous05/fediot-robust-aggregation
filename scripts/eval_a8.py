"""Mechanical verdicts for B1-B3 of Addendum 8 (docs/preregistration_extension.md): BOBA with FLTrust's root rows.
Needs a8_boba, a4_acs (FedAvg clean runs, same seeds) and a4_attacks (FLTrust, descriptive) to be complete.
Writes results/tables/hypotheses_a8.json and a8_*.csv. Usage: python3 -I scripts/eval_a8.py"""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from fedq.analysis import load_runs
import run_a4 as A
import run_a8 as A8

T = ROOT / "results" / "tables"
NEED = {"a8_boba": len(A8.a8_boba()), "a4_acs": len(A.a4_acs()), "a4_attacks": len(A.a4_attacks())}


def worst(df, fam):
    """Per (dataset, defense, seed): max miss over the attacker family; then mean over seeds (as in eval_a4.py)."""
    d = df[(df.frac == 0.3) & (df.task == "binary") & (df.bits == "mixed")]
    parts = []
    if "adaptive" in fam:
        parts.append(d[(d.attack == "evade_adaptive") & d.s_max.isin([1.0, 6.0])])
    if "tailored" in fam:
        parts.append(d[d.attack == "evade_tailored"])
    d = pd.concat(parts)
    return d.groupby(["dataset", "defense", "seed"]).miss.max().groupby(["dataset", "defense"]).mean()


out = {}
missing = {g: (len(list((ROOT / "results" / "runs" / g).glob("*.json"))), n) for g, n in NEED.items()}
if any(have < n for have, n in missing.values()):
    out = {h: {"verdict": f"pending {missing}"} for h in ("B1", "B2", "B3")}
else:
    bo, ac, at = load_runs("a8_boba"), load_runs("a4_acs"), load_runs("a4_attacks")
    failed = {g: df.attrs.get("failed", 0) for g, df in (("a8_boba", bo), ("a4_acs", ac), ("a4_attacks", at))}
    clean = lambda df, d: df[(df.attack == "none") & (df.defense == d) & (df.bits == "mixed")].groupby(["dataset", "task"]).f1.mean()
    cb, cf = clean(bo, "boba"), clean(ac[ac.dataset.isin(A.DS4)], "fedavg")
    b1 = {f"{ds}/{t}": {"boba": float(cb[(ds, t)]), "fedavg": float(cf[(ds, t)]), "gap": float(cf[(ds, t)] - cb[(ds, t)])}
          for ds, t in (("iot23", "behavior"), ("medbiot", "family"))}
    out["B1"] = {"cells": b1, "verdict": "PASS" if all(abs(v["gap"]) <= 0.05 for v in b1.values()) else "FAIL"}
    wo, wf = worst(bo, ("adaptive",)), worst(bo, ("adaptive", "tailored"))
    b2 = {ds: float(wo[(ds, "boba")]) for ds in ("iot23", "medbiot")}
    out["B2"] = {"miss": b2, "verdict": "PASS" if all(v > 0.5 for v in b2.values()) else "FAIL"}
    b3 = {ds: float(wf[(ds, "boba")]) for ds in A.DS4}
    out["B3"] = {"miss": b3, "verdict": "PASS" if all(v > 0.5 for v in b3.values()) else "FAIL"}
    out["failed_runs"] = failed
    # descriptive
    ft_o, ft_f = worst(at[at.defense == "fltrust"], ("adaptive",)), worst(at[at.defense == "fltrust"], ("adaptive", "tailored"))
    f1w = bo[(bo.frac == 0.3) & (bo.task == "binary") & bo.attack.isin(["evade_adaptive", "evade_tailored"])].groupby(["dataset", "seed"]).f1.min().groupby("dataset").mean()
    pd.DataFrame({"boba_orig": wo.xs("boba", level="defense"), "boba_full": wf.xs("boba", level="defense"),
                  "fltrust_orig": ft_o.xs("fltrust", level="defense"), "fltrust_full": ft_f.xs("fltrust", level="defense"),
                  "boba_f1_worst_seed": f1w}).to_csv(T / "a8_boba_evasion.csv")
    pd.DataFrame({"boba": cb, "fedavg": cf.reindex(cb.index)}).to_csv(T / "a8_boba_clean.csv")
    bo[(bo.frac == 0.2)].groupby(["dataset", "attack"]).f1.mean().unstack("attack").to_csv(T / "a8_boba_untargeted_f1.csv")

(T / "hypotheses_a8.json").write_text(json.dumps(out, indent=1, default=float))
for k, v in out.items():
    if isinstance(v, dict) and "verdict" in v:
        print(k, v["verdict"])
