"""Revision R1: re-execute stored runs of a17_test/a18_test on the revised code (same machine as those grids) and compare every
stored field of 'final', 'hist' and 'detection' exactly. Usage: python3 -I scripts/r1_repro_check.py -> results/tables/repro_check_r1.json"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import run_grid as rg
from fedq.fl import Config, run

PICK = [("a17_test", "iot23", "fltrust", "none", 0.0), ("a17_test", "iot23", "cvap:lam=0,tail=0.5,z=0,ew=1", "none", 0.0),
        ("a17_test", "iot23", "cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8", "evade_tailored", 0.6),
        ("a17_test", "toniot", "fedgreed", "evade_gate", 0.6), ("a17_test", "medbiot", "cvap:lam=0,tail=0.5,z=0,ew=1", "evade_adaptive", 0.3),
        ("a18_test", "ciciot", "server_only", "none", 0.0)]


def main():
    out = []
    for grid, ds, d, att, f in PICK:
        cand = [json.loads(p.read_text()) for p in (ROOT / "results" / "runs" / grid).glob("*.json")]
        r = next(x for x in cand if x["config"]["dataset"] == ds and x["config"]["defense"] == d and x["config"]["attack"] == att
                 and abs(x["config"]["mal_frac"] - f) < 1e-9 and x["config"]["seed"] == min(y["config"]["seed"] for y in cand))
        c = dict(r["config"])
        for k in ("hidden", "banned", "tier_mix"):
            c[k] = tuple(c[k])
        new = run(Config(**c), rg.get_data(r["task"], ds))
        diffs = [f"final.{k}" for k in r["final"] if json.dumps(r["final"][k], sort_keys=True) != json.dumps(new["final"][k], sort_keys=True, default=float)]
        diffs += [k for k in ("hist", "detection", "honest_excl_all", "bytes_up") if json.dumps(r[k], sort_keys=True) != json.dumps(new[k], sort_keys=True, default=float)]
        out.append({"grid": grid, "dataset": ds, "defense": d, "attack": att, "frac": f, "seed": c["seed"], "differences": diffs})
        print(out[-1], flush=True)
    (ROOT / "results" / "tables" / "repro_check_r1.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
