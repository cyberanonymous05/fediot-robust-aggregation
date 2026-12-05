"""Apply the final-gate selection rule of docs/disclosures.md (2026-12-05, written before r1_dev1b was read) to r1_dev + r1_dev1b.
Usage: python3 -I scripts/r1_select_final.py -> printed table and choice, results/tables/r1_select_final.json"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_r1 as R  # noqa: E402

CAND = {"CVA-P-F": {"A": R.CVAPF_A, "B": R.CVAPF_A + ",fq=1,fz=0", "C": R.CVAPF_A + ",fq=1,fz=-0.5"},
        "CVA-H-F": {"A'": R.CVAHF_A, "B'": R.CVAHF_A + ",fz=0"}}
BASE = {"CVA-P-F": R.CVAP, "CVA-H-F": R.CVAH}


def load():
    out = []
    for g in ("r1_dev", "r1_dev1b"):
        for p in (ROOT / "results" / "runs" / g).glob("*.json"):
            r = json.loads(p.read_text())
            if "error" not in r:
                out.append(r)
    return out


def stats(runs, d):
    rs = [r for r in runs if r["config"]["defense"] == d]
    f1 = defaultdict(list); worst = defaultdict(lambda: defaultdict(float)); fb = []; span = defaultdict(list)
    for r in rs:
        c = r["config"]
        if c["attack"] == "none":
            f1[c["dataset"]].append(r["final"]["f1"])
        elif c["mal_frac"] == 0.6 and c["attack"] in ("evade_gate", "evade_tailored"):
            worst[c["dataset"]][c["seed"]] = max(worst[c["dataset"]][c["seed"]], r["final"]["miss"])
        elif c["attack"] == "evade_span":
            span[c["dataset"]].append(r["final"]["miss"])
        fb += [x["deployed_r"] for x in r.get("diag", []) if x["round"] > 20]
    return {"fallback_late": float(np.mean(fb)) if fb else float("nan"),
            "miss60": float(np.mean([np.mean(list(v.values())) for v in worst.values()])) if worst else float("nan"),
            "f1": float(np.mean([np.mean(v) for v in f1.values()])) if f1 else float("nan"),
            "span60": float(np.mean([np.mean(v) for v in span.values()])) if span else None,
            "n_runs": len(rs), "datasets": sorted(f1)}


def main():
    runs = load()
    res = {}
    for rule, cands in CAND.items():
        base = stats(runs, BASE[rule])
        res[rule] = {"base": base, "cands": {k: stats(runs, d) for k, d in cands.items()}}
        ok = {k: v for k, v in res[rule]["cands"].items() if v["f1"] >= base["f1"] - 0.02 and v["fallback_late"] <= 0.8}
        choice = min(ok, key=lambda k: ok[k]["miss60"]) if ok else ("B" if rule == "CVA-P-F" else "B'")
        res[rule]["qualified"] = sorted(ok); res[rule]["choice"] = choice; res[rule]["choice_rule"] = cands[choice]
        print(rule, "base", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in base.items() if k != "datasets"})
        for k, v in res[rule]["cands"].items():
            print("  ", k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "datasets"})
        print("  qualified:", sorted(ok), "choice:", choice, cands[choice])
    (ROOT / "results" / "tables" / "r1_select_final.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
