"""Applies the selection rule of Addendum 11 part A (docs/preregistration_extension.md) to a development grid.
Usage: python3 -I scripts/select_a11.py dev_hybrid|dev_round2 [reference-defense]
Prints every number the rule uses; the rule is not modified by this script."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CVAS = "cva:mode=abs,z=-0.5,anchor=2"
DS = ("iot23", "medbiot", "toniot")


def load(grid):
    idx = defaultdict(dict)
    for f in (ROOT / "results" / "runs" / grid).glob("*.json"):
        r = json.loads(f.read_text())
        if "error" in r:
            continue
        c = r["config"]
        idx[(c["dataset"], c["defense"], c["attack"], round(c["mal_frac"], 3), c["s_max"] if c["attack"] == "evade_adaptive" else None,
             c.get("mal_tier", "any") if c["attack"] != "none" else None)][c["seed"]] = r["final"]
    return idx


def g(idx, ds, d, attack="none", frac=0.0, s=None, tier=None):
    return idx.get((ds, d, attack, round(frac, 3), s, tier if attack != "none" else None), {})


def worst30(idx, ds, d):
    fam = [g(idx, ds, d, "evade_adaptive", 0.3, 1.0, "mcu"), g(idx, ds, d, "evade_adaptive", 0.3, 6.0, "mcu"),
           g(idx, ds, d, "evade_tailored", 0.3, None, "mcu"), g(idx, ds, d, "evade_gate", 0.3, None, "mcu")]
    if not all(fam):
        return {}
    seeds = set.intersection(*[set(x) for x in fam])
    return {s: max(x[s]["miss"] for x in fam) for s in seeds}


def mean(x):
    v = list(x.values()) if isinstance(x, dict) else list(x)
    return float(np.mean(v)) if v else float("nan")


def main():
    grid = sys.argv[1]
    ref = sys.argv[2] if len(sys.argv) > 2 else CVAS
    idx = load(grid)
    defs = sorted({k[1] for k in idx if k[1] not in ("fedavg", "server_only")})
    fed = {ds: mean({s: r["f1"] for s, r in g(idx, ds, "fedavg").items()}) for ds in DS}
    out = {}
    for d in defs:
        f1 = {ds: mean({s: r["f1"] for s, r in g(idx, ds, d).items()}) for ds in DS}
        wc = {ds: mean(worst30(idx, ds, d)) for ds in DS}
        l50 = {ds: mean({s: r["miss"] for s, r in g(idx, ds, d, "evade_tailored", 0.5, None, "any").items()}) for ds in DS}
        out[d] = {"clean_f1": f1, "eligible": bool(all(f1[ds] >= fed[ds] - 0.03 for ds in DS)), "worst30": wc, "worst30_mean": mean(wc.values()),
                  "tailored50_mean": mean(l50.values())}
    print("fedavg clean F1:", {k: round(v, 3) for k, v in fed.items()})
    for d, v in out.items():
        print(f"{d:40s} elig={v['eligible']!s:5} cleanF1={[round(x, 3) for x in v['clean_f1'].values()]} wc30={[round(x, 3) for x in v['worst30'].values()]} "
              f"mean={v['worst30_mean']:.3f} t50={v['tailored50_mean']:.3f}")
    cands = [d for d in defs if d not in ("fltrust", "fedgreed", ref)]
    elig = sorted([d for d in cands if out[d]["eligible"] and out[d]["worst30_mean"] == out[d]["worst30_mean"]], key=lambda d: out[d]["worst30_mean"])
    verdict = {"reference": ref, "reference_worst30_mean": out[ref]["worst30_mean"], "eligible": elig}
    if elig:
        best = elig[0]
        if len(elig) > 1 and abs(out[elig[1]]["worst30_mean"] - out[best]["worst30_mean"]) <= 0.01 and out[elig[1]]["tailored50_mean"] < out[best]["tailored50_mean"]:
            best = elig[1]
        verdict["best"] = best
        verdict["improvement_over_reference"] = out[ref]["worst30_mean"] - out[best]["worst30_mean"]
        verdict["winner"] = best if verdict["improvement_over_reference"] >= 0.02 else None
    else:
        verdict["winner"] = None
    print(json.dumps(verdict, indent=1))
    (ROOT / "results" / "tables" / f"select_{grid}.json").write_text(json.dumps({"verdict": verdict, "rows": out}, indent=1, default=float))


if __name__ == "__main__":
    main()
