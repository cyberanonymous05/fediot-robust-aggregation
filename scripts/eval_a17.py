"""Verdicts for Addendum 17 (docs/preregistration_extension.md): CVA-P on the a17_test grid (test split, seeds 490-499); written and hashed before any of them was run.
Failures are reported as computed. Usage: python3 -I scripts/eval_a17.py -> results/tables/a17_eval.json and a printed report"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_a10 as E

CVAH, CVAP, FL, FG = E.CVAS + ",max_peel=0.8", "cvap:lam=0,tail=0.5,z=0,ew=1", "fltrust", "fedgreed"
DS4, MAJ, GRID = ("iot23", "medbiot", "toniot", "ciciot"), (0.5, 0.6), ["a17_test"]
RULES = (CVAP, CVAH, FL, FG)


def family(idx, ds, d, f, span=True):
    """per-seed maximum miss over the attackers at share f: scaled, rule-in-the-loop, gate-aware and, for CVA-P, projection-aware; {} if a member is missing"""
    fam = [E.metric(E.get(idx, ds, d, "evade_adaptive", f, s_max=6.0, tier="any"), "miss"), E.metric(E.get(idx, ds, d, "evade_tailored", f, tier="any"), "miss"),
           E.metric(E.get(idx, ds, d, "evade_gate", f, tier="any"), "miss")]
    if d == CVAP and span:
        fam.append(E.metric(E.get(idx, ds, d, "evade_span", f, tier="any"), "miss"))
    seeds = set.intersection(*[set(x) for x in fam]) if all(fam) else set()
    return {s: max(x[s] for x in fam) for s in seeds}


def evaluate(idx):
    out, tests, cells, nospan = {}, [], {}, {}
    for ds in DS4:
        for f in MAJ:
            k = f"{ds}@{f}"
            w = {d: family(idx, ds, d, f) for d in RULES}
            cells[k] = {d: E.mean(w[d]) for d in w}
            nospan[k] = E.mean(family(idx, ds, CVAP, f, span=False))
            tests.append((f"Q1 {k} CVA-P<FLTrust", E.paired_less(w[CVAP], w[FL])))
            tests.append((f"Q2 {k} CVA-P<CVA-H", E.paired_less(w[CVAP], w[CVAH])))
    out["majority"], out["cvap_without_span"] = cells, nospan
    out["Q1"] = {"n_cells": sum(v[CVAP] < v[FL] for v in cells.values())}
    out["Q2"] = {"n_cells": sum(v[CVAP] < v[CVAH] for v in cells.values())}
    out["Q3"] = {"n_cells": sum(v[CVAP] <= 0.35 for v in cells.values())}
    out["Q4"] = {"n_cells": sum(v[CVAP] - v[FG] <= 0.03 for v in cells.values()), "diff": {k: v[CVAP] - v[FG] for k, v in cells.items()}}
    f1 = {ds: {d: E.mean(E.metric(E.get(idx, ds, d), "f1")) for d in ("fedavg", *RULES)} for ds in DS4}
    out["Q5"] = {"detail": f1, "n_ok": sum(f1[ds][CVAP] >= f1[ds]["fedavg"] - 0.03 for ds in DS4)}
    wc = {ds: {d: E.mean(E.worst_case(idx, ds, d)) for d in RULES} for ds in DS4}
    out["Q6"] = {"detail": wc, "n_ok": sum(wc[ds][CVAP] <= wc[ds][FL] + 0.03 for ds in DS4)}
    rise = {k: cells[k][CVAP] - nospan[k] for k in cells}
    out["Q7"] = {"n_cells": sum(v <= 0.10 for v in rise.values()), "rise": rise}
    rej = E.holm([p for _, p in tests])
    out["holm"] = {n: {"p": p, "reject": bool(r)} for (n, p), r in zip(tests, rej)}
    out["Q1"]["pass"] = bool(out["Q1"]["n_cells"] >= 7)
    out["Q2"]["pass"] = bool(out["Q2"]["n_cells"] >= 7)
    out["Q3"]["pass"] = bool(out["Q3"]["n_cells"] >= 6)
    out["Q4"]["pass"] = bool(out["Q4"]["n_cells"] >= 6)
    out["Q5"]["pass"] = bool(out["Q5"]["n_ok"] >= 3)
    out["Q6"]["pass"] = bool(out["Q6"]["n_ok"] >= 3)
    out["Q7"]["pass"] = bool(out["Q7"]["n_cells"] >= 6)
    out["n_seeds"] = {f"{ds}@{f}": len(family(idx, ds, CVAP, f)) for ds in DS4 for f in MAJ}
    return out


def main():
    res = evaluate(E.load(GRID))
    (ROOT / "results" / "tables" / "a17_eval.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"):
        print(k, "PASS" if res[k]["pass"] else "FAIL", json.dumps({a: b for a, b in res[k].items() if a != "pass"}, default=float)[:500])
    print("Holm rejects:", [k for k, v in res["holm"].items() if v["reject"]])


if __name__ == "__main__":
    main()
