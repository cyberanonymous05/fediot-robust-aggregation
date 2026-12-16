"""Verdicts for Addendum 15 (docs/preregistration_extension.md): the gate-aware attacker at 50% and 60% attackers (a15_test grid, test split,
seeds 470-479); written and hashed before any of them was run. Failures are reported as computed.
Usage: python3 -I scripts/eval_a15.py -> results/tables/a15_eval.json and a printed report"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_a10 as E

CVAS, CVAH, NOGATE, FL, FG = E.CVAS, E.CVAS + ",max_peel=0.8", E.NOGATE, "fltrust", "fedgreed"
DS4, MAJ, GRID = ("iot23", "medbiot", "toniot", "ciciot"), (0.5, 0.6), ["a15_test"]
RULES = (CVAH, CVAS, NOGATE, FL, FG)


def family(idx, ds, d, f, gate=True):
    """per-seed maximum miss over the attacker family at share f; {} if a member is missing for some seed"""
    fam = [E.metric(E.get(idx, ds, d, "evade_adaptive", f, s_max=6.0, tier="any"), "miss"), E.metric(E.get(idx, ds, d, "evade_tailored", f, tier="any"), "miss")]
    if gate:
        fam.append(E.metric(E.get(idx, ds, d, "evade_gate", f, tier="any"), "miss"))
    seeds = set.intersection(*[set(x) for x in fam]) if all(fam) else set()
    return {s: max(x[s] for x in fam) for s in seeds}


def evaluate(idx):
    out, tests, cells, no_gate_attacker = {}, [], {}, {}
    for ds in DS4:
        for f in MAJ:
            k = f"{ds}@{f}"
            w = {d: family(idx, ds, d, f) for d in RULES}
            cells[k] = {d: E.mean(w[d]) for d in w}
            no_gate_attacker[k] = E.mean(family(idx, ds, CVAH, f, gate=False))
            tests.append((f"P1 {k} CVA-H<FLTrust", E.paired_less(w[CVAH], w[FL])))
            tests.append((f"P3 {k} CVA-H<no-gate", E.paired_less(w[CVAH], w[NOGATE])))
    out["majority"], out["cvah_without_gate_attacker"] = cells, no_gate_attacker
    out["P1"] = {"n_cells": sum(v[CVAH] < v[FL] for v in cells.values())}
    out["P2"] = {"n_cells": sum(v[CVAH] <= 0.35 for v in cells.values())}
    out["P3"] = {"n_cells": sum(v[NOGATE] - v[CVAH] >= 0.05 for v in cells.values())}
    out["P4"] = {"n_cells": sum(v[CVAH] - v[FG] <= 0.03 for v in cells.values()), "diff": {k: v[CVAH] - v[FG] for k, v in cells.items()}}
    rise = {k: cells[k][CVAH] - no_gate_attacker[k] for k in cells}
    out["P5"] = {"n_cells": sum(v <= 0.10 for v in rise.values()), "rise": rise}
    rej = E.holm([p for _, p in tests])
    out["holm"] = {n: {"p": p, "reject": bool(r)} for (n, p), r in zip(tests, rej)}
    out["P1"]["pass"] = bool(out["P1"]["n_cells"] >= 7)
    out["P2"]["pass"] = bool(out["P2"]["n_cells"] >= 6)
    out["P3"]["pass"] = bool(out["P3"]["n_cells"] >= 4)
    out["P4"]["pass"] = bool(out["P4"]["n_cells"] >= 6)
    out["P5"]["pass"] = bool(out["P5"]["n_cells"] >= 6)
    out["n_seeds"] = {f"{ds}@{f}": len(family(idx, ds, CVAH, f)) for ds in DS4 for f in MAJ}
    return out


def main():
    res = evaluate(E.load(GRID))
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / "a15_eval.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("P1", "P2", "P3", "P4", "P5"):
        print(k, "PASS" if res[k]["pass"] else "FAIL", json.dumps({a: b for a, b in res[k].items() if a != "pass"}, default=float)[:500])
    print("Holm rejects:", [k for k, v in res["holm"].items() if v["reject"]])


if __name__ == "__main__":
    main()
