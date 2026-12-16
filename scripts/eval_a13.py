"""Verdicts for Addendum 13 (docs/preregistration_extension.md): CVA-H (max_peel 0.8) against CVA-S, FLTrust and FedGreed on the a13_test grid
(test split, seeds 450-459); written and hashed before any of them was run. Failures are reported as computed.
Usage: python3 -I scripts/eval_a13.py -> results/tables/a13_eval.json and a printed report"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_a10 as E
import eval_a11 as E11

CVAS, CVAH, FL, FG = E11.CVAS, E11.CVAS + ",max_peel=0.8", E11.FL, E11.FG
DS4, MAJ, GRID = E11.DS4, E11.MAJ, ["a13_test"]


def evaluate(idx):
    out, tests, cells = {}, [], {}
    for ds in DS4:
        for f in MAJ:
            w = {d: E11.majority(idx, ds, d, f) for d in (CVAH, CVAS, FL, FG)}
            cells[f"{ds}@{f}"] = {d: E.mean(w[d]) for d in w}
            tests.append((f"G1 {ds}@{f} CVA-H<CVA-S", E.paired_less(w[CVAH], w[CVAS])))
            tests.append((f"G2 {ds}@{f} CVA-H<FLTrust", E.paired_less(w[CVAH], w[FL])))
    out["majority"] = cells
    out["G1"] = {"n_cells": sum(v[CVAH] < v[CVAS] for v in cells.values())}
    out["G2"] = {"n_cells": sum(v[CVAH] < v[FL] for v in cells.values())}
    out["G3"] = {"n_cells": sum(v[CVAH] - v[FG] <= 0.03 for v in cells.values()), "diff": {k: v[CVAH] - v[FG] for k, v in cells.items()}}
    f1 = {ds: {d: E.mean(E.metric(E.get(idx, ds, d), "f1")) for d in ("fedavg", FL, CVAS, CVAH, FG)} for ds in DS4}
    out["G4"] = {"detail": f1, "n_over_fedgreed": sum(f1[ds][CVAH] >= f1[ds][FG] + 0.03 for ds in DS4),
                 "n_near_fedavg": sum(f1[ds][CVAH] >= f1[ds]["fedavg"] - 0.03 for ds in DS4)}
    wc = {ds: {d: E.mean(E.worst_case(idx, ds, d)) for d in (CVAH, CVAS, FL, FG)} for ds in DS4}
    out["G5"] = {"detail": wc, "n_within": sum(wc[ds][CVAH] - wc[ds][CVAS] <= 0.03 for ds in DS4)}
    rej = E.holm([p for _, p in tests])
    out["holm"] = {n: {"p": p, "reject": bool(r)} for (n, p), r in zip(tests, rej)}
    out["G1"]["pass"] = bool(out["G1"]["n_cells"] >= 6)
    out["G2"]["pass"] = bool(out["G2"]["n_cells"] >= 7)
    out["G3"]["pass"] = bool(out["G3"]["n_cells"] >= 6)
    out["G4"]["pass"] = bool(out["G4"]["n_over_fedgreed"] >= 3 and out["G4"]["n_near_fedavg"] >= 3)
    out["G5"]["pass"] = bool(out["G5"]["n_within"] >= 3)
    out["n_seeds"] = {ds: len(E.get(idx, ds, CVAH)) for ds in DS4}
    return out


def main():
    res = evaluate(E.load(GRID))
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / "a13_eval.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("G1", "G2", "G3", "G4", "G5"):
        print(k, "PASS" if res[k]["pass"] else "FAIL", json.dumps({a: b for a, b in res[k].items() if a != "pass"}, default=float)[:500])
    print("Holm rejects:", [k for k, v in res["holm"].items() if v["reject"]])


if __name__ == "__main__":
    main()
