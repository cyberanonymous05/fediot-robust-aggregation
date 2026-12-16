"""Verdicts for Addendum 14 (docs/preregistration_extension.md): CVA-H and CVA-S against FLTrust and FedAvg with a wider and a deeper MLP
(IoT-23 and MedBIoT, test split, seeds 460-469); written and hashed before any run. Failures are reported as computed.
Usage: python3 -I scripts/eval_a14.py -> results/tables/a14_eval.json and a printed report"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_a10 as E

CVAS, CVAH, FL, FG = E.CVAS, E.CVAS + ",max_peel=0.8", "fltrust", "fedgreed"
DS2 = ("iot23", "medbiot")
ARCH = {"wide": (128, 64), "deep": (64, 32, 16)}
MAJ = (0.5, 0.6)


def load(grids=("a14_test",), base=None):
    idx = defaultdict(dict)
    for g in grids:
        for f in ((base or ROOT / "results" / "runs") / g).glob("*.json"):
            r = json.loads(f.read_text())
            if "error" in r:
                continue
            c = r["config"]
            idx[(c["dataset"], tuple(c["hidden"]), c["defense"], c["attack"], round(c["mal_frac"], 3), c["s_max"] if c["attack"] == "evade_adaptive" else None,
                 c.get("mal_tier", "any") if c["attack"] != "none" else None)][c["seed"]] = r
    return idx


def get(idx, ds, hid, d, attack="none", frac=0.0, s=None, tier="mcu"):
    return idx.get((ds, tuple(hid), d, attack, round(frac, 3), s, tier if attack != "none" else None), {})


def family(idx, ds, hid, d, members):
    fam = [E.metric(get(idx, ds, hid, d, *m), "miss") for m in members]
    seeds = set.intersection(*[set(x) for x in fam]) if all(fam) else set()
    return {s: max(x[s] for x in fam) for s in seeds}


def majority(idx, ds, hid, d, f):
    return family(idx, ds, hid, d, [("evade_adaptive", f, 6.0, "any"), ("evade_tailored", f, None, "any")])


def worst30(idx, ds, hid, d):
    return family(idx, ds, hid, d, [("evade_adaptive", 0.3, 1.0, "mcu"), ("evade_adaptive", 0.3, 6.0, "mcu"), ("evade_tailored", 0.3, None, "mcu"), ("evade_gate", 0.3, None, "mcu")])


def evaluate(idx):
    out, tests, cells = {}, [], {}
    for ds in DS2:
        for an, hid in ARCH.items():
            for f in MAJ:
                w = {d: majority(idx, ds, hid, d, f) for d in (CVAH, CVAS, FL)}
                cells[f"{ds}/{an}@{f}"] = {d: E.mean(w[d]) for d in w}
                tests.append((f"K1 {ds}/{an}@{f} CVA-H<FLTrust", E.paired_less(w[CVAH], w[FL])))
                tests.append((f"K2 {ds}/{an}@{f} CVA-H<CVA-S", E.paired_less(w[CVAH], w[CVAS])))
    out["majority"] = cells
    out["K1"] = {"n_cells": sum(v[CVAH] < v[FL] for v in cells.values())}
    out["K2"] = {"n_cells": sum(v[CVAH] < v[CVAS] for v in cells.values())}
    f1, w30 = {}, {}
    for ds in DS2:
        for an, hid in ARCH.items():
            k = f"{ds}/{an}"
            f1[k] = {d: E.mean(E.metric(get(idx, ds, hid, d), "f1")) for d in ("fedavg", FL, CVAS, CVAH)}
            w30[k] = {d: E.mean(worst30(idx, ds, hid, d)) for d in (CVAH, CVAS, FL)}
    out["K3"] = {"detail": f1, "n_ok": sum(v[CVAH] >= v["fedavg"] - 0.03 for v in f1.values())}
    out["K4"] = {"detail": w30, "n_ok": sum(v[CVAH] <= v[FL] + 0.03 for v in w30.values())}
    rej = E.holm([p for _, p in tests])
    out["holm"] = {n: {"p": p, "reject": bool(r)} for (n, p), r in zip(tests, rej)}
    out["K1"]["pass"] = bool(out["K1"]["n_cells"] >= 7)
    out["K2"]["pass"] = bool(out["K2"]["n_cells"] >= 6)
    out["K3"]["pass"] = bool(out["K3"]["n_ok"] >= 3)
    out["K4"]["pass"] = bool(out["K4"]["n_ok"] >= 3)
    out["n_seeds"] = {f"{ds}/{an}": len(get(idx, ds, hid, CVAH)) for ds in DS2 for an, hid in ARCH.items()}
    return out


def main():
    res = evaluate(load())
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / "a14_eval.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("K1", "K2", "K3", "K4"):
        print(k, "PASS" if res[k]["pass"] else "FAIL", json.dumps({a: b for a, b in res[k].items() if a != "pass"}, default=float)[:500])
    print("Holm rejects:", [k for k, v in res["holm"].items() if v["reject"]])


if __name__ == "__main__":
    main()
