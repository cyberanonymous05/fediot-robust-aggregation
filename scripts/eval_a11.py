"""Verdicts for Addendum 11 part B (docs/preregistration_extension.md). Computed from the run files of the a11_test grid (test split,
seeds 440-449); written and hashed before any of them was run. Failures are reported as computed.
Usage: python3 -I scripts/eval_a11.py   -> results/tables/a11_eval.json and a printed report"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_a10 as E

CVAS, FG, FL = E.CVAS, "fedgreed", "fltrust"
DS4 = ("iot23", "medbiot", "toniot", "ciciot")
GRID = ["a11_test"]
MAJ = (0.5, 0.6)


def majority(idx, ds, d, f):
    return E.worst_case(idx, ds, d, f, include_gate=False, tier="any", scaled=(6.0,))


def evaluate(idx):
    out, tests = {}, []

    def add(name, a, b):
        tests.append((name, E.paired_less(a, b)))

    # E1 40% attackers, rule-in-the-loop attacker, every lowest-bit-tier client malicious: CVA-S vs FLTrust
    e1 = {}
    for ds in DS4:
        a = E.metric(E.get(idx, ds, CVAS, "evade_tailored", 0.4), "miss"); b = E.metric(E.get(idx, ds, FL, "evade_tailored", 0.4), "miss")
        e1[ds] = {"cva": E.mean(a), "fltrust": E.mean(b)}
        add(f"E1 {ds} CVA<FLTrust@40", a, b)
    out["E1"] = {"detail": e1}

    # E2 / E3 malicious majority (any tier): CVA-S vs FLTrust and vs FedGreed, worst case over scaled s_max 6 and the rule-in-the-loop attacker
    cells = {}
    for ds in DS4:
        for f in MAJ:
            w = {d: majority(idx, ds, d, f) for d in (CVAS, FL, FG)}
            cells[f"{ds}@{f}"] = {d: E.mean(w[d]) for d in w}
            add(f"E2 {ds}@{f} CVA<FLTrust", w[CVAS], w[FL])
            add(f"E3 {ds}@{f} CVA<FedGreed", w[CVAS], w[FG])
    out["E2"] = {"detail": cells, "n_cells_cva_lt_fltrust": sum(v[CVAS] < v[FL] for v in cells.values())}
    out["E3"] = {"n_cells_cva_lt_fedgreed": sum(v[CVAS] < v[FG] for v in cells.values())}

    # E4 30% attackers, worst case over scaled (s_max 1, 6), rule-in-the-loop and gate-aware: CVA-S vs FedGreed, and non-inferiority to FLTrust
    wc = {(ds, d): E.worst_case(idx, ds, d) for ds in DS4 for d in (CVAS, FL, FG)}
    out["E4"] = {"detail": {ds: {d: E.mean(wc[(ds, d)]) for d in (CVAS, FL, FG)} for ds in DS4}}
    for ds in DS4:
        add(f"E4 {ds} CVA<FedGreed@30", wc[(ds, CVAS)], wc[(ds, FG)])
    out["E5"] = {"detail": {ds: out["E4"]["detail"][ds][CVAS] - out["E4"]["detail"][ds][FL] for ds in DS4}}

    # E6 clean utility
    f1 = {ds: {d: E.mean(E.metric(E.get(idx, ds, d), "f1")) for d in ("fedavg", FL, CVAS, FG, "server_only")} for ds in DS4}
    out["E6"] = {"detail": f1}

    rej = E.holm([p for _, p in tests])
    out["holm"] = {n: {"p": p, "reject": bool(r)} for (n, p), r in zip(tests, rej)}
    sig = {n: v["reject"] for n, v in out["holm"].items()}
    out["E1"]["pass"] = bool(sum(v["cva"] < v["fltrust"] for v in e1.values()) >= 3 and sum(sig.get(f"E1 {ds} CVA<FLTrust@40", False) for ds in DS4) >= 2)
    out["E2"]["pass"] = bool(out["E2"]["n_cells_cva_lt_fltrust"] >= 6)
    out["E3"]["pass"] = bool(out["E3"]["n_cells_cva_lt_fedgreed"] >= 6)
    out["E4"]["pass"] = bool(sum(out["E4"]["detail"][ds][CVAS] < out["E4"]["detail"][ds][FG] for ds in DS4) >= 3)
    out["E5"]["pass"] = bool(sum(v <= 0.03 for v in out["E5"]["detail"].values()) >= 3)
    out["E6"]["pass"] = bool(sum(f1[ds][CVAS] >= f1[ds]["fedavg"] - 0.03 for ds in DS4) >= 3 and all(f1[ds][CVAS] >= f1[ds][FG] - 0.02 for ds in DS4))
    out["n_seeds"] = {ds: len(E.get(idx, ds, CVAS)) for ds in DS4}
    return out


def main():
    idx = E.load(GRID)
    res = evaluate(idx)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / "a11_eval.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("E1", "E2", "E3", "E4", "E5", "E6"):
        print(k, "PASS" if res[k].get("pass") else "FAIL", json.dumps(res[k].get("detail", {kk: v for kk, v in res[k].items() if kk != "pass"}), default=float)[:500])
    print("Holm:", json.dumps(res["holm"], default=float))


if __name__ == "__main__":
    main()
