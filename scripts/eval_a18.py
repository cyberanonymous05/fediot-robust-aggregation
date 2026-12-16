"""Verdicts for Addendum 18 (docs/preregistration_extension.md): server_only against the rules of a17_test on seeds 490-499; written and hashed before its first run.
Failures are reported as computed. Usage: python3 -I scripts/eval_a18.py -> results/tables/a18_eval.json and a printed report"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_a10 as E
import eval_a17 as A

SO, GRID = "server_only", ["a17_test", "a18_test"]


def fam_f1(idx, ds, d, f):
    """per-seed minimum macro-F1 over the same attackers as eval_a17.family"""
    fam = [E.metric(E.get(idx, ds, d, "evade_adaptive", f, s_max=6.0, tier="any"), "f1"), E.metric(E.get(idx, ds, d, "evade_tailored", f, tier="any"), "f1"),
           E.metric(E.get(idx, ds, d, "evade_gate", f, tier="any"), "f1")]
    if d == A.CVAP:
        fam.append(E.metric(E.get(idx, ds, d, "evade_span", f, tier="any"), "f1"))
    seeds = set.intersection(*[set(x) for x in fam]) if all(fam) else set()
    return {s: min(x[s] for x in fam) for s in seeds}


def evaluate(idx):
    out, tests, cells, f1s = {}, [], {}, {}
    clean = {ds: E.get(idx, ds, SO) for ds in A.DS4}
    so_miss, so_f1 = {ds: E.metric(clean[ds], "miss") for ds in A.DS4}, {ds: E.metric(clean[ds], "f1") for ds in A.DS4}
    for ds in A.DS4:
        for f in A.MAJ:
            k = f"{ds}@{f}"
            w = {d: A.family(idx, ds, d, f) for d in A.RULES}
            cells[k] = {d: E.mean(w[d]) for d in w} | {SO: E.mean(so_miss[ds])}
            f1s[k] = {d: E.mean(fam_f1(idx, ds, d, f)) for d in A.RULES} | {SO: E.mean(so_f1[ds])}
            tests.append((f"S1 {k} CVA-P<server only", E.paired_less(w[A.CVAP], so_miss[ds])))
            tests.append((f"S2 {k} FedGreed<server only", E.paired_less(w[A.FG], so_miss[ds])))
    out["majority"], out["majority_f1"] = cells, f1s
    out["S1"] = {"n_cells": sum(v[A.CVAP] < v[SO] for v in cells.values())}
    out["S2"] = {"n_cells": sum(v[A.FG] < v[SO] for v in cells.values())}
    cf = {ds: {d: E.mean(E.metric(E.get(idx, ds, d), "f1")) for d in ("fedavg", A.CVAP, SO)} for ds in A.DS4}
    out["S3"] = {"detail": cf, "n_ok": sum(cf[ds][A.CVAP] >= cf[ds][SO] + 0.02 for ds in A.DS4)}
    out["S4"] = {"n_cells": sum(v[A.CVAP] >= v[SO] for v in f1s.values())}
    out["S1"]["pass"], out["S2"]["pass"] = bool(out["S1"]["n_cells"] >= 7), bool(out["S2"]["n_cells"] >= 7)
    out["S3"]["pass"], out["S4"]["pass"] = bool(out["S3"]["n_ok"] >= 3), bool(out["S4"]["n_cells"] >= 6)
    rej = E.holm([p for _, p in tests])
    out["holm"] = {n: {"p": p, "reject": bool(r)} for (n, p), r in zip(tests, rej)}
    out["server_only"] = {ds: {m: E.mean(E.metric(clean[ds], m)) for m in ("miss", "fpr", "f1")} for ds in A.DS4}
    out["check_attacker_changes_nothing"] = {ds: {s: abs(r["final"]["miss"] - clean[ds][s]["final"]["miss"]) for s, r in E.get(idx, ds, SO, "evade_tailored", 0.6, tier="any").items() if s in clean[ds]} for ds in A.DS4}
    wc = {ds: {d: E.mean(E.worst_case(idx, ds, d)) for d in A.RULES} | {SO: E.mean(so_miss[ds])} for ds in A.DS4}
    out["thirty_descriptive"] = wc
    out["n_seeds"] = {ds: len(clean[ds]) for ds in A.DS4}
    return out


def main():
    res = evaluate(E.load(GRID))
    (ROOT / "results" / "tables" / "a18_eval.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("S1", "S2", "S3", "S4"):
        print(k, "PASS" if res[k]["pass"] else "FAIL", json.dumps({a: b for a, b in res[k].items() if a != "pass"}, default=float)[:600])
    print("Holm rejects:", [k for k, v in res["holm"].items() if v["reject"]])
    print("check:", res["check_attacker_changes_nothing"], res["n_seeds"])


if __name__ == "__main__":
    main()
