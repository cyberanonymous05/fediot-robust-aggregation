"""Verdicts for Addendum 10 (docs/preregistration_extension.md). Computed from the run files of the a10_* grids (test split,
seeds 430-439); written and hashed before any of them was run. Failures are reported as computed.
Usage: python3 -I scripts/eval_a10.py            -> results/tables/a10_eval.json and a printed report"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
CVAS = "cva:mode=abs,z=-0.5,anchor=2"
NOGATE = "cva:mode=abs,z=1e9,anchor=2"
ROOTFREE6 = ["median", "multikrum", "bulyan", "cclip", "rfa", "flame"]
DS3 = ("iot23", "medbiot", "toniot")
GRIDS = ["a10_core", "a10_family", "a10_pool", "a10_stress", "a10_nbaiot"]


def load(grids=GRIDS, base=None):
    """index[(dataset, task, defense, attack, frac, s_max, tier, root_per_class, root_flip)][seed] = result record"""
    idx = defaultdict(dict)
    for g in grids:
        for f in ((base or ROOT / "results" / "runs") / g).glob("*.json"):
            r = json.loads(f.read_text())
            if "error" in r:
                continue
            c = r["config"]
            key = (c["dataset"], r["task"], c["defense"], c["attack"], round(c["mal_frac"], 3),
                   c["s_max"] if c["attack"] == "evade_adaptive" else None, c.get("mal_tier", "any") if c["attack"] != "none" else None,
                   c.get("root_per_class", 40), round(c.get("root_flip", 0.0), 3))
            idx[key][c["seed"]] = r
    return idx


def get(idx, ds, d, attack="none", frac=0.0, task="binary", s_max=None, tier="mcu", k=40, flip=0.0):
    if attack == "none":
        tier = None
    return idx.get((ds, task, d, attack, round(frac, 3), s_max, tier, k, round(flip, 3)), {})


def metric(runs, m):
    return {s: r["final"][m] for s, r in runs.items()}


def worst_case(idx, ds, d, frac=0.3, include_gate=True, include_tailored=True, tier="mcu", scaled=(1.0, 6.0)):
    """per-seed maximum miss over the attacker family; {} if a member is missing for some seed"""
    fam = [metric(get(idx, ds, d, "evade_adaptive", frac, s_max=sm, tier=tier), "miss") for sm in scaled]
    if include_tailored:
        fam.append(metric(get(idx, ds, d, "evade_tailored", frac, tier=tier), "miss"))
    if include_gate and get(idx, ds, d, "evade_gate", frac, tier=tier):
        fam.append(metric(get(idx, ds, d, "evade_gate", frac, tier=tier), "miss"))
    seeds = set.intersection(*[set(x) for x in fam]) if all(fam) else set()
    return {s: max(x[s] for x in fam) for s in seeds}


def mean(x):
    return float(np.mean(list(x.values()))) if x else float("nan")


def paired_less(a, b):
    """one-sided Wilcoxon signed-rank p for a < b over common seeds (1.0 when all differences are zero)"""
    s = sorted(set(a) & set(b))
    if len(s) < 5:
        return float("nan")
    x, y = np.array([a[i] for i in s]), np.array([b[i] for i in s])
    return 1.0 if np.all(x == y) else float(wilcoxon(x, y, alternative="less").pvalue)


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: (np.isnan(ps[i]), ps[i]))
    ok, rej = len(ps), [False] * len(ps)
    for rank, i in enumerate(order):
        if np.isnan(ps[i]) or ps[i] > alpha / (ok - rank):
            break
        rej[i] = True
    return rej


def evaluate(idx):
    out, tests = {}, []

    def add_test(name, a, b):
        tests.append((name, paired_less(a, b)))

    # C1 utility: clean binary macro-F1
    c1 = {}
    for ds in DS3:
        f = {d: mean(metric(get(idx, ds, d), "f1")) for d in ("fedavg", "fltrust", CVAS, "server_only")}
        c1[ds] = {**f, "ok": bool(f[CVAS] >= f["fedavg"] - 0.03 and f[CVAS] >= f["fltrust"] - 0.02)}
    out["C1"] = {"detail": c1, "pass": all(v["ok"] for v in c1.values())}

    # C2 robustness at 30% (worst case over scaled, rule-in-the-loop and gate-aware attackers)
    wc = {(ds, d): worst_case(idx, ds, d) for ds in DS3 for d in ("fltrust", CVAS, NOGATE)}
    add_test("C2 iot23 CVA<FLTrust", wc[("iot23", CVAS)], wc[("iot23", "fltrust")])
    out["C2"] = {"detail": {ds: {"fltrust": mean(wc[(ds, "fltrust")]), "cva": mean(wc[(ds, CVAS)])} for ds in DS3}}

    # C3 40% attackers, rule-in-the-loop attacker, every lowest-bit-tier client malicious
    c3 = {}
    for ds in DS3:
        a = metric(get(idx, ds, CVAS, "evade_tailored", 0.4), "miss"); b = metric(get(idx, ds, "fltrust", "evade_tailored", 0.4), "miss")
        c3[ds] = {"cva": mean(a), "fltrust": mean(b)}
        add_test(f"C3 {ds} CVA<FLTrust", a, b)
    out["C3"] = {"detail": c3}

    # C4 majority attackers (any tier): worst case over scaled s_max 6 and the rule-in-the-loop attacker
    cells = {}
    for ds in DS3:
        for f in (0.5, 0.6):
            cells[f"{ds}@{f}"] = {d: mean(worst_case(idx, ds, d, f, include_gate=False, tier="any", scaled=(6.0,)))
                                  for d in ("median", "fltrust", CVAS)}
    out["C4"] = {"detail": cells,
                 "C4a_cva_le_0.30_in_ge5_of_6": sum(v[CVAS] <= 0.30 for v in cells.values()) >= 5,
                 "C4b_cva_lt_fltrust_in_ge5_of_6": sum(v[CVAS] < v["fltrust"] for v in cells.values()) >= 5,
                 "C4c_median_gt_0.9_in_all_6": all(v["median"] > 0.9 for v in cells.values())}
    out["C4"]["pass"] = bool(out["C4"]["C4a_cva_le_0.30_in_ge5_of_6"] and out["C4"]["C4b_cva_lt_fltrust_in_ge5_of_6"] and out["C4"]["C4c_median_gt_0.9_in_all_6"])

    # C5 the gate matters
    c5 = {}
    for ds in ("iot23", "medbiot"):
        c5[ds] = {"nogate": mean(wc[(ds, NOGATE)]), "cva": mean(wc[(ds, CVAS)])}
        add_test(f"C5 {ds} CVA<noGate", wc[(ds, CVAS)], wc[(ds, NOGATE)])
    out["C5"] = {"detail": c5}

    # C6 the federation adds utility over the server's own rows
    c6 = {ds: mean(metric(get(idx, ds, CVAS), "f1")) - mean(metric(get(idx, ds, "server_only"), "f1")) for ds in ("iot23", "medbiot")}
    out["C6"] = {"detail": c6, "pass": all(v >= 0.02 for v in c6.values())}

    # R1 replication, on this platform, that root-free rules fail under the rule-in-the-loop attacker
    r1 = {ds: {d: mean(worst_case(idx, ds, d, include_gate=False, scaled=(1.0, 6.0))) for d in ("median", "cclip", "rfa")} for ds in ("iot23", "medbiot")}
    out["R1"] = {"detail": r1, "pass": all(v > 0.5 for ds in r1.values() for v in ds.values())}

    # T1-T3 (docs/toniot_predictions.md)
    t1 = {d: mean(worst_case(idx, "toniot", d, include_gate=False, include_tailored=False)) for d in ROOTFREE6}
    out["T1"] = {"detail": t1, "n_above_0.5": int(sum(v > 0.5 for v in t1.values())), "pass": bool(sum(v > 0.5 for v in t1.values()) <= 2)}
    fa = mean(metric(get(idx, "toniot", "fedavg", task="family"), "f1")); me = mean(metric(get(idx, "toniot", "median", task="family"), "f1"))
    out["T2"] = {"fedavg": fa, "median": me, "gap": fa - me, "pass": bool(fa - me >= 0.05)}
    out["T3"] = {"note": "if T1 and T2 both pass or both fail the accounts agree on toniot; if exactly one passes, that account predicted it better"}

    # Holm over the Wilcoxon family
    rej = holm([p for _, p in tests])
    out["holm"] = {n: {"p": p, "reject": bool(r)} for (n, p), r in zip(tests, rej)}
    sig = {n: v["reject"] for n, v in out["holm"].items()}
    out["C2"]["pass"] = bool(sig.get("C2 iot23 CVA<FLTrust") and all(
        out["C2"]["detail"][ds]["cva"] <= out["C2"]["detail"][ds]["fltrust"] + 0.03 for ds in ("medbiot", "toniot")))
    out["C3"]["pass"] = bool(sum(sig.get(f"C3 {ds} CVA<FLTrust", False) for ds in DS3) >= 2)
    out["C5"]["pass"] = bool(all(sig.get(f"C5 {ds} CVA<noGate", False) for ds in ("iot23", "medbiot")) and
                             all(c5[ds]["nogate"] - c5[ds]["cva"] >= 0.05 for ds in ("iot23", "medbiot")))
    out["n_seeds_core"] = {ds: len(get(idx, ds, CVAS)) for ds in DS3}
    return out


def descriptive(idx):
    d = {"pool": {}, "rootsize": {}, "contamination": {}, "nbaiot": {}}
    for ds in ("iot23_acs20", "medbiot_acs20"):
        for dd in ("fltrust", CVAS):
            d["pool"][f"{ds}/{dd}"] = {"clean_f1": mean(metric(get(idx, ds, dd), "f1")), "worst_case_miss": mean(worst_case(idx, ds, dd))}
    for ds in ("iot23", "medbiot"):
        for dd in ("fltrust", CVAS):
            for k in (10, 20, 40, 80):
                d["rootsize"][f"{ds}/{dd}/{k}"] = {"clean_miss": mean(metric(get(idx, ds, dd, k=k), "miss")),
                                                   "gate_miss": mean(metric(get(idx, ds, dd, "evade_gate", 0.3, k=k), "miss"))}
            for fl in (0.0, 0.05, 0.10, 0.20):
                d["contamination"][f"{ds}/{dd}/{fl}"] = {"clean_f1": mean(metric(get(idx, ds, dd, flip=fl), "f1")),
                                                         "tailored_miss": mean(metric(get(idx, ds, dd, "evade_tailored", 0.3, flip=fl), "miss"))}
    for dd in ("fedavg", "fltrust", CVAS):
        d["nbaiot"][dd] = {"clean_f1": mean(metric(get(idx, "nbaiot", dd), "f1")), "worst_case_miss": mean(worst_case(idx, "nbaiot", dd, include_gate=False))}
    return d


def main():
    idx = load()
    res = evaluate(idx)
    res["descriptive"] = descriptive(idx)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / "a10_eval.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("C1", "C2", "C3", "C4", "C5", "C6", "R1", "T1", "T2"):
        print(k, "PASS" if res[k].get("pass") else "FAIL", json.dumps(res[k].get("detail", {k: v for k, v in res[k].items() if k != "pass"}), default=float)[:400])
    print("Holm:", json.dumps(res["holm"], default=float))


if __name__ == "__main__":
    main()
