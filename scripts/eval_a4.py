"""Mechanical verdicts for the Addendum-4 hypotheses (docs/preregistration_extension.md, Addendum 4).
Written before any Addendum-4 test grid was opened. Grids that are missing or incomplete are reported as pending.
Writes results/tables/hypotheses_a4.json and the descriptive tables a4_*.csv.
Usage: python3 -I scripts/eval_a4.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from fedq.analysis import holm
from fedq.fl import assign_tiers, stream
import run_a4 as A

T = ROOT / "results" / "tables"
R6 = A.ROOTFREE6
ALL19 = A.BASE + A.NEW
ROOTFREE18 = [d for d in ALL19 if d != "fltrust"]
EXPECTED = {g: len(f()) for g, f in A.GRIDS.items() if g != "val_acs"}


def load(grid):
    rows, bad = [], 0
    for p in (ROOT / "results" / "runs" / grid).glob("*.json"):
        r = json.loads(p.read_text())
        if "error" in r:
            bad += 1
            continue
        c, f = r["config"], r["final"]
        rows.append(dict(dataset=c["dataset"], task=r["task"], bits=r["bits_setting"], defense=c["defense"], attack=c["attack"],
                         frac=c["mal_frac"], seed=c["seed"], s_max=c["s_max"], f_frac=c.get("f_frac", 0.2), f1=f["f1"], miss=f["miss"],
                         asr=f.get("asr", np.nan), br=f.get("benign_rate_by_class", {}), n_clients=None,
                         fld_phases=r.get("fld_phases"), fld_rm_mal=r.get("fld_removed_mal"), fld_rm_hon=r.get("fld_removed_honest"),
                         malicious=(r.get("fld") or {}).get("malicious"), tier_mix=tuple(c["tier_mix"])))
    df = pd.DataFrame(rows)
    df.attrs["failed"] = bad
    return df


def status(grid):
    n = len(list((ROOT / "results" / "runs" / grid).glob("*.json")))
    return n >= EXPECTED[grid], n


def worst(df, fam, key="miss"):
    """Per (dataset, defense, seed): max over the attacker family; then mean over seeds -> Series[(dataset, defense)]."""
    d = df[(df.frac == 0.3) & (df.task == "binary") & (df.bits == "mixed")]
    parts = []
    if "adaptive" in fam:
        parts.append(d[(d.attack == "evade_adaptive") & d.s_max.isin([1.0, 6.0])])
    if "tailored" in fam:
        parts.append(d[d.attack == "evade_tailored"])
    d = pd.concat(parts)
    return d.groupby(["dataset", "defense", "seed"])[key].max().groupby(["dataset", "defense"]).mean()


def worst_class(df, k, fam=("adaptive",)):
    d = df[(df.frac == 0.3) & (df.task == "binary") & (df.attack == "evade_adaptive")].copy()
    d["v"] = d.br.map(lambda b: b.get(str(k), b.get(k, np.nan)))
    return d.groupby(["dataset", "defense", "seed"]).v.max().groupby(["dataset", "defense"]).mean()


def precision_contrasts(df, rules):
    cells = []
    d = df[df.defense.isin(rules)]
    for (ds, task, rule, atk), g in d.groupby(["dataset", "task", "defense", "attack"]):
        piv = g.pivot_table(index="seed", columns="bits", values="f1")
        for b in ("mixed", "mixed2"):
            if b in piv and "uniform8" in piv:
                x = (piv[b] - piv["uniform8"]).dropna().to_numpy()
                p = wilcoxon(x).pvalue if len(x) >= 5 and np.any(x != 0) else 1.0
                cells.append(dict(dataset=ds, task=task, defense=rule, attack=atk, contrast=f"{b}-uniform8", mean=float(x.mean()), n=len(x), p=float(p)))
    c = pd.DataFrame(cells)
    c["p_holm"] = holm(c.p.to_numpy()) if len(c) else []
    return c


out = {}

# ---------------- coverage mechanism: MedBIoT (K1-K3, S8)
ok, n = status("a4_medbiot")
if ok:
    m = load("a4_medbiot")
    w = worst(m, ("adaptive",))
    k1 = {d: float(w.get(("medbiot", d), np.nan)) for d in R6}
    out["K1"] = {"miss": k1, "n_above_0.5": int(sum(v > 0.5 for v in k1.values())), "verdict": "PASS" if sum(v > 0.5 for v in k1.values()) >= 4 else "FAIL"}
    k2 = {ds: {d: float(w.get((ds, d), np.nan)) for d in R6} for ds in ("medbiot_mix10", "medbiot_mix25", "medbiot_mix50", "medbiot_iid")}
    n_above = {ds: int(sum(v > 0.5 for v in r.values())) for ds, r in k2.items()}
    out["K2"] = {"miss": k2, "n_above_0.5": n_above, "medbiot_mix5": {d: float(w.get(("medbiot_mix5", d), np.nan)) for d in R6},
                 "verdict": "PASS" if all(v <= 1 for v in n_above.values()) else "FAIL"}
    c = m[(m.attack == "none") & (m.task == "family") & (m.bits == "mixed")].groupby(["dataset", "defense"]).f1.mean()
    gaps = {ds: {d: float(c[(ds, d)] - c[(ds, "fedavg")]) for d in ("median", "bulyan")} for ds in ("medbiot", "medbiot_iid")}
    ok3 = all(gaps["medbiot"][d] <= -0.05 for d in gaps["medbiot"]) and all(abs(gaps["medbiot_iid"][d]) <= 0.02 for d in gaps["medbiot_iid"])
    out["K3"] = {"gap_vs_fedavg": gaps, "verdict": "PASS" if ok3 else "FAIL"}
    pc = precision_contrasts(m[(m.dataset == "medbiot") & m.attack.isin(A.rg.ATTACKS)], A.BASE)   # main grid only (S8)
    pc.to_csv(T / "a4_medbiot_precision_contrasts.csv", index=False)
    out["S8"] = {"contrasts": len(pc), "significant": int((pc.p_holm < 0.05).sum()), "min_p_holm": float(pc.p_holm.min()),
                 "verdict": "PASS" if (pc.p_holm >= 0.05).all() else "FAIL"}
    allm = pd.concat([worst(m, ("adaptive",)).rename("miss")]).reset_index()
    allm.to_csv(T / "a4_medbiot_evade_worst.csv", index=False)
else:
    out["K1"] = out["K2"] = out["K3"] = out["S8"] = {"verdict": f"pending ({n}/{EXPECTED['a4_medbiot']})"}

# ---------------- intervention (K4, K5)
ok, n = status("a4_coverage")
if ok:
    cv = load("a4_coverage")
    res4, res5, n4 = {}, {}, 0
    clean = cv[(cv.attack == "none") & (cv.task == "binary")].copy()
    for k in (1, 3, 4):
        tgt = f"ciciot_cov{k}"
        wk = worst_class(cv, k)
        rise = {d: float(wk[(tgt, d)] - wk[("ciciot", d)]) for d in R6}
        others = [j for j in range(1, 8) if j != k]
        oth = {d: float(np.nanmean([worst_class(cv, j)[(tgt, d)] - worst_class(cv, j)[("ciciot", d)] for j in others])) for d in R6}
        hit = [d for d in R6 if rise[d] >= 0.2 and oth[d] < 0.1]
        res4[k] = {"rise_target": rise, "rise_others": oth, "rules_ok": hit, "ok": len(hit) >= 4}
        n4 += len(hit) >= 4
        clean["v"] = clean.br.map(lambda b, k=k: b.get(str(k), b.get(k, np.nan)))
        cb = clean.groupby(["dataset", "defense"]).v.mean()
        res5[k] = {d: float(cb[(tgt, d)] - cb[("ciciot", d)]) for d in ("median", "fedavg")}
    out["K4"] = {"targets": res4, "n_targets_ok": n4, "verdict": "PASS" if n4 >= 2 else "FAIL"}
    ok5 = sum(r["median"] >= 0.05 for r in res5.values()) >= 2 and all(r["fedavg"] < 0.05 for r in res5.values())
    out["K5"] = {"rise_clean_benign_rate": res5, "verdict": "PASS" if ok5 else "FAIL"}
else:
    out["K4"] = out["K5"] = {"verdict": f"pending ({n}/{EXPECTED['a4_coverage']})"}

# ---------------- attacks (A1-A3)
ok, n = status("a4_attacks")
if ok:
    at = load("a4_attacks")
    wo, wf = worst(at, ("adaptive",)), worst(at, ("adaptive", "tailored"))
    tl = at[(at.attack == "evade_tailored") & (at.frac == 0.3)].groupby(["dataset", "defense"]).miss.mean()
    cells = [(ds, d) for ds in A.DS4 for d in ALL19]
    sat = [c for c in cells if tl[c] >= wo[c] - 0.05]
    out["A1"] = {"cells": len(cells), "satisfied": len(sat), "share": len(sat) / len(cells),
                 "weaker_cells": [list(c) for c in cells if c not in sat], "verdict": "PASS" if len(sat) >= 0.8 * len(cells) else "FAIL"}
    a2 = {ds: {d: float(wf[(ds, d)]) for d in ROOTFREE18} for ds in ("iot23", "medbiot")}
    cnt = {ds: int(sum(v > 0.5 for v in r.values())) for ds, r in a2.items()}
    out["A2"] = {"miss": a2, "n_above_0.5": cnt, "verdict": "PASS" if all(v >= 17 for v in cnt.values()) else "FAIL"}
    a3 = {ds: float(wf[(ds, "fltrust")]) for ds in A.DS4}
    out["A3"] = {"fltrust_miss": a3, "verdict": "PASS" if all(v < 0.3 for v in a3.values()) else "FAIL"}
    pd.DataFrame({"worst_orig": wo, "worst_full": wf, "tailored": tl}).reset_index().to_csv(T / "a4_attacks_evasion.csv", index=False)
    base = at[(at.frac == 0.2)].groupby(["dataset", "defense", "attack"]).f1.mean().unstack("attack")
    base.to_csv(T / "a4_attacks_untargeted_f1.csv")
else:
    out["A1"] = out["A2"] = out["A3"] = {"verdict": f"pending ({n}/{EXPECTED['a4_attacks']})"}

# ---------------- FLDetector (D1, D2)
ok, n = status("a4_fld")
if ok:
    fd = load("a4_fld")
    fl = fd[fd.defense.isin(["fldetector", "fldetector_na"])].copy()

    ncl = {ds: int(np.load(ROOT / "data" / "processed" / f"{ds}.npz")["n_clients"]) for ds in A.DS4}
    recs = []
    for _, r in fl.iterrows():
        tiers = assign_tiers(ncl[r.dataset], r.tier_mix, stream(r.seed, 1))
        flagged = set().union(*[set(p["flagged"]) for p in r.fld_phases]) if r.fld_phases else set()
        mal = set(r.malicious or [])
        honest = [i for i in range(ncl[r.dataset]) if i not in mal]
        low = [i for i in honest if tiers[i] == "mcu"]
        recs.append(dict(dataset=r.dataset, defense=r.defense, bits=r.bits, attack=r.attack, seed=r.seed,
                         honest_removed=len(flagged & set(honest)) / max(1, len(honest)),
                         lowbit_honest_removed=len(flagged & set(low)) / max(1, len(low)),
                         mal_removed=(len(flagged & mal) / len(mal)) if mal else np.nan, f1=r.f1, miss=r.miss, asr=r.asr))
    fr = pd.DataFrame(recs)
    fr.to_csv(T / "a4_fld_detection.csv", index=False)
    g = fr.groupby(["defense", "bits", "attack", "dataset"]).mean(numeric_only=True)
    d1_low = {ds: float(g.loc[("fldetector", "mixed", "none", ds), "lowbit_honest_removed"]) for ds in A.DS4}
    d1_u8 = {ds: float(g.loc[("fldetector", "uniform8", "none", ds), "honest_removed"]) for ds in A.DS4}
    ok1 = sum(v >= 0.3 for v in d1_low.values()) >= 2 and all(v <= 0.10 for v in d1_u8.values())
    out["D1"] = {"mixed_lowbit_honest_removed": d1_low, "uniform8_honest_removed": d1_u8, "verdict": "PASS" if ok1 else "FAIL"}
    d2_h = {ds: float(g.loc[("fldetector_na", "mixed", "none", ds), "honest_removed"]) for ds in A.DS4}
    d2_m = {ds: float(g.loc[("fldetector_na", "mixed", "sign_flip", ds), "mal_removed"]) for ds in A.DS4}
    ok2 = all(v <= 0.10 for v in d2_h.values()) and sum(v >= 0.8 for v in d2_m.values()) >= 3
    out["D2"] = {"no_attack_honest_removed": d2_h, "sign_flip_mal_removed": d2_m, "verdict": "PASS" if ok2 else "FAIL"}
    fd.groupby(["dataset", "bits", "attack", "defense"])[["f1", "miss", "asr"]].mean().to_csv(T / "a4_fld_metrics.csv")
else:
    out["D1"] = out["D2"] = {"verdict": f"pending ({n}/{EXPECTED['a4_fld']})"}

# ---------------- precision for the new rules (D3)
ok, n = status("a4_defenses")
if ok:
    df_ = load("a4_defenses")
    pc = precision_contrasts(df_, A.NEW)
    pc.to_csv(T / "a4_new_rules_precision_contrasts.csv", index=False)
    out["D3"] = {"contrasts": len(pc), "significant": int((pc.p_holm < 0.05).sum()), "min_p_holm": float(pc.p_holm.min()),
                 "significant_cells": pc[pc.p_holm < 0.05].to_dict("records"), "verdict": "PASS" if (pc.p_holm >= 0.05).all() else "FAIL"}
    df_[df_.bits == "mixed"].groupby(["dataset", "task", "defense", "attack"]).f1.mean().unstack("attack").to_csv(T / "a4_new_rules_f1.csv")
else:
    out["D3"] = {"verdict": f"pending ({n}/{EXPECTED['a4_defenses']})"}

# ---------------- oracle f (D4)
ok, n = status("a4_oracle")
if ok:
    orc = load("a4_oracle")
    wf = worst(orc, ("adaptive", "tailored"))
    rules = ["multikrum", "trimmed_mean", "dnc", "nnm_tm"]
    het = {ds: {d: float(wf[(ds, d)]) for d in rules} for ds in ("iot23", "medbiot")}
    hom = {ds: float(wf[(ds, "trimmed_mean")]) for ds in ("nbaiot", "ciciot")}
    ok4 = all(sum(v > 0.5 for v in r.values()) >= 3 for r in het.values()) and all(v < 0.3 for v in hom.values())
    out["D4"] = {"heterogeneous": het, "trimmed_mean_majority_coverage": hom, "verdict": "PASS" if ok4 else "FAIL"}
else:
    out["D4"] = {"verdict": f"pending ({n}/{EXPECTED['a4_oracle']})"}

# ---------------- attack-class sharing (S5-S7)
ok, n = status("a4_acs")
if ok:
    ac = load("a4_acs")
    for tag, fam in (("S5a", ("adaptive",)), ("S5b", ("adaptive", "tailored"))):
        w = worst(ac, fam)
        sh = {ds: {d: float(w[(ds + "_acs20", d)]) for d in R6} for ds in ("iot23", "medbiot")}
        un = {ds: {d: float(w[(ds, d)]) for d in R6} for ds in ("iot23", "medbiot")}
        okS = all(sum(v < 0.3 for v in sh[ds].values()) >= 4 and sum(v > 0.5 for v in un[ds].values()) >= 4 for ds in sh)
        out[tag] = {"shared": sh, "unshared": un, "verdict": "PASS" if okS else "FAIL"}
    cl = ac[(ac.attack == "none")].groupby(["dataset", "task", "defense"]).f1.mean()
    s6 = {}
    okg = True
    for ds, task in (("iot23", "behavior"), ("medbiot", "family")):
        for d in ("median", "bulyan", "multikrum", "rfa", "trimmed_mean"):
            g0 = float(cl[(ds, task, d)] - cl[(ds, task, "fedavg")]); g1 = float(cl[(ds + "_acs20", task, d)] - cl[(ds + "_acs20", task, "fedavg")])
            s6[f"{ds}/{d}"] = {"gap": g0, "gap_acs": g1}
            if g0 <= -0.03 and not g1 >= 0.5 * g0:
                okg = False
    fed = {f"{ds}/{task}": float(cl[(ds + "_acs20", task, "fedavg")] - cl[(ds, task, "fedavg")])
           for ds in A.DS4 for task in ("binary", A.MULTI[ds])}
    out["S6"] = {"gaps": s6, "fedavg_change": fed, "verdict": "PASS" if okg and all(v > -0.01 for v in fed.values()) else "FAIL"}
    bd = ac[(ac.attack == "backdoor_mr")].groupby(["dataset", "defense"]).asr.mean()
    s7 = {f"{ds}/{d}": float(bd[(ds, d)]) for ds in ("iot23_acs20", "medbiot_acs20") for d in ("fedavg", "median", "trimmed_mean", "rfa")}
    out["S7"] = {"asr": s7, "verdict": "PASS" if all(v >= 0.9 for v in s7.values()) else "FAIL"}
    pd.DataFrame({"orig": worst(ac, ("adaptive",)), "full": worst(ac, ("adaptive", "tailored"))}).reset_index().to_csv(T / "a4_acs_evasion.csv", index=False)
    cl.unstack("defense").to_csv(T / "a4_acs_clean_f1.csv")
else:
    out["S5a"] = out["S5b"] = out["S6"] = out["S7"] = {"verdict": f"pending ({n}/{EXPECTED['a4_acs']})"}

(T / "hypotheses_a4.json").write_text(json.dumps(out, indent=1, default=float))
for k, v in out.items():
    print(k, v["verdict"])
