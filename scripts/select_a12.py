"""Applies the selection rule of Addendum 12 part A to dev_round3 (validation split, seeds 110-114). Usage: python3 -I scripts/select_a12.py
Rule: a candidate wins if (1) clean F1 within 0.03 of FedAvg on each of the four datasets; (2) mean majority worst-case miss over the four datasets
lower than CVA-S's by >= 0.03; (3) mean 30% worst-case miss not higher than CVA-S's by more than 0.01; (4) mean clean F1 not lower than CVA-S's by more than 0.01.
If both candidates qualify, the lower majority mean wins; otherwise CVA-S is kept."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import select_a11 as S11

DS4 = ("iot23", "medbiot", "toniot", "ciciot")
CVAS = S11.CVAS
CANDS = [CVAS + ",max_peel=0.8", CVAS + ",max_peel=1.0"]


def majority(idx, ds, d):
    out = []
    for f in (0.5, 0.6):
        fam = [S11.g(idx, ds, d, "evade_adaptive", f, 6.0, "any"), S11.g(idx, ds, d, "evade_tailored", f, None, "any")]
        if not all(fam):
            return {}
        seeds = set.intersection(*[set(x) for x in fam])
        out.append({s: max(x[s]["miss"] for x in fam) for s in seeds})
    seeds = set(out[0]) & set(out[1])
    return {s: np.mean([o[s] for o in out]) for s in seeds}


def stats(idx, d):
    f1 = {ds: S11.mean({s: r["f1"] for s, r in S11.g(idx, ds, d).items()}) for ds in DS4}
    maj = {ds: S11.mean(majority(idx, ds, d)) for ds in DS4}
    w30 = {ds: S11.mean(S11.worst30(idx, ds, d)) for ds in DS4}
    return {"f1": f1, "maj": maj, "w30": w30, "f1_mean": S11.mean(f1.values()), "maj_mean": S11.mean(maj.values()), "w30_mean": S11.mean(w30.values())}


def main():
    idx = S11.load("dev_round3")
    fed = {ds: S11.mean({s: r["f1"] for s, r in S11.g(idx, ds, "fedavg").items()}) for ds in DS4}
    rows = {d: stats(idx, d) for d in ["fltrust", "fedgreed", CVAS] + CANDS}
    for d, v in rows.items():
        print(f"{d:48s} F1={[round(x, 3) for x in v['f1'].values()]} maj={[round(x, 3) for x in v['maj'].values()]} (mean {v['maj_mean']:.3f}) w30 mean={v['w30_mean']:.3f} F1 mean={v['f1_mean']:.3f}")
    ref, qual = rows[CVAS], []
    for d in CANDS:
        v = rows[d]
        ok = (all(v["f1"][ds] >= fed[ds] - 0.03 for ds in DS4) and ref["maj_mean"] - v["maj_mean"] >= 0.03 and v["w30_mean"] - ref["w30_mean"] <= 0.01
              and ref["f1_mean"] - v["f1_mean"] <= 0.01)
        print(d, "qualifies" if ok else "does not qualify")
        if ok:
            qual.append(d)
    winner = min(qual, key=lambda d: rows[d]["maj_mean"]) if qual else None
    print(json.dumps({"fedavg_f1": fed, "winner": winner}, indent=1))
    (ROOT / "results" / "tables" / "select_dev_round3.json").write_text(json.dumps({"winner": winner, "fedavg_f1": fed, "rows": rows}, indent=1, default=float))


if __name__ == "__main__":
    main()
