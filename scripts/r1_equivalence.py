"""Revision R1 (reviewer 1 comment 6, reviewer 3 comment 2): effect sizes, confidence intervals, equivalence tests (TOST) and
power for the precision contrasts of the frozen study (grid final_main, seeds 200-209; final_evade for the evasion miss rate).
Not pre-registered as an analysis; the margins are the pre-registered H2 tolerances (0.02 macro-F1 on N-BaIoT, 0.03 on IoT-23).

Per contrast (dataset, task, rule, attack, mixed or mixed2 versus uniform8) over the 10 paired seeds:
  mean difference, SD of the differences, Cohen's d_z = mean / SD, 95% and 90% t intervals,
  TOST: two one-sided paired t-tests against -margin and +margin at 5% each (equivalent iff the 90% interval lies inside the margin),
  minimal detectable difference at 80% power (two-sided paired t-test, alpha 0.05, n = 10): (t_.975,9 + t_.80,9) SD / sqrt(10).
Holm correction of the TOST p-values is applied over all contrasts of an outcome.
Usage: python3 -I scripts/r1_equivalence.py  -> results/tables/r1_equivalence.json, r1_equivalence.csv"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedq.analysis import holm, load_runs  # noqa: E402

MARGIN = {"nbaiot": 0.02, "iot23": 0.03}
N_T = stats.t.ppf(0.975, 9) + stats.t.ppf(0.80, 9)


def contrast_rows(df, value, group, margin_fn):
    rows = []
    for key, g in df.groupby(group):
        piv = g.pivot_table(index="seed", columns="bits", values=value)
        for b in ("mixed", "mixed2"):
            if b not in piv or "uniform8" not in piv:
                continue
            d = (piv[b] - piv["uniform8"]).dropna().to_numpy()
            n = len(d)
            if n < 3:
                continue
            m, sd = float(d.mean()), float(d.std(ddof=1))
            se = sd / np.sqrt(n)
            tq95, tq90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
            marg = margin_fn(dict(zip(group, key)))
            if se > 0:
                p_lo = 1 - stats.t.cdf((m + marg) / se, n - 1)      # H0: diff <= -margin
                p_hi = stats.t.cdf((m - marg) / se, n - 1)          # H0: diff >= +margin
                p_diff = 2 * (1 - stats.t.cdf(abs(m) / se, n - 1))
            else:
                p_lo = p_hi = 0.0 if abs(m) < marg else 1.0
                p_diff = 1.0 if m == 0 else 0.0
            row = dict(zip(group, key))
            row.update(contrast=f"{b}-uniform8", n=n, mean=m, sd=sd, dz=(m / sd if sd > 0 else 0.0),
                       lo95=m - tq95 * se, hi95=m + tq95 * se, lo90=m - tq90 * se, hi90=m + tq90 * se, margin=marg,
                       p_tost=float(max(p_lo, p_hi)), p_diff=float(p_diff), mdd80=float(N_T * sd / np.sqrt(n)),
                       sd_u8=float(piv["uniform8"].std(ddof=1)))
            row["equivalent"] = bool(row["lo90"] > -marg and row["hi90"] < marg)
            rows.append(row)
    t = pd.DataFrame(rows)
    t["p_tost_holm"] = holm(t["p_tost"].to_numpy())
    t["equivalent_holm"] = t["p_tost_holm"] < 0.05
    t["p_diff_holm"] = holm(t["p_diff"].to_numpy())
    return t


def summarise(t, margins=(0.01, 0.02, 0.03, 0.05)):
    absmax = np.maximum(t.lo90.abs(), t.hi90.abs())
    return {
        "contrasts": int(len(t)),
        "equivalent_at_prereg_margin": int(t.equivalent.sum()),
        "equivalent_holm": int(t.equivalent_holm.sum()),
        "significant_difference_holm": int((t.p_diff_holm < 0.05).sum()),
        "equivalent_at_margin": {str(mg): int((absmax < mg).sum()) for mg in margins},
        "abs_mean_diff_quantiles": {q: float(t["mean"].abs().quantile(q)) for q in (0.5, 0.9, 0.99, 1.0)},
        "abs_dz_quantiles": {q: float(t["dz"].abs().quantile(q)) for q in (0.5, 0.9, 1.0)},
        "ci95_halfwidth_median": float(((t.hi95 - t.lo95) / 2).median()),
        "mdd80_median": float(t.mdd80.median()), "mdd80_q90": float(t.mdd80.quantile(0.9)),
        "share_mdd80_below_margin": float((t.mdd80 < t.margin).mean()),
        "sd_uniform8_median": float(t.sd_u8.median()),
        "by_contrast": t.groupby("contrast").equivalent.agg(["sum", "count"]).astype(int).to_dict("index"),
        "by_dataset": t.groupby("dataset").equivalent.agg(["sum", "count"]).astype(int).to_dict("index"),
        "largest_abs_diff": t.loc[t["mean"].abs().idxmax(), ["dataset", "task", "defense", "contrast", "mean", "lo95", "hi95"]].to_dict()
                            if "attack" not in t else
                            t.loc[t["mean"].abs().idxmax(), ["dataset", "task", "defense", "attack", "contrast", "mean", "lo95", "hi95"]].to_dict(),
    }


def main():
    out = {}
    df = load_runs("final_main")
    mf = lambda k: MARGIN[k["dataset"]]
    t_att = contrast_rows(df, "f1", ["dataset", "task", "defense", "attack"], mf)        # the 864 contrasts of the paper
    dcell = df.groupby(["dataset", "task", "defense", "bits", "seed"], as_index=False)["f1"].mean()
    t_cell = contrast_rows(dcell, "f1", ["dataset", "task", "defense"], mf)               # rule-task cells (H2 averaging over attacks)
    out["f1_per_attack"], out["f1_rule_task"] = summarise(t_att), summarise(t_cell)
    ev = load_runs("final_evade")
    ev = ev.groupby(["dataset", "task", "defense", "frac", "bits", "seed"], as_index=False)["miss"].max() if len(ev) else ev
    if len(ev):
        t_ev = contrast_rows(ev, "miss", ["dataset", "task", "defense", "frac"], lambda k: 0.05)
        out["miss_evasion"] = summarise(t_ev)
        t_ev.to_csv(ROOT / "results" / "tables" / "r1_equivalence_miss.csv", index=False)
    t_att.to_csv(ROOT / "results" / "tables" / "r1_equivalence.csv", index=False)
    t_cell.to_csv(ROOT / "results" / "tables" / "r1_equivalence_cells.csv", index=False)
    (ROOT / "results" / "tables" / "r1_equivalence.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
