"""Class coverage (minority-held attack share M, from training labels) against evasion outcome, over every partition
with a 30% adaptive-evasion grid. Partitions seen when the coverage rule was formulated (IoT-23 capture split and pooled
mixes, CICIoT2023 capture split and mixes, N-BaIoT) are marked 'training'; MedBIoT, its mixes, the ACS partitions and
the CICIoT2023 coverage interventions are 'held-out' (Addendum 4). Outcome = worst-case miss over the scaled attacker at
s_max in {1, 6} (per seed, mean over seeds), mixed precision, binary task, for the six root-free rules of Addendum 4.
Writes results/tables/coverage_outcomes.csv and results/figures/fig_coverage.pdf.
Usage: python3 -I scripts/coverage_analysis.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedq.analysis import load_runs

R6 = ["median", "multikrum", "bulyan", "cclip", "rfa", "flame"]
cov = {r["dataset"]: r for f in ("coverage.json", "coverage_a5.json") if (ROOT / "results" / "heterogeneity" / f).exists()
       for r in json.loads((ROOT / "results" / "heterogeneity" / f).read_text())}
het = {}
for p in (ROOT / "results" / "heterogeneity").glob("*_binary.json"):
    h = json.loads(p.read_text()); het[h["dataset"]] = h
GRIDS = ["final_evade", "ext_share", "a4_medbiot", "a4_acs", "a4_coverage", "a5_ood"]
# Partitions whose evasion outcome was known before Addendum 4 (the rule was formulated on them); all others are held out.
TRAINING = {"nbaiot", "iot23", "iot23_mix10", "iot23_mix25", "iot23_mix50", "iot23_iid", "ciciot", "ciciot_mix10", "ciciot_mix25", "ciciot_iid"}
rows = []
for grid in GRIDS:
    if not (ROOT / "results" / "runs" / grid).exists():
        continue
    d = load_runs(grid)
    d = d[(d.attack == "evade_adaptive") & (d.frac == 0.3) & (d.task == "binary") & (d.bits == "mixed") & d.s_max.isin([1.0, 6.0]) & d.defense.isin(R6)]
    w = d.groupby(["dataset", "defense", "seed"]).miss.max().groupby(["dataset", "defense"]).mean()
    for (ds, rule), v in w.items():
        if ds in cov:
            rows.append(dict(dataset=ds, rule=rule, miss=float(v), grid=grid))
df = pd.DataFrame(rows)
if len(df):   # a partition run in several grids (other seeds) is averaged over them
    df = df.groupby(["dataset", "rule"]).agg(miss=("miss", "mean"), grids=("grid", lambda g: "+".join(sorted(set(g))))).reset_index()
    df["role"] = np.where(df.dataset.isin(TRAINING), "training", "held-out")
    df["M"] = df.dataset.map(lambda x: cov[x]["minority_attack_share"])
    df["zeta_rel"] = df.dataset.map(lambda x: het.get(x, {}).get("zeta_rel", np.nan))
    df["label_tv"] = df.dataset.map(lambda x: het.get(x, {}).get("label_tv", np.nan))
df.to_csv(ROOT / "results" / "tables" / "coverage_outcomes.csv", index=False)
if len(df):
    part = df.groupby(["dataset", "role", "M"]).agg(mean_miss=("miss", "mean"), n_fail=("miss", lambda x: int((x > 0.5).sum())),
                                                    n_rules=("miss", "size"), zeta_rel=("zeta_rel", "first"), label_tv=("label_tv", "first"),
                                                    grids=("grids", "first")).reset_index()
    part.to_csv(ROOT / "results" / "tables" / "coverage_partitions.csv", index=False)
    stats = {}
    for role in ("training", "held-out", "all"):
        p = part if role == "all" else part[part.role == role]
        if len(p) >= 3:
            for x in ("M", "zeta_rel", "label_tv"):
                q = p.dropna(subset=[x])
                r = spearmanr(q[x], q.mean_miss)
                stats[f"{role}/{x}"] = {"n": len(q), "rho": float(r.statistic), "p": float(r.pvalue)}
                print(role, x, "partitions", len(q), "Spearman with mean miss =", round(float(r.statistic), 3), "p =", round(float(r.pvalue), 4))
    (ROOT / "results" / "tables" / "coverage_spearman.json").write_text(json.dumps(stats, indent=1))
    # ---- Addendum 7 (docs/analysis_plan_a7.md, written before the a4_acs, a4_coverage and a5_ood results were opened):
    # does M carry information beyond generic heterogeneity? (1) pairs that change M but hardly zeta_rel; (2) joint fit.
    PAIRS = [("iot23_acs20", "iot23"), ("medbiot_acs20", "medbiot"), ("nbaiot_acs20", "nbaiot"), ("ciciot_acs20", "ciciot"),
             ("ciciot_cov1", "ciciot"), ("ciciot_cov3", "ciciot"), ("ciciot_cov4", "ciciot"),
             ("iot23_red_acsin20", "iot23_red"), ("iot23_red_acsood20", "iot23_red"),
             ("medbiot_red_acsin20", "medbiot_red"), ("medbiot_red_acsood20", "medbiot_red")]
    pi = part.set_index("dataset")
    pr = [dict(partition=a, base=b, dM=float(pi.loc[a, "M"] - pi.loc[b, "M"]), zeta_ratio=float(pi.loc[a, "zeta_rel"] / pi.loc[b, "zeta_rel"]),
               tv_diff=float(pi.loc[a, "label_tv"] - pi.loc[b, "label_tv"]), d_mean_miss=float(pi.loc[a, "mean_miss"] - pi.loc[b, "mean_miss"]),
               miss_base=float(pi.loc[b, "mean_miss"]), miss=float(pi.loc[a, "mean_miss"]))
          for a, b in PAIRS if a in pi.index and b in pi.index]
    pd.DataFrame(pr).to_csv(ROOT / "results" / "tables" / "coverage_pairs.csv", index=False)
    q = part.dropna(subset=["zeta_rel"])
    if len(q) >= 6:
        X = np.column_stack([q.M, np.log10(q.zeta_rel)]); y = q.mean_miss.to_numpy()
        z = lambda a: (a - a.mean(0)) / a.std(0)
        fit = lambda Xs, ys: np.linalg.lstsq(np.column_stack([np.ones(len(ys)), z(Xs)]), (ys - ys.mean()) / ys.std(), rcond=None)[0][1:]
        b = fit(X, y)
        rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if np.ptp(X[i, 0]) > 0 and np.ptp(X[i, 1]) > 0 and np.ptp(y[i]) > 0:
                bs.append(fit(X[i], y[i]))
        bs = np.array(bs)
        reg = {"n_partitions": int(len(y)), "std_coef_M": float(b[0]), "std_coef_log_zeta_rel": float(b[1]),
               "ci95_M": [float(np.quantile(bs[:, 0], 0.025)), float(np.quantile(bs[:, 0], 0.975))],
               "ci95_log_zeta_rel": [float(np.quantile(bs[:, 1], 0.025)), float(np.quantile(bs[:, 1], 0.975))], "bootstrap": int(len(bs))}
        (ROOT / "results" / "tables" / "coverage_regression.json").write_text(json.dumps(reg, indent=1))
        print("joint fit (standardized):", reg)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TR, HO, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"   # validated pair (dataviz reference palette)
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    jit = np.random.default_rng(0).uniform(-0.012, 0.012, len(part))
    for ax, x, lab in ((axs[0], "M", "minority-held attack share $M$"), (axs[1], "zeta_rel", "relative drift $\\zeta_{\\mathrm{rel}}$ (log scale)")):
        for role, col, mk in (("training", TR, "o"), ("held-out", HO, "s")):
            q = part[part.role == role]
            xv = q[x] + (jit[part.role == role] if x == "M" else 0)
            ax.scatter(xv, q.mean_miss, marker=mk, s=26, color=col, edgecolors="white", linewidths=0.6, zorder=3, label=f"{role} partitions")
        ax.axhline(0.5, ls=(0, (3, 2)), lw=0.8, c=MUTED, zorder=1)
        ax.set_xlabel(lab); ax.grid(lw=0.4, c=GRID); ax.set_axisbelow(True)
        st = stats.get(f"all/{x}")
        if st:
            ax.set_title(f"Spearman $\\rho$ = {st['rho']:.2f} over {st['n']} partitions", fontsize=7.5, color=MUTED)
    axs[1].set_xscale("log")
    axs[0].set_xlim(-0.06, 1.06); axs[0].set_ylim(-0.02, 1.04)
    axs[0].set_ylabel("mean worst-case miss rate\n(six root-free rules, 30% attackers)")
    for _, r in part.iterrows():   # direct labels for the natural partitions only
        if r.dataset in ("iot23", "medbiot", "nbaiot", "ciciot", "iot23_acs20", "medbiot_acs20"):
            for ax, x in ((axs[0], "M"), (axs[1], "zeta_rel")):
                ax.annotate(r.dataset.replace("_acs20", "+ACS").replace("iot23", "IoT-23").replace("medbiot", "MedBIoT").replace("nbaiot", "N-BaIoT").replace("ciciot", "CICIoT"),
                            (r[x], r.mean_miss), xytext=(4, 3), textcoords="offset points", fontsize=6.3, color=INK)
    axs[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); (ROOT / "results" / "figures").mkdir(exist_ok=True, parents=True)
    fig.savefig(ROOT / "results" / "figures" / "fig_coverage.pdf"); fig.savefig(ROOT / "results" / "figures" / "fig_coverage.png", dpi=200); plt.close(fig)
print(len(df), "rule-partition cells")
