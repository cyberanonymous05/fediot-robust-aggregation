"""Result loading and paired statistics shared by every report script.

Every comparison is paired by (dataset, task, seed): runs that share those keys see the same clients, tiers,
attackers, client schedule and honest mini-batches (see fl.stream), so differences isolate the factor changed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]


def load_runs(grid: str) -> pd.DataFrame:
    rows, bad = [], 0
    for p in (ROOT / "results" / "runs" / grid).glob("*.json"):
        r = json.loads(p.read_text())
        if "error" in r:
            bad += 1
            continue
        c, f = r["config"], r["final"]
        rows.append(dict(
            dataset=c["dataset"], task=r["task"], bits=r["bits_setting"], defense=c["defense"], attack=c["attack"],
            frac=c["mal_frac"], seed=c["seed"], s_max=c["s_max"], hidden=str(c["hidden"]), prox_mu=c["prox_mu"],
            root_per_class=c["root_per_class"], root_source=c["root_source"], downlink_bits=c["downlink_bits"],
            f1=f["f1"], acc=f["acc"], miss=f["miss"], fpr=f["fpr"], asr=f.get("asr", np.nan),
            f1_mcu=f.get("f1_mcu", np.nan), excl_all=r["honest_excl_all"], excl_mcu=r["honest_excl"].get("mcu"),
            mal_tpr=r["mal_tpr"], scale=r["adaptive_scale_mean"], bytes_up=r["bytes_up"],
            bytes_down=r.get("bytes_down", np.nan), server_s=r["server_s"]))
    df = pd.DataFrame(rows)
    df.attrs["failed"] = bad
    return df


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(x, n=5000, seed=0, level=0.95):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    a = (1 - level) / 2
    return (float(np.quantile(m, a)), float(np.quantile(m, 1 - a)))


def paired(df, factor, a, b, metric, by=("dataset", "task", "seed"), where=None):
    """Mean paired difference metric(a) - metric(b) over matching runs, with Wilcoxon p and bootstrap CI.
    `where` filters rows first; other columns that differ between a and b must be pinned by the caller."""
    d = df if where is None else df.query(where)
    keys = list(by)
    pa = d[d[factor] == a].groupby(keys)[metric].mean()
    pb = d[d[factor] == b].groupby(keys)[metric].mean()
    j = pa.to_frame("a").join(pb.to_frame("b"), how="inner").dropna()
    diff = (j["a"] - j["b"]).to_numpy()
    if len(diff) < 2:
        return dict(n=len(diff), mean=np.nan, p=np.nan, lo=np.nan, hi=np.nan, dz=np.nan)
    p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    lo, hi = boot_ci(diff)
    dz = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else np.nan   # paired Cohen's d
    return dict(n=len(diff), mean=float(diff.mean()), p=float(p), lo=lo, hi=hi, dz=dz)


def friedman_ranks(df, metric, group, blocks=("dataset", "task", "seed", "bits", "attack", "frac"), higher_better=True):
    """Average rank of each level of `group` over blocks, Friedman chi2 p, and the table used for Nemenyi-style plots."""
    wide = df.pivot_table(index=list(blocks), columns=group, values=metric, aggfunc="mean").dropna()
    ranks = wide.rank(axis=1, ascending=not higher_better)
    chi, p = stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    return ranks.mean().sort_values(), dict(chi2=float(chi), p=float(p), n_blocks=len(wide), k=wide.shape[1])


def summarize(df, metric, rows, cols, agg="mean"):
    return df.pivot_table(index=rows, columns=cols, values=metric, aggfunc=agg)
