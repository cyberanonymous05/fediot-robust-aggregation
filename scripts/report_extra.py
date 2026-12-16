"""Reports for the secondary grids: FLTrust root assumptions, s_max sensitivity, model family, communication,
FedProx, bucketing, and the trust variants. Validation split."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables"; OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
P = lambda t, n: (t.to_csv(OUT / f"{n}.csv"), print(t.round(3)))

d = load_runs("bench_root")
print("\n== FLTrust root-set size and source (mixed precision): macro-F1 / miss rate")
for m in ("f1", "miss"):
    for a in ("none", "evade_adaptive"):
        print(f"-- {m}, attack={a}")
        P(d[d.attack == a].pivot_table(index=["dataset", "task", "root_source"], columns="root_per_class", values=m), f"root_{m}_{a}")

d = load_runs("bench_smax")
print("\n== Adaptive attacker scale cap s_max (mixed, 20% attackers): miss rate")
P(d.pivot_table(index=["dataset", "defense"], columns="s_max", values="miss"), "smax_miss")

d = load_runs("bench_arch")
print("\n== Model family: macro-F1 / miss (mixed precision)")
P(d.pivot_table(index=["dataset", "hidden", "defense"], columns="attack", values=["f1", "miss"]), "arch")

d = load_runs("bench_comm")
print("\n== Communication (clean FedAvg): mean bytes per run, macro-F1")
d["total_MB"] = (d.bytes_up + d.bytes_down) / 1e6
P(d.pivot_table(index=["dataset", "task", "bits"], columns="downlink_bits", values=["bytes_up", "total_MB", "f1"]), "comm")

d = load_runs("bench_prox")
print("\n== FedProx: macro-F1 by mu (mixed precision)")
P(d.pivot_table(index=["dataset", "task", "defense", "attack"], columns="prox_mu", values="f1"), "prox_f1")

d = load_runs("bench_bucket")
m = load_runs("bench_main")
print("\n== Bucketing vs unbucketed, macro-F1 (mean over attacks listed; bits mixed)")
atk = ["none", "sign_flip", "label_flip", "noise_cover", "backdoor_mr"]
bk = d[(d.bits == "mixed") & d.attack.isin(atk)]
base = m[(m.bits == "mixed") & m.attack.isin(atk) & m.defense.isin(["median", "multikrum", "rfa", "cclip"])]
comb = pd.concat([bk, base])
P(comb.pivot_table(index=["dataset", "task", "defense"], columns="attack", values="f1"), "bucketing_f1")
print("-- backdoor ASR, bucketed vs plain (mixed)")
P(comb[comb.attack.isin(["backdoor_mr", "none"])].pivot_table(index=["dataset", "task", "defense"], columns="attack", values="asr"), "bucketing_asr")
print("-- adaptive evasion miss (mixed, 20% and 30%)")
ev = pd.concat([d[(d.bits == "mixed") & (d.attack == "evade_adaptive")],
                load_runs("bench_evade").query("bits=='mixed' and frac in [0.2,0.3] and defense in ['median','multikrum','rfa','cclip']")])
P(ev.pivot_table(index=["dataset", "task", "defense"], columns="frac", values="miss"), "bucketing_evade")

n = load_runs("bench_nat")
allm = pd.concat([m, n])
print("\n== Trust variants vs the rest, clean macro-F1 (mixed)")
c = allm[(allm.attack == "none") & (allm.bits == "mixed")]
P(c.pivot_table(index="defense", columns=["dataset", "task"], values="f1"), "trust_clean")
print("\n== Trust variants under attack, macro-F1 (mixed, iot23/behavior and nbaiot/family)")
for ds, task in (("iot23", "behavior"), ("iot23", "binary"), ("nbaiot", "family")):
    g = allm[(allm.dataset == ds) & (allm.task == task) & (allm.bits == "mixed")]
    print(f"-- {ds}/{task}"); P(g.pivot_table(index="defense", columns="attack", values="f1"), f"trust_attack_{ds}_{task}")
