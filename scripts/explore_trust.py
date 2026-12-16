import sys, json
from multiprocessing import Pool
sys.path.insert(0, "src")
from fedq.fl import Config, run
from fedq.data import load_nbaiot
DATA = {}
BITS = {"uniform8": dict(uniform_bits=8), "mixed2": dict(tier_bits={"mcu": 2, "pi": 8, "phone": 16})}
VARIANTS = {"default": {}, "no_cusum": {"cusum_h": 1e9}, "no_cusum_tau.2": {"cusum_h": 1e9, "tau": 0.2},
            "no_cusum_tau.05": {"cusum_h": 1e9, "tau": 0.05}, "cusum_h30": {"cusum_h": 30.0}}
def job(a):
    b, v, defense, atk, seed = a
    if "d" not in DATA: DATA["d"] = load_nbaiot(task="binary")
    r = run(Config(seed=seed, rounds=40, defense=defense, attack=atk, mal_frac=0.0 if atk == "none" else 0.3, eval_split="val",
                   mal_tier="mcu" if b != "uniform8" else "any", trust=VARIANTS[v], **BITS[b]), DATA["d"])
    return a, r["final"]["f1"], r["final"]["miss"], r["honest_excl_all"], r["mal_tpr"]
if __name__ == "__main__":
    jobs = [(b, v, d, atk, s) for b in BITS for v in VARIANTS for d in ("nat",) for atk in ("none", "evade_adaptive") for s in range(2)]
    res = {}
    with Pool(9) as p:
        for a, f1, miss, ex, tpr in p.imap_unordered(job, jobs): res.setdefault(a[:4], []).append((f1, miss, ex, tpr))
    for b in BITS:
        for v in VARIANTS:
            row = f"{b:9s} {v:16s}"
            for atk in ("none", "evade_adaptive"):
                x = res[(b, v, "nat", atk)]; m = lambda i: sum(t[i] for t in x) / len(x)
                row += f"| {atk[:6]}: F1 {m(0):.3f} miss {m(1):.3f} excl {m(2):.2f} tpr {m(3):.2f} "
            print(row)
