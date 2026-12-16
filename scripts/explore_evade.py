import sys, itertools, json
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, "src")
from fedq.fl import Config, run
from fedq.data import load_nbaiot
DATA = {}
BITS = {"uniform8": dict(uniform_bits=8), "mixed": dict(tier_bits={"mcu": 4, "pi": 8, "phone": 16}),
        "mixed2": dict(tier_bits={"mcu": 2, "pi": 8, "phone": 16})}
def job(a):
    b, d, atk, mf, seed = a
    if "d" not in DATA: DATA["d"] = load_nbaiot(task="binary")
    r = run(Config(seed=seed, rounds=40, defense=d, attack=atk, mal_frac=mf, eval_split="val",
                   mal_tier="mcu" if b != "uniform8" else "any", **BITS[b]), DATA["d"])
    return a, r["final"]["f1"], r["final"]["miss"], r["final"]["fpr"], r["honest_excl_all"], r["mal_tpr"], r["adaptive_scale_mean"]
if __name__ == "__main__":
    atk = sys.argv[1]; mf = float(sys.argv[2])
    defs = ["fedavg", "median", "multikrum", "fltrust", "nat_naive", "nat"]
    jobs = [(b, d, atk, mf, s) for b in BITS for d in defs for s in range(2)]
    res = {}
    with Pool(9) as p:
        for a, f1, miss, fpr, ex, tpr, sc in p.imap_unordered(job, jobs):
            res.setdefault((a[0], a[1]), []).append((f1, miss, fpr, ex, tpr, sc))
    print(f"attack={atk} mal_frac={mf} (binary task, val): mean over 2 seeds -> miss-rate | F1 | honest-excl | mal-TPR | attacker scale")
    for d in defs:
        row = d.ljust(11)
        for b in BITS:
            v = res[(b, d)]; m = lambda i: sum(x[i] for x in v if x[i] is not None) / len(v)
            sc = m(5) if v[0][5] is not None else float("nan")
            row += f"| {b}: miss {m(1):.3f} F1 {m(0):.3f} ex {m(3):.2f} tpr {m(4):.2f} s={sc:.1f} "
        print(row)
