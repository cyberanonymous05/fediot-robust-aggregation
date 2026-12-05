"""Run a named grid of federated experiments in parallel, resumable.

Each run is saved as results/runs/<grid>/<hash>.json (config + metrics). The hash covers the full config plus
the task and dataset, so grids that mix tasks cannot collide. Re-running skips finished runs.
All bench_* grids use eval_split="val"; the frozen test grids (final_*) are only launched after a tagged freeze.

Usage: python scripts/run_grid.py <grid> --workers 9
"""
import argparse, hashlib, itertools, json, sys, time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedq.fl import Config, run  # noqa: E402

DATA = {}
TASKS = [("nbaiot", "binary"), ("nbaiot", "family"), ("iot23", "binary"), ("iot23", "behavior")]
BITS = {"uniform8": dict(uniform_bits=8),
        "mixed": dict(tier_bits={"mcu": 4, "pi": 8, "phone": 16}),
        "mixed2": dict(tier_bits={"mcu": 2, "pi": 8, "phone": 16})}
DEFENSES = ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "fltrust", "flame",
            "nat_naive", "nat", "nat2"]
ATTACKS = ["none", "sign_flip", "ipm", "alie", "min_max", "label_flip", "noise_cover", "backdoor_mr", "dba"]


def get_data(task, dataset):
    if (dataset, task) not in DATA:
        from fedq.data import load_nbaiot
        DATA[(dataset, task)] = load_nbaiot(task=task, dataset=dataset)
    return DATA[(dataset, task)]


def cid(cfg: dict) -> str:
    from fedq.fl import R1_DEFAULTS                     # revision R1 fields at their defaults do not enter the hash
    cfg = {k: v for k, v in cfg.items() if not (k in R1_DEFAULTS and v == R1_DEFAULTS[k])}
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def mk(dataset, task, bits, seed, split="val", **kw):
    """One run spec. Attackers sit in the lowest-bit tier (worst case for quantization noise); the same
    clients are attackers under every precision setting because tiers are assigned independently of bits."""
    base = dict(dataset=dataset, seed=seed, eval_split=split, bits_setting=bits)
    if kw.get("attack", "none") != "none":
        base["mal_tier"] = "mcu"
    base.update(BITS[bits]); base.update(kw)
    return (base, task)


def frac(a, f=0.2):
    return 0.0 if a == "none" else f


MAIN_DEFENSES = ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "fltrust", "flame", "nat2"]


def bench_main(seeds=range(3), split="val", defenses=MAIN_DEFENSES):
    """Validation exploration (3 seeds). nat / nat_naive are compared in bench_evade and bench_nc."""
    out = []
    for (ds, task), bits, d, a, s in itertools.product(TASKS, BITS, defenses, ATTACKS, seeds):
        out.append(mk(ds, task, bits, s, split, defense=d, attack=a, mal_frac=frac(a), boost=5.0))
    return out


def bench_evade(seeds=range(5), split="val"):
    """Adaptive evasion attacker against every defense; binary task on both datasets."""
    out = []
    for (ds, task), bits, d, f, s in itertools.product([t for t in TASKS if t[1] == "binary"], BITS, DEFENSES,
                                                       (0.1, 0.2, 0.3, 0.4), seeds):
        out.append(mk(ds, task, bits, s, split, defense=d, attack="evade_adaptive", mal_frac=f))
    return out


def bench_nc(seeds=range(100, 110)):
    """Confirmatory noise_cover test (fresh seeds) plus the budget-matched control: 8-bit clients, attacker
    given the 2-bit hiding budget."""
    out = []
    defs = ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "fltrust"]
    for (ds, task), d, s in itertools.product(TASKS, defs, seeds):
        for bits in BITS:
            for a in ("none", "noise_cover"):
                out.append(mk(ds, task, bits, s, defense=d, attack=a, mal_frac=frac(a)))
        spec, t = mk(ds, task, "uniform8", s, defense=d, attack="noise_cover", mal_frac=0.2, budget_bits=2)
        spec["bits_setting"] = "budget2_uniform8"
        out.append((spec, t))
    return out


def bench_smax(seeds=range(3)):
    """Sensitivity of the adaptive attacker to its scale cap."""
    out = []
    for (ds, task), d, sm, s in itertools.product([t for t in TASKS if t[1] == "binary"], DEFENSES,
                                                  (1.0, 2.0, 4.0, 6.0, 12.0), seeds):
        out.append(mk(ds, task, "mixed", s, defense=d, attack="evade_adaptive", mal_frac=0.2, s_max=sm))
    return out


def bench_root(seeds=range(5)):
    """FLTrust root-set assumptions: size and source."""
    out = []
    for (ds, task), k, src, a, s in itertools.product(TASKS, (2, 5, 10, 20, 40, 80), ("pooled", "single_device"),
                                                      ("none", "evade_adaptive"), seeds):
        out.append(mk(ds, task, "mixed", s, defense="fltrust", attack=a, mal_frac=frac(a, 0.3),
                      root_per_class=k, root_source=src))
    return out


def bench_iid(seeds=range(3)):
    """IID control: failures that vanish here are caused by client heterogeneity, not by the implementation."""
    out = []
    for ds, task in (("nbaiot_iid", "family"), ("nbaiot_iid", "binary"), ("iot23_iid", "binary"),
                     ("iot23_iid", "behavior")):
        for d, a, s in itertools.product(DEFENSES, ("none", "sign_flip", "evade_adaptive"), seeds):
            out.append(mk(ds, task, "mixed", s, defense=d, attack=a, mal_frac=frac(a)))
    return out


def bench_arch(seeds=range(3)):
    """Model-family check: logistic regression and a wider MLP."""
    out = []
    for (ds, task), hid, d, a, s in itertools.product([t for t in TASKS if t[1] == "binary"], ((), (128, 64)),
                                                      ("fedavg", "median", "multikrum", "fltrust"),
                                                      ("none", "evade_adaptive"), seeds):
        out.append(mk(ds, task, "mixed", s, defense=d, attack=a, mal_frac=frac(a), hidden=hid))
    return out


def bench_comm(seeds=range(3)):
    """Communication: uplink precision (incl. float32) with and without an 8-bit downlink; clean FedAvg."""
    out = []
    for (ds, task), bits, dl, s in itertools.product(TASKS, list(BITS) + ["fp32"], (0, 8), seeds):
        spec, t = mk(ds, task, "uniform8" if bits == "fp32" else bits, s, defense="fedavg", attack="none",
                     downlink_bits=dl)
        if bits == "fp32":
            spec["uniform_bits"] = 32
        spec["bits_setting"] = bits
        out.append((spec, t))
    return out


def bench_prox(seeds=range(5)):
    """FedProx local objective with the plain, median and Multi-Krum rules, clean and under adaptive evasion."""
    out = []
    for (ds, task), mu, d, a, s in itertools.product(TASKS, (0.0, 0.01, 0.1), ("fedavg", "median", "multikrum"),
                                                     ("none", "evade_adaptive"), seeds):
        out.append(mk(ds, task, "mixed", s, defense=d, attack=a, mal_frac=frac(a), prox_mu=mu))
    return out


def bench_bucket(seeds=range(3)):
    """Heterogeneity-aware baseline: bucketing (s=2) wrapped around median, Multi-Krum, RFA and centered clipping."""
    out = []
    defs = ["bk_median", "bk_multikrum", "bk_rfa", "bk_cclip"]
    for (ds, task), bits, d, (a, f), s in itertools.product(
            TASKS, ("uniform8", "mixed"), defs,
            [("none", 0.0), ("sign_flip", 0.2), ("label_flip", 0.2), ("noise_cover", 0.2), ("backdoor_mr", 0.2),
             ("evade_adaptive", 0.2), ("evade_adaptive", 0.3)], seeds):
        out.append(mk(ds, task, bits, s, defense=d, attack=a, mal_frac=f, boost=5.0))
    return out


def bench_nat():
    """The trust variants (nat_naive, nat) over the same cells as bench_main, so they can be ranked with the rest."""
    return bench_main(seeds=range(3), defenses=["nat_naive", "nat"])


FINAL_DEFENSES = ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "fltrust", "flame", "nat2",
                  "bk_cclip", "bk_rfa"]
FINAL_SEEDS = range(200, 210)


def final_main():
    """Frozen test-split grid (docs/preregistration_final.md). Launch only after scripts/freeze.py."""
    return bench_main(seeds=FINAL_SEEDS, split="test", defenses=FINAL_DEFENSES)


def final_evade():
    out = []
    for (ds, task), bits, d, f, sm, s in itertools.product([t for t in TASKS if t[1] == "binary"], BITS,
                                                          FINAL_DEFENSES + ["nat_naive"], (0.2, 0.3, 0.4), (1.0, 6.0),
                                                          FINAL_SEEDS):
        out.append(mk(ds, task, bits, s, "test", defense=d, attack="evade_adaptive", mal_frac=f, s_max=sm))
    return out


def final_ctrl():
    """Budget-matched noise_cover control on the test split."""
    out = []
    for (ds, task), d, s in itertools.product(TASKS, ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "fltrust"],
                                              FINAL_SEEDS):
        spec, t = mk(ds, task, "uniform8", s, "test", defense=d, attack="noise_cover", mal_frac=0.2, budget_bits=2)
        spec["bits_setting"] = "budget2_uniform8"
        out.append((spec, t))
    return out


def final_iid():
    out = []
    for ds, task in (("nbaiot_iid", "family"), ("nbaiot_iid", "binary"), ("iot23_iid", "binary"), ("iot23_iid", "behavior")):
        for d, s in itertools.product(FINAL_DEFENSES, FINAL_SEEDS):
            out.append(mk(ds, task, "mixed", s, "test", defense=d, attack="none", mal_frac=0.0))
    return out


def final_root():
    out = []
    for (ds, task), k, src, s in itertools.product(TASKS, (2, 5, 10, 20, 40), ("pooled", "single_device"), FINAL_SEEDS):
        out.append(mk(ds, task, "mixed", s, "test", defense="fltrust", attack="none", mal_frac=0.0,
                      root_per_class=k, root_source=src))
    return out


GRIDS = {g.__name__: g for g in (bench_main, bench_evade, bench_nc, bench_smax, bench_root, bench_iid, bench_arch,
                                 bench_comm, bench_prox, bench_bucket, bench_nat, final_main, final_evade, final_ctrl, final_iid, final_root)}


def job(args):
    grid, meta, task = args
    meta = dict(meta)
    tag = meta.pop("bits_setting")
    if "hidden" in meta:
        meta["hidden"] = tuple(meta["hidden"])
    cfg = Config(**meta)
    ident = dict(asdict(cfg), bits_setting=tag, task=task)
    path = ROOT / "results" / "runs" / grid / f"{cid(ident)}.json"
    if path.exists():
        return str(path), "skip"
    t = time.time()
    try:
        res = run(cfg, get_data(task, cfg.dataset))
        res["task"] = task
    except Exception as e:
        res = {"config": asdict(cfg), "task": task, "error": repr(e)}
    res["bits_setting"] = tag
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    return str(path), f"{time.time() - t:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    jobs = [(a.grid, meta, task) for meta, task in GRIDS[a.grid]()]
    print(f"{len(jobs)} runs", flush=True)
    t0 = time.time(); done = 0
    with Pool(a.workers) as p:
        for path, status in p.imap_unordered(job, jobs, chunksize=2):
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} done, {time.time() - t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
