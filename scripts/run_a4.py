"""Addendum-4 grids (docs/preregistration_extension.md): stronger attacks, further defenses, MedBIoT, full participation
with FLDetector, class-coverage intervention and attack-class sharing. Test split, fresh seeds 410-419 (validation
grids use the validation split and seeds 0-4). scripts/run_grid.py stays byte-identical; this file only adds grids and
a job function that sends FLDetector runs through fl.run_fldetector.
Usage: python3 -I scripts/run_a4.py <grid> --workers 9"""
import argparse, itertools, json, sys, time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_grid as rg
from fedq.fl import Config, run, run_fldetector

ROOT = rg.ROOT
SEEDS = range(410, 420)
VAL_SEEDS = range(0, 5)
BASE = rg.FINAL_DEFENSES                                    # 12 rules of the frozen study
NEW = ["flame_full", "freqfed", "dnc", "foolsgold", "nnm_tm", "nnm_rfa", "nnm_cclip"]
ROOTFREE6 = ["median", "multikrum", "bulyan", "cclip", "rfa", "flame"]
DOSE = ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "fltrust", "flame"]
DS4 = ["nbaiot", "iot23", "ciciot", "medbiot"]
TASKS4 = [("nbaiot", "binary"), ("nbaiot", "family"), ("iot23", "binary"), ("iot23", "behavior"),
          ("ciciot", "binary"), ("ciciot", "family"), ("medbiot", "binary"), ("medbiot", "family")]


def ev(ds, d, frac, seeds, split="test", **kw):
    """Worst-case-protocol evasion runs: the scaled attacker at both caps plus the rule-in-the-loop attacker."""
    out = [rg.mk(ds, "binary", "mixed", s, split, defense=d, attack="evade_adaptive", mal_frac=frac, s_max=sm, **kw)
           for sm in (1.0, 6.0) for s in seeds]
    out += [rg.mk(ds, "binary", "mixed", s, split, defense=d, attack="evade_tailored", mal_frac=frac, **kw) for s in seeds]
    return out


def val_acs():
    """Validation only (IoT-23, seeds 0-4): choose the attack-class pool size m for the ACS hypotheses."""
    out = []
    for ds, d in itertools.product(["iot23", "iot23_acs5", "iot23_acs20", "iot23_acs50"], DOSE):
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in VAL_SEEDS]
        out += [rg.mk(ds, "behavior", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in VAL_SEEDS]
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="evade_adaptive", mal_frac=0.3, s_max=sm)
                for sm in (1.0, 6.0) for s in VAL_SEEDS]
    return out


def a4_attacks():
    out = []
    for ds, d in itertools.product(DS4, BASE + NEW):
        out += ev(ds, d, 0.3, SEEDS)
        out += [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack="evade_tailored", mal_frac=0.2) for s in SEEDS]
        for a in ("agr_tailored", "fang_tm", "min_sum"):
            out += [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack=a, mal_frac=0.2) for s in SEEDS]
    return out


def a4_defenses():
    return [rg.mk(ds, task, bits, s, "test", defense=d, attack=a, mal_frac=rg.frac(a), boost=5.0)
            for (ds, task), bits, d, a, s in itertools.product(TASKS4, rg.BITS, NEW, rg.ATTACKS, SEEDS)]


def a4_medbiot():
    out = [rg.mk("medbiot", task, bits, s, "test", defense=d, attack=a, mal_frac=rg.frac(a), boost=5.0)
           for task, bits, d, a, s in itertools.product(("binary", "family"), rg.BITS, BASE, rg.ATTACKS, SEEDS)]
    out += [rg.mk("medbiot", "binary", bits, s, "test", defense=d, attack="evade_adaptive", mal_frac=f, s_max=sm)
            for bits, d, f, sm, s in itertools.product(rg.BITS, BASE + ["nat_naive"], (0.2, 0.3, 0.4), (1.0, 6.0), SEEDS)]
    out += [rg.mk(ds, task, "mixed", s, "test", defense=d, attack="none", mal_frac=0.0)
            for ds, task, d, s in itertools.product(["medbiot_iid", "medbiot_mix5", "medbiot_mix10", "medbiot_mix25", "medbiot_mix50"],
                                                    ("binary", "family"), DOSE, SEEDS)]
    for ds, d in itertools.product(["medbiot_iid", "medbiot_mix5", "medbiot_mix10", "medbiot_mix25", "medbiot_mix50"], DOSE):
        out += [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack="evade_adaptive", mal_frac=0.3, s_max=sm)
                for sm in (1.0, 6.0) for s in SEEDS]
        out += [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack="backdoor_mr", mal_frac=0.2, boost=5.0) for s in SEEDS]
    return out


def a4_fld():
    """Full participation (every client every round), as FLDetector requires; comparison rules under the same regime."""
    out = []
    for ds, bits, d, (a, f), s in itertools.product(DS4, ("uniform8", "mixed"),
                                                     ["fedavg", "median", "multikrum", "fltrust", "fldetector", "fldetector_na"],
                                                     [("none", 0.0), ("sign_flip", 0.2), ("alie", 0.2), ("backdoor_mr", 0.2),
                                                      ("evade_adaptive", 0.3), ("evade_tailored", 0.3)], SEEDS):
        out.append(rg.mk(ds, "binary", bits, s, "test", defense=d, attack=a, mal_frac=f, boost=5.0, s_max=6.0, clients_per_round=1000))
    return out


def a4_oracle():
    """Rules that take an attacker share, told the true share (0.3) instead of the default 0.2."""
    out = []
    for ds, d in itertools.product(DS4, ["multikrum", "trimmed_mean", "dnc", "nnm_tm"]):
        out += ev(ds, d, 0.3, SEEDS, f_frac=0.3)
    return out


def a4_coverage():
    out = []
    for ds, d in itertools.product(["ciciot", "ciciot_cov1", "ciciot_cov3", "ciciot_cov4"], DOSE):
        out += [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack="none", mal_frac=0.0) for s in SEEDS]
        out += [rg.mk(ds, "family", "mixed", s, "test", defense=d, attack="none", mal_frac=0.0) for s in SEEDS]
        out += ev(ds, d, 0.3, SEEDS)
    return out


MULTI = {"nbaiot": "family", "iot23": "behavior", "ciciot": "family", "medbiot": "family"}


def a4_acs():
    """Attack-class sharing with the pool size chosen on validation (m = 20 rows per attack class), paired with the
    unshared partitions on the same seeds."""
    out = []
    for base in DS4:
        for ds, d in itertools.product([base, base + "_acs20"], DOSE):
            for task in ("binary", MULTI[base]):
                out += [rg.mk(ds, task, "mixed", s, "test", defense=d, attack="none", mal_frac=0.0) for s in SEEDS]
            out += ev(ds, d, 0.3, SEEDS)
            out += [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack=a, mal_frac=0.2, boost=5.0)
                    for a in ("backdoor_mr", "ipm") for s in SEEDS]
    return out


GRIDS = {g.__name__: g for g in (val_acs, a4_attacks, a4_defenses, a4_medbiot, a4_fld, a4_oracle, a4_coverage, a4_acs)}


def job(args):
    grid, meta, task = args
    meta = dict(meta)
    tag = meta.pop("bits_setting")
    for k in ("hidden", "banned", "drop_tier"):
        if k in meta:
            meta[k] = tuple(meta[k])
    cfg = Config(**meta)
    ident = dict(asdict(cfg), bits_setting=tag, task=task)
    path = ROOT / "results" / "runs" / grid / f"{rg.cid(ident)}.json"
    if path.exists():
        return str(path), "skip"
    t = time.time()
    try:
        data = rg.get_data(task, cfg.dataset)
        res = run_fldetector(cfg, data) if cfg.defense in ("fldetector", "fldetector_na") else run(cfg, data)
        res["task"] = task
    except Exception as e:
        res = {"config": asdict(cfg), "task": task, "error": repr(e)}
    res["bits_setting"] = tag
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, default=float))
    return str(path), f"{time.time() - t:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("--workers", type=int, default=9); ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    jobs = [(a.grid, meta, task) for meta, task in GRIDS[a.grid]()]
    print(f"{len(jobs)} runs", flush=True)
    if a.count:
        return
    t0 = time.time(); done = 0
    with Pool(a.workers) as p:
        for path, status in p.imap_unordered(job, jobs, chunksize=2):
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} done, {time.time() - t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
