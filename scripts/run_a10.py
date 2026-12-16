"""Addendum-10 grids (docs/preregistration_extension.md): class-conditional validated aggregation (CVA).
Development grids (names starting with dev_) use the VALIDATION split and development seeds 100-109 only; test grids
(a10_*) are launched only after the addendum and this file are hashed, on fresh seeds 430-439.
Usage: python3 -I scripts/run_a10.py <grid> --workers 36 [--count]"""
import argparse, itertools, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg

DEV_SEEDS = range(100, 105)
TEST_SEEDS = range(430, 440)


def evade(ds, d, frac, seeds, split, **kw):
    out = [rg.mk(ds, "binary", "mixed", s, split, defense=d, attack="evade_adaptive", mal_frac=frac, s_max=sm, **kw)
           for sm in (1.0, 6.0) for s in seeds]
    out += [rg.mk(ds, "binary", "mixed", s, split, defense=d, attack="evade_tailored", mal_frac=frac, **kw) for s in seeds]
    return out


def dev_cva(defenses=("fedavg", "fltrust", "cva", "cva_abs", "cva_anchor"), dss=("nbaiot", "iot23", "medbiot"), seeds=DEV_SEEDS):
    out = []
    for ds, d in itertools.product(dss, defenses):
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in seeds]
        out += evade(ds, d, 0.3, seeds, "val")
    return out


SWEEP1 = ["cva:mode=hill,margin=0.5", "cva:mode=hill,margin=0.0", "cva:mode=hill,margin=0.0,max_peel=0.8", "cva:mode=abs,z=0",
          "cva:mode=abs,z=0,anchor=1", "cva:mode=abs,z=1", "fltrust"]


def dev_sweep1():
    out = []
    for d in SWEEP1:
        out += [rg.mk("medbiot", "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in (100, 101)]
        out += evade("medbiot", d, 0.3, (100, 101), "val")
    return out


SWEEP2 = ["fedavg", "fltrust", "cva:mode=abs,z=0,anchor=1", "cva:mode=abs,z=0,anchor=2", "cva:mode=abs,z=-0.5,anchor=1",
          "cva:mode=hill,margin=0.0,anchor=1", "cva:mode=abs,z=0,anchor=1,clip=2", "cva:mode=abs,z=0,anchor=1,max_peel=0.7"]


def dev_sweep2(dss=("nbaiot", "medbiot")):
    out = []
    for ds, d in itertools.product(dss, SWEEP2):
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in DEV_SEEDS]
        out += evade(ds, d, 0.3, DEV_SEEDS, "val")
    return out


def dev_sweep2_iot23():
    return dev_sweep2(("iot23",))


IOT_VARIANTS = ["fedavg", "fltrust", "cva:mode=abs,z=0,anchor=1", "cva:mode=abs,z=0,anchor=2",
                "cva:mode=abs,z=0,anchor=1,max_peel=0.7", "cva:mode=abs,z=0,anchor=1,clip=2"]


def dev_iot23(seeds=DEV_SEEDS):
    out = []
    for d in IOT_VARIANTS:
        out += [rg.mk("iot23", "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in seeds]
        out += evade("iot23", d, 0.3, seeds, "val")
    for d in ("fltrust", "cva:mode=abs,z=0,anchor=1", "cva:mode=abs,z=0,anchor=2"):      # gate-aware attacker (Addendum 10)
        out += [rg.mk("iot23", "binary", "mixed", s, "val", defense=d, attack="evade_gate", mal_frac=0.3) for s in seeds]
    return out


def dev_gate_medbiot(seeds=DEV_SEEDS):
    return [rg.mk("medbiot", "binary", "mixed", s, "val", defense=d, attack="evade_gate", mal_frac=0.3)
            for d in ("fltrust", "cva:mode=abs,z=0,anchor=1", "cva:mode=abs,z=0,anchor=2") for s in seeds]


SWEEP3 = ["server_only", "cva:mode=abs,z=1e9,anchor=2", "cva:mode=abs,z=0,anchor=3", "cva:mode=abs,z=0,anchor=4",
          "cva:mode=abs,z=-0.5,anchor=2"]


def dev_sweep3(dss=("iot23", "medbiot")):
    out = []
    for ds, d in itertools.product(dss, SWEEP3):
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in DEV_SEEDS]
        out += evade(ds, d, 0.3, DEV_SEEDS, "val")
    return out


def dev_pool(seeds=DEV_SEEDS):
    out = []
    for ds, d in itertools.product(("iot23_acs20", "medbiot_acs20"), ("fltrust", "cva:mode=abs,z=0,anchor=1", "cva:mode=abs,z=0,anchor=2")):
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in seeds]
        out += evade(ds, d, 0.3, seeds, "val")
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="evade_gate", mal_frac=0.3) for s in seeds]
    return out


CAND = "cva:mode=abs,z=-0.5,anchor=2"


def dev_cand_gate(seeds=DEV_SEEDS):
    out = []
    for ds in ("iot23", "medbiot"):
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=CAND, attack="evade_gate", mal_frac=0.3) for s in seeds]
    for ds in ("iot23_acs20", "medbiot_acs20"):
        for d in (CAND, "fltrust"):
            out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in seeds]
            out += evade(ds, d, 0.3, seeds, "val")
            out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="evade_gate", mal_frac=0.3) for s in seeds]
    return out


def dev_toniot(seeds=DEV_SEEDS):
    out = []
    for d in ("fedavg", "median", "cclip", "fltrust", CAND, "server_only"):
        out += [rg.mk("toniot", "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in seeds]
        out += evade("toniot", d, 0.3, seeds, "val")
        out += [rg.mk("toniot", "family", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in seeds]
    for d in ("fltrust", CAND):
        out += [rg.mk("toniot", "binary", "mixed", s, "val", defense=d, attack="evade_gate", mal_frac=0.3) for s in seeds]
    return out


def dev_frac(seeds=DEV_SEEDS):
    out = []
    for ds, d, f in itertools.product(("iot23", "medbiot", "toniot"), ("fltrust", CAND), (0.4, 0.5)):
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="evade_adaptive", mal_frac=f, s_max=6.0) for s in seeds]
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="evade_tailored", mal_frac=f) for s in seeds]
    return out


def dev_rootsize(seeds=DEV_SEEDS):
    out = []
    for ds, d, k in itertools.product(("iot23", "medbiot"), ("fltrust", CAND), (10, 20, 40, 80)):
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0, root_per_class=k) for s in seeds]
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="evade_gate", mal_frac=0.3, root_per_class=k) for s in seeds]
    return out


def dev_majority(seeds=DEV_SEEDS):
    """Attackers drawn from every tier (mal_tier='any'): the default placement caps them at the 40% of clients in the lowest-bit tier."""
    out = []
    for ds, d, f in itertools.product(("iot23", "medbiot", "toniot"), ("median", "fltrust", CAND), (0.5, 0.6)):
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="evade_adaptive", mal_frac=f, s_max=6.0, mal_tier="any") for s in seeds]
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="evade_tailored", mal_frac=f, mal_tier="any") for s in seeds]
    return out


# ---- test grids (Addendum 10): fresh seeds 430-439, test split, binary task unless stated, mixed precision ----
CVAS = "cva:mode=abs,z=-0.5,anchor=2"                    # the configuration fixed on validation data (seeds 100-104)
NOGATE = "cva:mode=abs,z=1e9,anchor=2"                   # ablation: same anchor and clipping, gate disabled
ROOTFREE6 = ["median", "multikrum", "bulyan", "cclip", "rfa", "flame"]
TS = range(430, 440)


def T(ds, d, attack="none", frac=0.0, task="binary", **kw):
    return [rg.mk(ds, task, "mixed", s, "test", defense=d, attack=attack, mal_frac=frac, **kw) for s in TS]


def Tev(ds, d, frac=0.3, **kw):
    """F_orig (scaled attacker at s_max 1 and 6) plus the rule-in-the-loop attacker, as in Addendum 4."""
    return [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack="evade_adaptive", mal_frac=frac, s_max=sm, **kw)
            for sm in (1.0, 6.0) for s in TS] + T(ds, d, "evade_tailored", frac, **kw)


def a10_core():
    out = []
    for ds in ("iot23", "medbiot", "toniot"):
        out += T(ds, "fedavg") + Tev(ds, "fedavg") + T(ds, "server_only") + T(ds, "server_only", "evade_tailored", 0.3)
        for d in ("fltrust", CVAS):
            out += T(ds, d) + Tev(ds, d) + T(ds, d, "evade_gate", 0.3)
            out += T(ds, d, "evade_adaptive", 0.4, s_max=6.0) + T(ds, d, "evade_tailored", 0.4)               # every lowest-bit-tier client attacks
            for f in (0.5, 0.6):                                                                              # majority, attackers in any tier
                out += T(ds, d, "evade_adaptive", f, s_max=6.0, mal_tier="any") + T(ds, d, "evade_tailored", f, mal_tier="any")
        out += T(ds, NOGATE) + Tev(ds, NOGATE) + T(ds, NOGATE, "evade_gate", 0.3)
        for d in ROOTFREE6:
            out += T(ds, d) + [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack="evade_adaptive", mal_frac=0.3, s_max=sm)
                               for sm in (1.0, 6.0) for s in TS]
        for d in ("median", "cclip", "rfa"):                                                                  # F_full replication on this platform
            out += T(ds, d, "evade_tailored", 0.3)
        for f in (0.5, 0.6):
            out += T(ds, "median", "evade_adaptive", f, s_max=6.0, mal_tier="any") + T(ds, "median", "evade_tailored", f, mal_tier="any")
    return out


def a10_family():
    out = []
    for ds, task in (("iot23", "behavior"), ("medbiot", "family"), ("toniot", "family")):
        for d in ("fedavg", "median", "fltrust", CVAS, "server_only"):
            out += T(ds, d, task=task)
    return out


def a10_pool():
    out = []
    for ds in ("iot23_acs20", "medbiot_acs20"):
        for d in ("fltrust", CVAS):
            out += T(ds, d) + Tev(ds, d) + T(ds, d, "evade_gate", 0.3)
    return out


def a10_stress():
    out = []
    for ds, d in itertools.product(("iot23", "medbiot"), ("fltrust", CVAS)):
        for k in (10, 20, 80):                                         # 40 rows per class is the core grid
            out += T(ds, d, root_per_class=k) + T(ds, d, "evade_gate", 0.3, root_per_class=k)
        for fl in (0.05, 0.10, 0.20):                                  # contaminated server rows
            out += T(ds, d, root_flip=fl) + T(ds, d, "evade_tailored", 0.3, root_flip=fl)
    return out


def a10_nbaiot():
    out = []
    for d in ("fedavg", "fltrust", CVAS):
        out += T("nbaiot", d) + Tev("nbaiot", d)
    return out


GRIDS = {"dev_cva": dev_cva, "dev_sweep1": dev_sweep1, "dev_sweep2": dev_sweep2, "dev_sweep2_iot23": dev_sweep2_iot23, "dev_iot23": dev_iot23, "a10_core": a10_core, "a10_family": a10_family, "a10_pool": a10_pool, "a10_stress": a10_stress, "a10_nbaiot": a10_nbaiot, "dev_majority": dev_majority, "dev_rootsize": dev_rootsize, "dev_toniot": dev_toniot, "dev_frac": dev_frac, "dev_cand_gate": dev_cand_gate, "dev_pool": dev_pool, "dev_sweep3": dev_sweep3, "dev_gate_medbiot": dev_gate_medbiot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("--workers", type=int, default=36); ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    jobs = [(a.grid, meta, task) for meta, task in GRIDS[a.grid]()]
    print(f"{len(jobs)} runs", flush=True)
    if a.count:
        return
    t0, done = time.time(), 0
    with Pool(a.workers) as p:
        for path, status in p.imap_unordered(A.job, jobs, chunksize=1):
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} done, {time.time() - t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
