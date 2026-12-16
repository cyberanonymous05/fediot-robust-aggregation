"""Addendum-11 development grid (docs/preregistration_extension.md, to be appended before any test run).
Validation split, development seeds 100-104 only. Candidates are the pre-declared set below; selection rule is in the addendum.
Usage: python3 -I scripts/run_a11.py <grid> --workers 38 [--count]"""
import argparse, itertools, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg
from run_a10 import evade, DEV_SEEDS

CVAS = "cva:mode=abs,z=-0.5,anchor=2"
CANDS = ["fltrust", CVAS, "cva:mode=abs,z=0,anchor=2", "cvat:mode=abs,z=-0.5,anchor=2", "cvat:mode=abs,z=0,anchor=2", "cvat:mode=abs,z=0.5,anchor=2"]


def dev_hybrid(seeds=DEV_SEEDS):
    out = []
    for ds, d in itertools.product(("iot23", "medbiot", "toniot"), CANDS):
        mk = lambda **kw: [rg.mk(ds, "binary", "mixed", s, "val", defense=d, **kw) for s in seeds]
        out += mk(attack="none", mal_frac=0.0) + evade(ds, d, 0.3, seeds, "val") + mk(attack="evade_gate", mal_frac=0.3)
        out += mk(attack="evade_tailored", mal_frac=0.4)
        out += mk(attack="evade_adaptive", mal_frac=0.5, s_max=6.0, mal_tier="any") + mk(attack="evade_tailored", mal_frac=0.5, mal_tier="any")
    for ds, d in itertools.product(("iot23_acs20", "medbiot_acs20"), CANDS):
        mk = lambda **kw: [rg.mk(ds, "binary", "mixed", s, "val", defense=d, **kw) for s in seeds]
        out += mk(attack="none", mal_frac=0.0) + evade(ds, d, 0.3, seeds, "val") + mk(attack="evade_gate", mal_frac=0.3)
    for ds in ("iot23", "medbiot", "toniot"):
        out += [rg.mk(ds, "binary", "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in seeds for d in ("fedavg", "server_only")]
    return out


ROUND2 = ["fltrust", CVAS, "fedgreed", "cvae:z=-0.5,ze=0,anchor=2", "cvae:z=-0.5,ze=0.5,anchor=2", "cvae:z=0,ze=0,anchor=2"]


def dev_round2(seeds=range(105, 110)):
    """Same conditions as dev_hybrid, development seeds 105-109, candidates fixed in Addendum 11 part A2."""
    global CANDS
    old, CANDS = CANDS, ROUND2
    try:
        return dev_hybrid(seeds)
    finally:
        CANDS = old


def smoke_ciciot():
    """Runs-without-error check of the rebuilt CICIoT2023 subset (validation split, seed 100). Not used for any decision."""
    return [rg.mk("ciciot", "binary", "mixed", 100, "val", defense=d, attack=a, mal_frac=f)
            for d, a, f in (("fedavg", "none", 0.0), (CVAS, "none", 0.0), ("fedgreed", "none", 0.0), (CVAS, "evade_tailored", 0.3), ("fedgreed", "evade_tailored", 0.3))]


# ---- test grid (Addendum 11 part B): fresh seeds 440-449, test split, binary task, mixed precision; CVA-S is fixed, nothing is tuned ----
TS11 = range(440, 450)
DS4 = ("iot23", "medbiot", "toniot", "ciciot")
FEDGREED = "fedgreed"


def T11(ds, d, attack="none", frac=0.0, **kw):
    return [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack=attack, mal_frac=frac, **kw) for s in TS11]


def a11_test():
    out = []
    for ds in DS4:
        out += T11(ds, "fedavg") + T11(ds, "server_only")
        out += [r for sm in (1.0, 6.0) for r in T11(ds, "fedavg", "evade_adaptive", 0.3, s_max=sm)] + T11(ds, "fedavg", "evade_tailored", 0.3)
        for d in ("fltrust", CVAS, FEDGREED):
            out += T11(ds, d)
            out += [r for sm in (1.0, 6.0) for r in T11(ds, d, "evade_adaptive", 0.3, s_max=sm)]
            out += T11(ds, d, "evade_tailored", 0.3) + T11(ds, d, "evade_gate", 0.3)
            out += T11(ds, d, "evade_tailored", 0.4)                                                          # every lowest-bit-tier client malicious
            for f in (0.5, 0.6):                                                                              # majority, attackers in any tier
                out += T11(ds, d, "evade_adaptive", f, s_max=6.0, mal_tier="any") + T11(ds, d, "evade_tailored", f, mal_tier="any")
        for f in (0.5, 0.6):
            out += T11(ds, "median", "evade_adaptive", f, s_max=6.0, mal_tier="any") + T11(ds, "median", "evade_tailored", f, mal_tier="any")
    return out


R3 = ["fltrust", "fedgreed", CVAS, CVAS + ",max_peel=0.8", CVAS + ",max_peel=1.0"]


def dev_round3(seeds=range(110, 115)):
    """Addendum 12 part A: the peel cap is the only change. Validation split, development seeds 110-114."""
    out = []
    for ds, d in itertools.product(("iot23", "medbiot", "toniot", "ciciot"), R3):
        mk = lambda **kw: [rg.mk(ds, "binary", "mixed", s, "val", defense=d, **kw) for s in seeds]
        out += mk(attack="none", mal_frac=0.0) + evade(ds, d, 0.3, seeds, "val") + mk(attack="evade_gate", mal_frac=0.3) + mk(attack="evade_tailored", mal_frac=0.4)
        for f in (0.5, 0.6):
            out += mk(attack="evade_adaptive", mal_frac=f, s_max=6.0, mal_tier="any") + mk(attack="evade_tailored", mal_frac=f, mal_tier="any")
    out += [rg.mk(ds, "binary", "mixed", s, "val", defense="fedavg", attack="none", mal_frac=0.0) for ds in ("iot23", "medbiot", "toniot", "ciciot") for s in seeds]
    return out


# ---- test grid (Addendum 13): fresh seeds 450-459 ----
TS13 = range(450, 460)
CVAH = CVAS + ",max_peel=0.8"


def a13_test():
    T = lambda ds, d, attack="none", frac=0.0, **kw: [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack=attack, mal_frac=frac, **kw) for s in TS13]
    out = []
    for ds in DS4:
        out += T(ds, "fedavg")
        for d in ("fltrust", CVAS, CVAH, FEDGREED):
            out += T(ds, d) + [r for sm in (1.0, 6.0) for r in T(ds, d, "evade_adaptive", 0.3, s_max=sm)]
            out += T(ds, d, "evade_tailored", 0.3) + T(ds, d, "evade_gate", 0.3)
            for f in (0.5, 0.6):
                out += T(ds, d, "evade_adaptive", f, s_max=6.0, mal_tier="any") + T(ds, d, "evade_tailored", f, mal_tier="any")
    return out


GRIDS = {"a13_test": a13_test, "dev_round3": dev_round3, "dev_hybrid": dev_hybrid, "dev_round2": dev_round2, "smoke_ciciot": smoke_ciciot, "a11_test": a11_test}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("--workers", type=int, default=38); ap.add_argument("--count", action="store_true")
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
