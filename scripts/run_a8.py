"""Addendum-8 grids (docs/preregistration_extension.md): BOBA (Bao, Wu and He, AISTATS 2024), the label-skew defense that
uses labelled rows at the server, given FLTrust's root rows. val_boba (validation split, seeds 0-4) is for development
only; a8_boba (test split, seeds 410-419) repeats for BOBA the clean, evasion and untargeted configurations that
a4_attacks and a4_acs ran for the other rules, so its runs are paired with theirs by seed.
Usage: python3 -I scripts/run_a8.py <grid> --workers 3"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg


def val_boba():
    out = []
    for ds, d in [(ds, d) for ds in A.DS4 for d in ("boba", "fltrust", "median", "fedavg")]:
        for task in ("binary", A.MULTI[ds]):
            out += [rg.mk(ds, task, "mixed", s, "val", defense=d, attack="none", mal_frac=0.0) for s in A.VAL_SEEDS]
        out += A.ev(ds, d, 0.3, A.VAL_SEEDS, split="val")
    return out


def a8_boba():
    out = []
    for ds in A.DS4:
        for task in ("binary", A.MULTI[ds]):
            out += [rg.mk(ds, task, "mixed", s, "test", defense="boba", attack="none", mal_frac=0.0) for s in A.SEEDS]
        out += A.ev(ds, "boba", 0.3, A.SEEDS)
        out += [rg.mk(ds, "binary", "mixed", s, "test", defense="boba", attack="evade_tailored", mal_frac=0.2) for s in A.SEEDS]
        for a in ("agr_tailored", "fang_tm", "min_sum"):
            out += [rg.mk(ds, "binary", "mixed", s, "test", defense="boba", attack=a, mal_frac=0.2) for s in A.SEEDS]
    return out


GRIDS = {g.__name__: g for g in (val_boba, a8_boba)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    jobs = [(a.grid, meta, task) for meta, task in GRIDS[a.grid]()]
    print(f"{len(jobs)} runs", flush=True)
    if a.count:
        return
    t0, done = time.time(), 0
    with Pool(a.workers) as p:
        for path, status in p.imap_unordered(A.job, jobs, chunksize=1):
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} done, {time.time() - t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
