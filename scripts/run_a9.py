"""Addendum-9 grid (docs/preregistration_extension.md): confirmation on fresh seeds 420-429 of FLTrust with and
without the attack-class pool (m = 20), clean and under evasion at 30% attackers (scaled attacker at s_max 1 and 6,
rule-in-the-loop attacker), binary task, mixed precision, test split.
Usage: python3 -I scripts/run_a9.py a9_confirm --workers 3"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg

SEEDS = range(420, 430)


def a9_confirm():
    out = []
    for base in A.DS4:
        for ds in (base, base + "_acs20"):
            out += [rg.mk(ds, "binary", "mixed", s, "test", defense="fltrust", attack="none", mal_frac=0.0) for s in SEEDS]
            out += A.ev(ds, "fltrust", 0.3, SEEDS)
    return out


GRIDS = {"a9_confirm": a9_confirm}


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
