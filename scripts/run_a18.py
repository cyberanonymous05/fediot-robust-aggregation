"""Addendum-18 grid (docs/preregistration_extension.md): the server's own update on the seeds of a17_test, plus check runs under an attacker.
Test split, seeds 490-499. Usage: python3 -I scripts/run_a18.py a18_test --workers 8 [--count]"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg

TS = range(490, 500)
DS4 = ("iot23", "medbiot", "toniot", "ciciot")


def a18_test():
    out = []
    for ds in DS4:
        out += [rg.mk(ds, "binary", "mixed", s, "test", defense="server_only", attack="none", mal_frac=0.0) for s in TS]
        out.append(rg.mk(ds, "binary", "mixed", 490, "test", defense="server_only", attack="evade_tailored", mal_frac=0.6, mal_tier="any"))
    return out


GRIDS = {"a18_test": a18_test}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    jobs = [(a.grid, meta, task) for meta, task in GRIDS[a.grid]()]
    print(f"{len(jobs)} runs", flush=True)
    if a.count:
        return
    t0, done = time.time(), 0
    with Pool(a.workers) as p:
        for path, status in p.imap_unordered(A.job, jobs, chunksize=1):
            done += 1
            print(f"{done}/{len(jobs)} done, {time.time() - t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
