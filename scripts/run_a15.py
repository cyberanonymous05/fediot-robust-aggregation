"""Addendum-15 grid (docs/preregistration_extension.md): every rule that uses server rows against the scaled, rule-in-the-loop and gate-aware
attackers at 50% and 60% attackers. Test split, fresh seeds 470-479, all rules run on one machine.
Usage: python3 -I scripts/run_a15.py a15_test --workers 8 [--count]"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg
from run_a11 import CVAS, CVAH

TS15 = range(470, 480)
DS4 = ("iot23", "medbiot", "toniot", "ciciot")
NOGATE = "cva:mode=abs,z=1e9,anchor=2"
RULES = ("fltrust", "fedgreed", NOGATE, CVAS, CVAH)
FRACS = (0.5, 0.6)


def a15_test():
    out = []
    for ds in DS4:
        T = lambda d, attack, frac, **kw: [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack=attack, mal_frac=frac, mal_tier="any", **kw) for s in TS15]
        for d in RULES:
            for f in FRACS:
                out += T(d, "evade_adaptive", f, s_max=6.0) + T(d, "evade_tailored", f) + T(d, "evade_gate", f)
    return out


GRIDS = {"a15_test": a15_test}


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
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} done, {time.time() - t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
