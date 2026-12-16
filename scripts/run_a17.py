"""Addendum-17 grid (docs/preregistration_extension.md): projected validated aggregation (CVA-P) against CVA-H, FLTrust and FedGreed, with an attacker built against the projection.
Test split, fresh seeds 490-499, all rules run on one machine. Usage: python3 -I scripts/run_a17.py a17_test --workers 9 [--count]"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg
from run_a11 import CVAH

TS17 = range(490, 500)
DS4 = ("iot23", "medbiot", "toniot", "ciciot")
CVAP = "cvap:lam=0,tail=0.5,z=0,ew=1"
RULES = ("fltrust", "fedgreed", CVAH, CVAP)
FRACS = (0.5, 0.6)


def a17_test():
    out = []
    for ds in DS4:
        T = lambda d, attack="none", frac=0.0, **kw: [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack=attack, mal_frac=frac, **kw) for s in TS17]
        out += T("fedavg")
        for d in RULES:
            out += T(d) + [r for sm in (1.0, 6.0) for r in T(d, "evade_adaptive", 0.3, s_max=sm)] + T(d, "evade_tailored", 0.3) + T(d, "evade_gate", 0.3)
            for f in FRACS:
                out += T(d, "evade_adaptive", f, s_max=6.0, mal_tier="any") + T(d, "evade_tailored", f, mal_tier="any") + T(d, "evade_gate", f, mal_tier="any")
                if d == CVAP:
                    out += T(d, "evade_span", f, mal_tier="any")
    return out


GRIDS = {"a17_test": a17_test}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("--workers", type=int, default=9); ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    jobs = [(a.grid, meta, task) for meta, task in GRIDS[a.grid]()]
    jobs.sort(key=lambda j: j[1]["attack"] == "evade_span")              # the slowest runs last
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
