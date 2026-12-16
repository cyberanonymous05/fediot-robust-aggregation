"""Addendum-14 grid (docs/preregistration_extension.md): CVA-H and baselines with other MLP architectures. Test split, fresh seeds 460-469.
Usage: python3 -I scripts/run_a14.py a14_test --workers 38 [--count]"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg
from run_a11 import CVAS, CVAH

TS14 = range(460, 470)
DS2 = ("iot23", "medbiot")
ARCH = {"wide": (128, 64), "deep": (64, 32, 16)}               # amended 2026-10-28 (Addendum 14, amendment 1): wide was (256, 128)
FEDGREED = "fedgreed"


def a14_test():
    out = []
    for ds in DS2:
        for hid in ARCH.values():
            T = lambda d, attack="none", frac=0.0, **kw: [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack=attack, mal_frac=frac, hidden=hid, **kw) for s in TS14]
            out += T("fedavg")
            for d in ("fltrust", CVAS, CVAH):                             # FedGreed dropped in amendment 1
                out += T(d) + [r for sm in (1.0, 6.0) for r in T(d, "evade_adaptive", 0.3, s_max=sm)]
                out += T(d, "evade_tailored", 0.3) + T(d, "evade_gate", 0.3)
                for f in (0.5, 0.6):
                    out += T(d, "evade_adaptive", f, s_max=6.0, mal_tier="any") + T(d, "evade_tailored", f, mal_tier="any")
    return out


GRIDS = {"a14_test": a14_test}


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
