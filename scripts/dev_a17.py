"""Development of Addendum 17: validation split, development seeds 120-124. 
Usage: python3 -I scripts/dev_a17.py <grid> --workers 8"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import run_a4 as A
import run_grid as rg
from run_a11 import CVAH
DS4 = ("iot23", "medbiot", "toniot", "ciciot")


def round1(seeds=range(120, 123)):
    out = []
    for ds in DS4:
        for d in (CVAH, "cvap:lam=0", "cvap:lam=0.1", "cvap:lam=0.3"):
            T = lambda **kw: [rg.mk(ds, "binary", "mixed", s, "val", defense=d, **kw) for s in seeds]
            out += T(attack="none", mal_frac=0.0) + T(attack="evade_gate", mal_frac=0.6, mal_tier="any") + T(attack="evade_tailored", mal_frac=0.6, mal_tier="any")
    return out


def round2(seeds=range(120, 123)):
    """Tail gate against the attacker built for projection, on the hardest cells."""
    out = []
    for ds in DS4:
        for d in ("cvap:lam=0", "cvap:lam=0,tail=0.25", "cvap:lam=0,tail=0.25,z=0", "cvap:lam=0,tail=0.5", "cvap:lam=0,tail=0.5,z=0"):
            T = lambda **kw: [rg.mk(ds, "binary", "mixed", s, "val", defense=d, **kw) for s in seeds]
            out += T(attack="none", mal_frac=0.0) + T(attack="evade_gate", mal_frac=0.6, mal_tier="any") + T(attack="evade_span", mal_frac=0.6, mal_tier="any")
    return out


def round3(seeds=range(120, 123)):
    """Evidence weighting on top of the tail gate."""
    out = []
    for ds in DS4:
        for d in ("cvap:lam=0,tail=0.5,z=0,ew=1", "cvap:lam=0,tail=0.5,z=0,ew=2"):
            T = lambda **kw: [rg.mk(ds, "binary", "mixed", s, "val", defense=d, **kw) for s in seeds]
            out += T(attack="none", mal_frac=0.0) + T(attack="evade_gate", mal_frac=0.6, mal_tier="any") + T(attack="evade_span", mal_frac=0.6, mal_tier="any")
    return out


GRIDS = {"dev_a17_r1": round1, "dev_a17_r2": round2, "dev_a17_r3": round3}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("grid"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [(a.grid, meta, task) for meta, task in GRIDS[a.grid]()]
    print(len(jobs), "runs", flush=True)
    t0, done = time.time(), 0
    with Pool(a.workers) as p:
        for path, status in p.imap_unordered(A.job, jobs, chunksize=1):
            done += 1
            print(f"{done}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
