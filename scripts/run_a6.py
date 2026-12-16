"""Addendum-6 grid (descriptive, no hypotheses): FLTrust whose server root set holds only public attack traffic
(root_source='attack_only', up to 60 rows per attack class), i.e. the attack-class pool used at the server instead of being
given to the clients. Same seeds, tasks and attacker family as the attack-class-sharing grid (a4_acs).
Usage: python3 -I scripts/run_a6.py a6_attackroot --workers 9"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg


def a6_attackroot():
    out = []
    for ds in A.DS4:
        kw = dict(root_source="attack_only", root_per_class=60)
        for task in ("binary", A.MULTI[ds]):
            out += [rg.mk(ds, task, "mixed", s, "test", defense="fltrust", attack="none", mal_frac=0.0, **kw) for s in A.SEEDS]
        out += A.ev(ds, "fltrust", 0.3, A.SEEDS, **kw)
        out += [rg.mk(ds, "binary", "mixed", s, "test", defense="fltrust", attack="backdoor_mr", mal_frac=0.2, boost=5.0, **kw) for s in A.SEEDS]
    return out


A.GRIDS.update({"a6_attackroot": a6_attackroot})
if __name__ == "__main__":
    A.main()
