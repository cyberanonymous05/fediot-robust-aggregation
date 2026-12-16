"""Addendum-5 grid (docs/preregistration_extension.md): attack-class sharing with a pool from devices that are not
clients. Reuses the job function and conventions of scripts/run_a4.py (left unchanged; it is hashed in
docs/freeze_manifest_a4.json). Usage: python3 -I scripts/run_a5.py a5_ood --workers 9"""
import itertools, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg


def a5_ood():
    out = []
    for base in ("iot23", "medbiot"):
        for ds, d in itertools.product([base + "_red", base + "_red_acsin20", base + "_red_acsood20"], A.DOSE):
            for task in ("binary", A.MULTI[base]):
                out += [rg.mk(ds, task, "mixed", s, "test", defense=d, attack="none", mal_frac=0.0) for s in A.SEEDS]
            out += A.ev(ds, d, 0.3, A.SEEDS)
            out += [rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack="backdoor_mr", mal_frac=0.2, boost=5.0) for s in A.SEEDS]
    return out


A.GRIDS.update({"a5_ood": a5_ood})
if __name__ == "__main__":
    A.main()
