"""Revision R1 grids (reviewer comments of 2026-12-04; docs/preregistration_extension.md, Addendum 19).
Development grids use the validation split and development seeds (123+); test grids use the test split and fresh seeds (500+)
and are launched only after docs/freeze_manifest_a19.json is written.
Usage: python3 -I scripts/run_r1.py <grid> --workers 9 [--count]"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg

CVAS = "cva:mode=abs,z=-0.5,anchor=2"
CVAH = CVAS + ",max_peel=0.8"
CVAHF_A = CVAH + ",final=1"                          # development round 1: final test = the loop's test (candidate A')
CVAP = "cvap:lam=0,tail=0.5,z=0,ew=1"
CVAPF_QR = CVAP + ",final=1"
CVAPF_A = CVAP + ",final=1,rank_tol=1e-10"           # development round 1: final test = the loop's tail test (candidate A)
# frozen rules of Addendum 19: final test chosen by the rule written before r1_dev1b was read (docs/disclosures.md, 2026-12-05)
CVAPF = CVAPF_A + ",fq=1,fz=0"                      # mean-class final test at threshold 0 (candidate B)
CVAHF = CVAHF_A + ",fz=0"                           # final test at threshold 0 (candidate B')
DS4 = ("iot23", "medbiot", "toniot", "ciciot")
MULTI = {"iot23": "behavior", "medbiot": "family", "toniot": "family", "ciciot": "family", "nbaiot": "family"}


def T(ds, d, seeds, split, task="binary", attack="none", frac=0.0, **kw):
    seeds = list(seeds)
    if attack != "none":
        kw.setdefault("mal_tier", "any")
    return [rg.mk(ds, task, "mixed", s, split, defense=d, attack=attack, mal_frac=frac, **kw) for s in seeds]


# ---------------- development (validation split, dev seeds) ----------------
DEV = range(123, 126)


def r1_dev():
    """Do the final-gate variants behave sensibly? CVA-P, CVA-P-F (plain QR), CVA-P-F (rank threshold), CVA-H, CVA-H-F."""
    out = []
    for ds in DS4:
        for d in (CVAP, CVAPF_QR, CVAPF_A, CVAH, CVAHF_A):
            out += T(ds, d, DEV, "val") + T(ds, d, DEV, "val", attack="evade_gate", frac=0.6) + T(ds, d, DEV, "val", attack="evade_tailored", frac=0.6)
    return out


def r1_dev1b():
    """Development round 1b (after round 1 showed that the tail gate with z=0 is almost never met, not even by r): CVA-P-F with
    a mean-class final gate (fq=1) at fz=0 and fz=-0.5, CVA-H-F with fz=0, and the server-only and FLTrust references."""
    out = []
    for ds in DS4:
        for d in (CVAPF_A + ",fq=1,fz=0", CVAPF_A + ",fq=1,fz=-0.5"):
            out += T(ds, d, DEV, "val") + sum((T(ds, d, DEV, "val", attack=a, frac=0.6) for a in ("evade_gate", "evade_tailored", "evade_span")), [])
        out += T(ds, CVAHF_A + ",fz=0", DEV, "val") + sum((T(ds, CVAHF_A + ",fz=0", DEV, "val", attack=a, frac=0.6) for a in ("evade_gate", "evade_tailored")), [])
        out += T(ds, "server_only", DEV, "val") + T(ds, "fedavg", DEV, "val")
        out += sum((T(ds, "fltrust", DEV, "val", attack=a, frac=0.6) for a in ("evade_gate", "evade_tailored")), [])
    return out


def r1_dev2():
    """Development round 2 (validation split, dev seeds): optimisation attacker (budgets 8 and 32), family-level gate, multiclass,
    server-data variants and the two other architectures, to fix settings and measure run times before the test grids are frozen."""
    out = []
    for ds in DS4:
        for d in (CVAPF, CVAHF, FL, FG):
            out += T(ds, d, DEV, "val", attack="evade_opt", frac=0.6, opt_budget=8) + T(ds, d, DEV, "val", attack="evade_opt", frac=0.6)
        out += T(ds, CVAPF, DEV, "val", attack="evade_span", frac=0.6)
        out += T(ds, CVAPF, DEV, "val", task=MULTI[ds]) + T(ds, CVAPF, DEV, "val", task=MULTI[ds], attack="evade_gate", frac=0.6)
        out += T(ds, FL, DEV, "val", task=MULTI[ds]) + T(ds, SO, DEV, "val", task=MULTI[ds])
        for kw in ({"root_source": "val"}, {"root_seeded": True, "root_per_class": 10}, {"root_seeded": True, "root_per_class": 160},
                   {"root_seeded": True, "root_drop_fine": DROP[ds + "_r2"]}, {"root_stratify": "fine", "gate_groups": "fine"},
                   {"root_stratify": "fine"}):
            out += T(ds, CVAPF, DEV, "val", **kw) + T(ds, CVAPF, DEV, "val", attack="evade_gate", frac=0.6, **kw)
        if ds + "_r2" in DS_HELD:
            out += T(ds, CVAPF, DEV, "val", heldout=1, root_source="heldout") + T(ds, CVAPF, DEV, "val", attack="evade_gate", frac=0.6, heldout=1, root_source="heldout")
    for arch in ARCHS:
        for ds in ("iot23", "toniot"):
            for d in (CVAPF, FL, "fedavg"):
                out += T(ds, d, DEV[:1], "val", arch=arch)
            out += T(ds, CVAPF, DEV[:1], "val", arch=arch, attack="evade_gate", frac=0.6)
    return out


# ---------------- test grids (test split, fresh seeds 500+), Addendum 19; launched only after the freeze ----------------
TS = range(500, 510)
DS4R2 = tuple(d + "_r2" for d in DS4)                 # second data realization: builder seed 1, subsample shifted half a step
FL, FG, SO = "fltrust", "fedgreed", "server_only"
MAJ_FRACS = (0.5, 0.6)
DROP = {"iot23_r2": 2, "medbiot_r2": 3, "toniot_r2": 4, "ciciot_r2": 7}   # smallest attack family of each training pool
DS_T10 = DS4R2
DS_HELD = ("iot23_r2", "medbiot_r2", "toniot_r2")      # CICIoT2023 comes from one testbed: no device can be held out
SIZES = (10, 20, 40, 80, 160)
BUDGETS = (8, 32, 128)
ARCHS = ("cnn1d", "gru")
DS_ARCH = ("iot23_r2", "toniot_r2")
# test 12 ablates the submitted CVA-P (CVA-P-F mostly deploys the server update, docs/disclosures.md 2026-12-05); the final gate is one more component
ABLATION = {"full": CVAP,                                                      # one component removed at a time
            "no_projection": CVAP.replace("lam=0", "lam=1"),
            "no_tail": CVAP.replace("tail=0.5", "tail=1"),
            "no_evidence": CVAP.replace("ew=1", "ew=0"),
            "pooled_gate": CVAP + ",pooled=1",
            "no_anchor": CVAP + ",anchor=0",
            "final_gate": CVAP + ",final=1,fq=1,fz=0"}
# sensitivity of the submitted CVA-P to its tail fraction and to a rank threshold; q=0.5 / plain QR is CVA-P of test 8
SENS = {**{f"q={q}": CVAP.replace("tail=0.5", f"tail={q}") for q in (0.25, 0.75, 1)}, "q=0.5": CVAP,
        **{f"tau={t}": CVAP + f",rank_tol={t}" for t in ("1e-12", "1e-10", "1e-8", "1e-6")}, "tau=QR": CVAP}


def majority(ds, d, seeds, task="binary", opt=True, **kw):
    out = []
    for f in MAJ_FRACS:
        out += (T(ds, d, seeds, "test", task, "evade_adaptive", f, s_max=6.0, **kw) + T(ds, d, seeds, "test", task, "evade_tailored", f, **kw)
                + T(ds, d, seeds, "test", task, "evade_gate", f, **kw))
        if opt:
            out += T(ds, d, seeds, "test", task, "evade_opt", f, **kw)
        if d.startswith("cvap"):
            out += T(ds, d, seeds, "test", task, "evade_span", f, **kw)
    return out


def minority(ds, d, seeds, task="binary", **kw):
    """30% attackers in the lowest-bit tier, the four attackers of Addendum 17"""
    out = []
    for sm in (1.0, 6.0):
        out += T(ds, d, seeds, "test", task, "evade_adaptive", 0.3, s_max=sm, mal_tier="mcu", **kw)
    return out + T(ds, d, seeds, "test", task, "evade_tailored", 0.3, mal_tier="mcu", **kw) + T(ds, d, seeds, "test", task, "evade_gate", 0.3, mal_tier="mcu", **kw)


def r1_t8():
    """Test 8, confirmatory: frozen rules, second data realization, fresh seeds."""
    out = []
    for ds in DS4R2:
        for d in ("fedavg", SO):
            out += T(ds, d, TS, "test")
        for d in (CVAPF, CVAP, CVAHF, CVAH, FL, FG):
            out += T(ds, d, TS, "test") + majority(ds, d, TS)
            if d not in (CVAP, CVAH):
                out += minority(ds, d, TS)
    return out


def r1_t9():
    """Test 9: multiclass family tasks, per-class recall and confusion matrices; majority attackers at 60%."""
    out = []
    for ds in DS4R2:
        task = MULTI[ds[:-3]]
        for d in ("fedavg", SO):
            out += T(ds, d, TS, "test", task)
        for d in (CVAPF, CVAP, CVAHF, FL, FG):
            out += T(ds, d, TS, "test", task)
            for a in ("evade_adaptive", "evade_tailored", "evade_gate", "evade_opt") + (("evade_span",) if d.startswith("cvap") else ()):
                out += T(ds, d, TS, "test", task, a, 0.6, **({"s_max": 6.0} if a == "evade_adaptive" else {}))
    return out


def r1_t10():
    """Test 10: server data (size, source, held-out devices, missing family, family-level gate); 60% attackers."""
    out = []

    def cell(ds, rules=(CVAPF, FL, FG), **kw):
        o = T(ds, SO, TS, "test", **kw)
        for d in rules:
            o += T(ds, d, TS, "test", **kw)
            for a in ("evade_tailored", "evade_gate") + (("evade_span",) if d.startswith("cvap") else ()):
                o += T(ds, d, TS, "test", attack=a, frac=0.6, **kw)
        return o
    for ds in DS_T10:
        for n in SIZES:
            out += cell(ds, rules=(CVAPF, CVAP, FL, FG), root_per_class=n, root_seeded=True)
        out += cell(ds, root_source="val")
        out += cell(ds, root_seeded=True, root_drop_fine=DROP[ds])
        out += cell(ds, rules=(CVAPF,), root_stratify="fine") + cell(ds, rules=(CVAPF,), root_stratify="fine", gate_groups="fine")
    for ds in DS_HELD:
        out += cell(ds, rules=(CVAPF, CVAP, FL, FG), heldout=1) + cell(ds, rules=(CVAPF, CVAP, FL, FG), heldout=1, root_source="heldout")
    return out


def r1_t11():
    """Test 11: attacker search budget (rule-in-the-loop and projection-aware: 1, 2, 4 scales; optimiser: 8 and 128
    evaluations). The values 8 scales and 32 evaluations are the runs of test 8 and are read from r1_t8."""
    out = []
    for ds in DS4R2:
        for d in (CVAPF, CVAHF, FL, FG):
            for k in (1, 2, 4):
                out += T(ds, d, TS, "test", attack="evade_tailored", frac=0.6, tailor_k=k)
            for b in (8, 128):
                out += T(ds, d, TS, "test", attack="evade_opt", frac=0.6, opt_budget=b)
        for k in (1, 2, 4):
            out += T(ds, CVAPF, TS, "test", attack="evade_span", frac=0.6, tailor_k=k)
    return out


def r1_s2():
    """Sensitivity (descriptive): tail fraction q and rank tolerance; 60% attackers. q=0.5, tau=1e-10 is read from r1_t8."""
    out = []
    for ds in DS4R2:
        for name, d in SENS.items():
            if d == CVAP:                                  # read from r1_t8
                continue
            out += T(ds, d, TS, "test")
            for a in ("evade_tailored", "evade_gate", "evade_span"):
                out += T(ds, d, TS, "test", attack=a, frac=0.6)
    return out


DROP_TIER = (0.3, 0.1, 0.05)                           # honest MCU, Pi and phone clients fail to respond with these probabilities


def r1_s3():
    """Availability (descriptive): tier-dependent non-response of honest clients; the full-availability runs are those of r1_t8."""
    out = []
    for ds in DS4R2:
        for d in ("fedavg", SO, CVAPF, CVAHF, FL, FG):
            out += T(ds, d, TS, "test", drop_tier=DROP_TIER)
            if d not in ("fedavg", SO):
                out += T(ds, d, TS, "test", attack="evade_tailored", frac=0.3, mal_tier="mcu", drop_tier=DROP_TIER)
                out += T(ds, d, TS, "test", attack="evade_gate", frac=0.6, drop_tier=DROP_TIER)
    return out


def r1_t12():
    """Test 12 (one machine: the second PC): CVA-P components removed one at a time, with server-only and FLTrust references."""
    out = []
    for ds in DS4R2:
        out += T(ds, SO, TS, "test") + T(ds, "fedavg", TS, "test")
        for d in list(ABLATION.values()) + [FL]:
            out += T(ds, d, TS, "test")
            for a in ("evade_tailored", "evade_gate") + (("evade_span",) if d.startswith("cvap") else ()):
                out += T(ds, d, TS, "test", attack=a, frac=0.6)
    return out


def r1_t13():
    """Test 13 (one machine: the second PC): 1D-CNN and GRU clients; 60% attackers."""
    out = []
    for arch in ARCHS:
        for ds in DS_ARCH:
            out += T(ds, SO, TS, "test", arch=arch) + T(ds, "fedavg", TS, "test", arch=arch)
            for d in (CVAPF, CVAP, CVAHF, FL, FG):
                out += T(ds, d, TS, "test", arch=arch)
                for a in ("evade_adaptive", "evade_tailored", "evade_gate") + (("evade_span",) if d.startswith("cvap") else ()):
                    out += T(ds, d, TS, "test", attack=a, frac=0.6, arch=arch, **({"s_max": 6.0} if a == "evade_adaptive" else {}))
    return out


GRIDS = {"r1_dev": r1_dev, "r1_dev1b": r1_dev1b, "r1_dev2": r1_dev2, "r1_t8": r1_t8, "r1_t9": r1_t9, "r1_t10": r1_t10, "r1_t11": r1_t11, "r1_s2": r1_s2, "r1_s3": r1_s3,
         "r1_t12": r1_t12, "r1_t13": r1_t13}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("--workers", type=int, default=9); ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    jobs = [(a.grid, meta, task) for meta, task in GRIDS[a.grid]()]
    slow = ("evade_span", "evade_opt")
    jobs.sort(key=lambda j: (j[1]["attack"] in slow, j[1]["defense"].startswith("cvap")), reverse=True)   # slowest first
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
