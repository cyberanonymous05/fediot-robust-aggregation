"""Post-freeze extension grids (docs/preregistration_extension.md). Runs on the test split with seeds 300-309.
Defined in a separate file so the frozen scripts/run_grid.py stays byte-identical.
Usage: python3 -I scripts/run_ext.py <ext_dose|ext_place|ext_arch> --workers 9"""
import itertools, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_grid as rg

EXT_SEEDS = range(300, 310)
BIN = [t for t in rg.TASKS if t[1] == "binary"]


def ext_dose():
    out = []
    for ds, task, d, s in itertools.product(["iot23", "iot23_mix25", "iot23_mix50", "iot23_mix75", "iot23_iid"], ["binary", "behavior"],
                                            ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "fltrust", "flame"],
                                            EXT_SEEDS):
        out.append(rg.mk(ds, task, "mixed", s, "test", defense=d, attack="none", mal_frac=0.0))
    return out


def ext_place():
    """Attackers drawn from all tiers (mal_tier='any') instead of the lowest-bit tier."""
    out = []
    for (ds, task), bits, d, a, s in itertools.product(rg.TASKS, rg.BITS, rg.FINAL_DEFENSES, ("ipm", "noise_cover"), EXT_SEEDS):
        spec, t = rg.mk(ds, task, bits, s, "test", defense=d, attack=a, mal_frac=0.2)
        spec["mal_tier"] = "any"
        out.append((spec, t))
    for (ds, task), bits, d, sm, s in itertools.product(BIN, rg.BITS, rg.FINAL_DEFENSES, (1.0, 6.0), EXT_SEEDS):
        spec, t = rg.mk(ds, task, bits, s, "test", defense=d, attack="evade_adaptive", mal_frac=0.3, s_max=sm)
        spec["mal_tier"] = "any"
        out.append((spec, t))
    return out


def ext_arch():
    out = []
    defs = ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "fltrust"]
    for (ds, task), hid, d, s in itertools.product(rg.TASKS, ((), (128, 64)), defs, EXT_SEEDS):
        out.append(rg.mk(ds, task, "mixed", s, "test", defense=d, attack="none", mal_frac=0.0, hidden=hid))
    for (ds, task), hid, d, sm, s in itertools.product(BIN, ((), (128, 64)), defs, (1.0, 6.0), EXT_SEEDS):
        out.append(rg.mk(ds, task, "mixed", s, "test", defense=d, attack="evade_adaptive", mal_frac=0.3, s_max=sm, hidden=hid))
    return out


def ext_ciciot_main():
    out = []
    for task, bits, d, a, s in itertools.product(("binary", "family"), rg.BITS, rg.FINAL_DEFENSES, rg.ATTACKS, EXT_SEEDS):
        out.append(rg.mk("ciciot", task, bits, s, "test", defense=d, attack=a, mal_frac=rg.frac(a), boost=5.0))
    return out


def ext_ciciot_evade():
    out = []
    for bits, d, f, sm, s in itertools.product(rg.BITS, rg.FINAL_DEFENSES + ["nat_naive"], (0.2, 0.3, 0.4), (1.0, 6.0), EXT_SEEDS):
        out.append(rg.mk("ciciot", "binary", bits, s, "test", defense=d, attack="evade_adaptive", mal_frac=f, s_max=sm))
    return out


def ext_ciciot_iid():
    out = []
    for task, d, s in itertools.product(("binary", "family"), rg.FINAL_DEFENSES, EXT_SEEDS):
        out.append(rg.mk("ciciot_iid", task, "mixed", s, "test", defense=d, attack="none", mal_frac=0.0))
    return out


DOSE_DEFS = ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa", "fltrust", "flame"]


def ext_dose_fine():
    """Exploratory: locate the sharing threshold on IoT-23 (lam = 0.05, 0.10, 0.15)."""
    return [rg.mk(ds, task, "mixed", s, "test", defense=d, attack="none", mal_frac=0.0)
            for ds, task, d, s in itertools.product(["iot23_mix5", "iot23_mix10", "iot23_mix15"], ["binary", "behavior"], DOSE_DEFS, EXT_SEEDS)]


def ext_ciciot_dose():
    """Replication of the sharing threshold on CICIoT2023 (lam = 0.10, 0.25; lam=0 is in ext_ciciot_main, lam=1 in ext_ciciot_iid)."""
    return [rg.mk(ds, task, "mixed", s, "test", defense=d, attack="none", mal_frac=0.0)
            for ds, task, d, s in itertools.product(["ciciot_mix10", "ciciot_mix25"], ["binary", "family"], DOSE_DEFS, EXT_SEEDS)]


def ext_share():
    """Does mixing pooled rows into every client (lam) restore robustness? Binary task; adaptive evasion (30%, s_max 1 and 6),
    inner-product manipulation and model-replacement backdoor (20%); mixed precision; seeds 300-309."""
    out = []
    parts = [("iot23", "iot23"), ("iot23_mix10", "iot23"), ("iot23_mix25", "iot23"), ("iot23_mix50", "iot23"), ("iot23_iid", "iot23"),
             ("ciciot", "ciciot"), ("ciciot_mix10", "ciciot"), ("ciciot_mix25", "ciciot"), ("ciciot_iid", "ciciot")]
    for (ds, _), d, s in itertools.product(parts, DOSE_DEFS, EXT_SEEDS):
        for sm in (1.0, 6.0):
            out.append(rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack="evade_adaptive", mal_frac=0.3, s_max=sm))
        out.append(rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack="ipm", mal_frac=0.2))
        out.append(rg.mk(ds, "binary", "mixed", s, "test", defense=d, attack="backdoor_mr", mal_frac=0.2, boost=5.0))
    return out


rg.GRIDS.update({g.__name__: g for g in (ext_dose, ext_place, ext_arch, ext_ciciot_main, ext_ciciot_evade, ext_ciciot_iid, ext_dose_fine, ext_ciciot_dose, ext_share)})
if __name__ == "__main__":
    rg.main()
