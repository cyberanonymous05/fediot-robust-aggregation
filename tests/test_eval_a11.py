"""The Addendum-11 verdict logic on synthetic run records (no real result is read)."""
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_a11 as E11

C, F, G = E11.CVAS, E11.FL, E11.FG


def put(idx, ds, d, attack, frac, miss, f1=0.9, s_max=None, tier="mcu", noise=0.01):
    key = (ds, "binary", d, attack, round(frac, 3), s_max if attack == "evade_adaptive" else None, tier if attack != "none" else None, 40, 0.0)
    rng = np.random.default_rng(zlib.crc32(f"{ds}|{d}|{attack}|{frac}|{tier}".encode()))
    for i in range(10):
        idx[key][440 + i] = {"final": {"miss": float(max(0, miss + noise * rng.standard_normal())), "f1": f1}}


def scenario(cva, fl, fg, cva_f1=0.93, fg_f1=0.9):
    idx = defaultdict(dict)
    for ds in E11.DS4:
        for d, m, f1 in ((C, cva, cva_f1), (F, fl, 0.9), (G, fg, fg_f1)):
            put(idx, ds, d, "none", 0.0, 0.05, f1)
            for sm in (1.0, 6.0):
                put(idx, ds, d, "evade_adaptive", 0.3, m * 0.8, s_max=sm)
            put(idx, ds, d, "evade_tailored", 0.3, m); put(idx, ds, d, "evade_gate", 0.3, m); put(idx, ds, d, "evade_tailored", 0.4, m)
            for f in E11.MAJ:
                put(idx, ds, d, "evade_adaptive", f, m, s_max=6.0, tier="any"); put(idx, ds, d, "evade_tailored", f, m, tier="any")
        put(idx, ds, "fedavg", "none", 0.0, 0.05, 0.94)
    return idx


def test_clear_win_passes_everything():
    res = E11.evaluate(scenario(cva=0.10, fl=0.30, fg=0.30))
    for k in ("E1", "E2", "E3", "E4", "E5", "E6"):
        assert res[k]["pass"], (k, res[k])


def test_equal_methods_fail_the_superiority_claims():
    res = E11.evaluate(scenario(cva=0.20, fl=0.20, fg=0.20))
    assert not res["E1"]["pass"] and not res["E2"]["pass"] and not res["E3"]["pass"] and not res["E4"]["pass"]
    assert res["E5"]["pass"]                      # non-inferiority holds when the methods are equal


def test_a_worse_method_fails_non_inferiority_and_utility_floor():
    res = E11.evaluate(scenario(cva=0.40, fl=0.20, fg=0.20, cva_f1=0.80))
    assert not res["E5"]["pass"] and not res["E6"]["pass"]


def test_missing_runs_never_pass():
    res = E11.evaluate(defaultdict(dict))
    assert not any(res[k]["pass"] for k in ("E1", "E2", "E3", "E4", "E6"))
