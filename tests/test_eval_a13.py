"""The Addendum-13 verdict logic on synthetic run records (no real result is read)."""
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_a13 as E13

S, H, F, G = E13.CVAS, E13.CVAH, E13.FL, E13.FG


def put(idx, ds, d, attack, frac, miss, f1=0.9, s_max=None, tier="mcu"):
    key = (ds, "binary", d, attack, round(frac, 3), s_max if attack == "evade_adaptive" else None, tier if attack != "none" else None, 40, 0.0)
    rng = np.random.default_rng(zlib.crc32(f"{ds}|{d}|{attack}|{frac}|{tier}".encode()))
    for i in range(10):
        idx[key][450 + i] = {"final": {"miss": float(max(0, miss + 0.01 * rng.standard_normal())), "f1": f1}}


def scenario(h, s, f, g, h_f1=0.93, g_f1=0.80):
    idx = defaultdict(dict)
    for ds in E13.DS4:
        put(idx, ds, "fedavg", "none", 0.0, 0.05, 0.94)
        for d, m, f1 in ((H, h, h_f1), (S, s, 0.93), (F, f, 0.9), (G, g, g_f1)):
            put(idx, ds, d, "none", 0.0, 0.05, f1)
            for sm in (1.0, 6.0):
                put(idx, ds, d, "evade_adaptive", 0.3, m, s_max=sm)
            put(idx, ds, d, "evade_tailored", 0.3, m); put(idx, ds, d, "evade_gate", 0.3, m)
            for fr in E13.MAJ:
                put(idx, ds, d, "evade_adaptive", fr, m, s_max=6.0, tier="any"); put(idx, ds, d, "evade_tailored", fr, m, tier="any")
    return idx


def test_clear_win_passes_everything():
    res = E13.evaluate(scenario(h=0.10, s=0.30, f=0.30, g=0.11))
    for k in ("G1", "G2", "G3", "G4", "G5"):
        assert res[k]["pass"], (k, res[k])


def test_no_improvement_over_cva_s_fails_g1_but_non_inferiority_holds():
    res = E13.evaluate(scenario(h=0.20, s=0.18, f=0.30, g=0.20))
    assert not res["G1"]["pass"] and res["G5"]["pass"] and res["G2"]["pass"] and res["G3"]["pass"]


def test_worse_than_fedgreed_by_more_than_the_margin_fails_g3():
    res = E13.evaluate(scenario(h=0.30, s=0.40, f=0.50, g=0.10))
    assert not res["G3"]["pass"] and res["G1"]["pass"]


def test_utility_loss_fails_g4():
    res = E13.evaluate(scenario(h=0.10, s=0.30, f=0.30, g=0.11, h_f1=0.80))
    assert not res["G4"]["pass"]


def test_missing_runs_never_pass():
    res = E13.evaluate(defaultdict(dict))
    assert not any(res[k]["pass"] for k in ("G1", "G2", "G3", "G4", "G5"))
