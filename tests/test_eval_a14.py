"""The Addendum-14 verdict logic on synthetic run records (no real result is read)."""
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_a14 as E14

S, H, F, G = E14.CVAS, E14.CVAH, E14.FL, E14.FG


def put(idx, ds, hid, d, attack, frac, miss, f1=0.9, s_max=None, tier="mcu"):
    key = (ds, tuple(hid), d, attack, round(frac, 3), s_max if attack == "evade_adaptive" else None, tier if attack != "none" else None)
    rng = np.random.default_rng(zlib.crc32(f"{ds}|{hid}|{d}|{attack}|{frac}|{tier}".encode()))
    for i in range(10):
        idx[key][460 + i] = {"final": {"miss": float(max(0, miss + 0.01 * rng.standard_normal())), "f1": f1}}


def scenario(h, s, f, h_f1=0.93):
    idx = defaultdict(dict)
    for ds in E14.DS2:
        for hid in E14.ARCH.values():
            put(idx, ds, hid, "fedavg", "none", 0.0, 0.05, 0.94)
            for d, m, f1 in ((H, h, h_f1), (S, s, 0.93), (F, f, 0.9)):
                put(idx, ds, hid, d, "none", 0.0, 0.05, f1)
                for sm in (1.0, 6.0):
                    put(idx, ds, hid, d, "evade_adaptive", 0.3, m, s_max=sm)
                put(idx, ds, hid, d, "evade_tailored", 0.3, m); put(idx, ds, hid, d, "evade_gate", 0.3, m)
                for fr in E14.MAJ:
                    put(idx, ds, hid, d, "evade_adaptive", fr, m, s_max=6.0, tier="any"); put(idx, ds, hid, d, "evade_tailored", fr, m, tier="any")
    return idx


def test_clear_win_passes_everything():
    res = E14.evaluate(scenario(h=0.10, s=0.30, f=0.30))
    for k in ("K1", "K2", "K3", "K4"):
        assert res[k]["pass"], (k, res[k])


def test_no_gain_over_cva_s_fails_k2():
    res = E14.evaluate(scenario(h=0.20, s=0.18, f=0.30))
    assert not res["K2"]["pass"] and res["K1"]["pass"]


def test_worse_than_fltrust_fails_k1_and_k4():
    res = E14.evaluate(scenario(h=0.40, s=0.50, f=0.20))
    assert not res["K1"]["pass"] and not res["K4"]["pass"]


def test_utility_loss_fails_k3():
    res = E14.evaluate(scenario(h=0.10, s=0.30, f=0.30, h_f1=0.80))
    assert not res["K3"]["pass"]


def test_missing_runs_never_pass():
    res = E14.evaluate(defaultdict(dict))
    assert not any(res[k]["pass"] for k in ("K1", "K2", "K3", "K4"))
