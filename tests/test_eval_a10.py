"""The Addendum-10 verdict logic on synthetic run records (no real result is read)."""
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_a10 as E

C, N, F = E.CVAS, E.NOGATE, "fltrust"


def put(idx, ds, d, attack, frac, miss, f1=0.9, task="binary", s_max=None, tier="mcu", k=40, flip=0.0, noise=0.0, seed0=430):
    key = (ds, task, d, attack, round(frac, 3), s_max if attack == "evade_adaptive" else None, tier if attack != "none" else None, k, round(flip, 3))
    rng = np.random.default_rng(zlib.crc32(f"{ds}|{d}|{attack}|{frac}|{tier}".encode()))
    for i in range(10):
        idx[key][seed0 + i] = {"final": {"miss": float(max(0, miss + noise * rng.standard_normal())), "f1": f1}}


def scenario(cva_miss, fl_miss, nogate_miss=0.4, maj_cva=0.15, maj_fl=0.4, cva_f1=0.93):
    from collections import defaultdict
    idx = defaultdict(dict)
    for ds in E.DS3:
        for d, wc, f1 in ((F, fl_miss, 0.90), (C, cva_miss, cva_f1), (N, nogate_miss, 0.8)):
            put(idx, ds, d, "none", 0.0, 0.05, f1)
            for sm in (1.0, 6.0):
                put(idx, ds, d, "evade_adaptive", 0.3, wc * 0.8, s_max=sm, noise=0.01)
            put(idx, ds, d, "evade_tailored", 0.3, wc, noise=0.01)
            put(idx, ds, d, "evade_gate", 0.3, wc, noise=0.01)
        put(idx, ds, "fedavg", "none", 0.0, 0.05, 0.94)
        put(idx, ds, "server_only", "none", 0.0, 0.08, 0.89)
        put(idx, ds, C, "evade_tailored", 0.4, cva_miss, noise=0.01)
        put(idx, ds, F, "evade_tailored", 0.4, fl_miss, noise=0.01)
        for f in (0.5, 0.6):
            for d, m in (("median", 1.0), (F, maj_fl), (C, maj_cva)):
                put(idx, ds, d, "evade_adaptive", f, m, s_max=6.0, tier="any", noise=0.01)
                put(idx, ds, d, "evade_tailored", f, m, tier="any", noise=0.01)
        for d in ("median", "cclip", "rfa"):
            put(idx, ds, d, "evade_tailored", 0.3, 0.95)
            for sm in (1.0, 6.0):
                put(idx, ds, d, "evade_adaptive", 0.3, 0.9, s_max=sm)
        for d in E.ROOTFREE6:
            for sm in (1.0, 6.0):
                put(idx, ds, d, "evade_adaptive", 0.3, 0.9 if ds != "toniot" else 0.2, s_max=sm)
    put(idx, "toniot", "fedavg", "none", 0.0, 0.05, 0.88, task="family")
    put(idx, "toniot", "median", "none", 0.0, 0.05, 0.80, task="family")
    return idx


def test_clear_win_passes_everything():
    res = E.evaluate(scenario(cva_miss=0.10, fl_miss=0.25))
    for k in ("C1", "C2", "C3", "C4", "C5", "C6", "R1", "T1", "T2"):
        assert res[k]["pass"], (k, res[k])


def test_equal_methods_fail_the_superiority_claims():
    res = E.evaluate(scenario(cva_miss=0.20, fl_miss=0.20, nogate_miss=0.20, maj_cva=0.4))
    assert not res["C2"]["pass"] and not res["C3"]["pass"] and not res["C5"]["pass"] and not res["C4"]["pass"]


def test_missing_runs_never_pass():
    from collections import defaultdict
    res = E.evaluate(defaultdict(dict))
    assert not any(res[k]["pass"] for k in ("C1", "C2", "C3", "C4", "C5", "C6", "R1"))


def test_holm_and_wilcoxon_helpers():
    assert E.holm([0.001, 0.2, 0.01]) == [True, False, True]
    assert E.holm([float("nan"), 0.001]) == [False, True]
    a = {i: 0.1 for i in range(10)}; b = {i: 0.3 + 0.01 * i for i in range(10)}
    assert E.paired_less(a, b) < 0.01 and E.paired_less(a, a) == 1.0
    assert np.isnan(E.paired_less({0: 1.0}, {0: 2.0}))
