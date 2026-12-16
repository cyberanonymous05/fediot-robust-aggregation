"""The Addendum-17 verdict logic on synthetic run records (no real result is read)."""
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_a17 as E17

P, H, F, G = E17.CVAP, E17.CVAH, E17.FL, E17.FG


def put(idx, ds, d, attack, frac, miss, s_max=None, tier="any", f1=0.9):
    key = (ds, "binary", d, attack, round(frac, 3), s_max, tier if attack != "none" else None, 40, 0.0)
    rng = np.random.default_rng(zlib.crc32(f"{ds}|{d}|{attack}|{frac}|{s_max}".encode()))
    for i in range(10):
        idx[key][490 + i] = {"final": {"miss": float(max(0, miss + 0.01 * rng.standard_normal())), "f1": f1}}


def scenario(p, span):
    idx = defaultdict(dict)
    for ds in E17.DS4:
        put(idx, ds, "fedavg", "none", 0.0, 0.05, f1=0.92)
        for d, m in ((P, p), (H, 0.5), (F, 0.5), (G, 0.25)):
            put(idx, ds, d, "none", 0.0, 0.05, f1=0.91)
            for sm in (1.0, 6.0):
                put(idx, ds, d, "evade_adaptive", 0.3, m, s_max=sm, tier="mcu")
            put(idx, ds, d, "evade_tailored", 0.3, m, tier="mcu"); put(idx, ds, d, "evade_gate", 0.3, m, tier="mcu")
            for f in E17.MAJ:
                put(idx, ds, d, "evade_adaptive", f, m, s_max=6.0); put(idx, ds, d, "evade_tailored", f, m); put(idx, ds, d, "evade_gate", f, m)
                if d == P:
                    put(idx, ds, d, "evade_span", f, span)
    return idx


def test_all_pass():
    r = E17.evaluate(scenario(0.2, 0.22))
    assert all(r[k]["pass"] for k in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"))
    assert r["n_seeds"]["iot23@0.5"] == 10


def test_span_attacker_enters_only_cva_p():
    r = E17.evaluate(scenario(0.2, 0.7))
    assert not r["Q1"]["pass"] and not r["Q3"]["pass"] and not r["Q7"]["pass"]
    assert r["Q6"]["pass"]


def test_missing_span_runs_empty_the_family():
    idx = scenario(0.2, 0.2)
    del idx[("iot23", "binary", P, "evade_span", 0.5, None, "any", 40, 0.0)]
    assert E17.family(idx, "iot23", P, 0.5) == {}
