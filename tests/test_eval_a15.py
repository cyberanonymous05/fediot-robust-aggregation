"""The Addendum-15 verdict logic on synthetic run records (no real result is read)."""
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_a15 as E15

H, S, N, F, G = E15.CVAH, E15.CVAS, E15.NOGATE, E15.FL, E15.FG


def put(idx, ds, d, attack, frac, miss, s_max=None):
    key = (ds, "binary", d, attack, round(frac, 3), s_max, "any", 40, 0.0)
    rng = np.random.default_rng(zlib.crc32(f"{ds}|{d}|{attack}|{frac}".encode()))
    for i in range(10):
        idx[key][470 + i] = {"final": {"miss": float(max(0, miss + 0.01 * rng.standard_normal()))}}


def scenario(miss):
    idx = defaultdict(dict)
    for ds in E15.DS4:
        for f in E15.MAJ:
            for d, (scaled, gate) in miss.items():
                put(idx, ds, d, "evade_adaptive", f, scaled, s_max=6.0)
                put(idx, ds, d, "evade_tailored", f, scaled)
                put(idx, ds, d, "evade_gate", f, gate)
    return idx


def test_all_pass_when_cva_h_holds():
    r = E15.evaluate(scenario({H: (0.15, 0.2), S: (0.2, 0.25), N: (0.4, 0.4), F: (0.5, 0.5), G: (0.2, 0.2)}))
    assert all(r[k]["pass"] for k in ("P1", "P2", "P3", "P4", "P5"))
    assert r["n_seeds"]["iot23@0.5"] == 10


def test_gate_attacker_enters_the_worst_case():
    r = E15.evaluate(scenario({H: (0.1, 0.6), S: (0.2, 0.25), N: (0.65, 0.65), F: (0.7, 0.7), G: (0.2, 0.2)}))
    assert not r["P2"]["pass"] and not r["P4"]["pass"] and not r["P5"]["pass"]
    assert r["P1"]["pass"]


def test_no_gate_margin_and_missing_runs():
    r = E15.evaluate(scenario({H: (0.3, 0.3), S: (0.3, 0.3), N: (0.33, 0.33), F: (0.5, 0.5), G: (0.3, 0.3)}))
    assert not r["P3"]["pass"]
    idx = scenario({H: (0.1, 0.1), S: (0.2, 0.2), N: (0.4, 0.4), F: (0.5, 0.5), G: (0.2, 0.2)})
    del idx[("iot23", "binary", H, "evade_gate", 0.5, None, "any", 40, 0.0)]
    assert E15.family(idx, "iot23", H, 0.5) == {}
