"""The Addendum-18 verdict logic on synthetic run records (no real result is read)."""
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_a17 as A
import eval_a18 as E18


def put(idx, ds, d, attack, frac, miss, f1, s_max=None, tier="any"):
    key = (ds, "binary", d, attack, round(frac, 3), s_max, tier if attack != "none" else None, 40, 0.0)
    rng = np.random.default_rng(zlib.crc32(f"{ds}|{d}|{attack}|{frac}|{s_max}".encode()))
    for i in range(10):
        idx[key][490 + i] = {"final": {"miss": float(max(0, miss + 0.01 * rng.standard_normal())), "f1": f1, "fpr": 0.1}}


def scenario(rule_miss, rule_f1, so_miss=0.2, so_f1=0.8):
    idx = defaultdict(dict)
    for ds in A.DS4:
        put(idx, ds, "fedavg", "none", 0.0, 0.05, 0.92)
        put(idx, ds, E18.SO, "none", 0.0, so_miss, so_f1)
        for d in A.RULES:
            put(idx, ds, d, "none", 0.0, 0.05, rule_f1)
            for sm in (1.0, 6.0):
                put(idx, ds, d, "evade_adaptive", 0.3, rule_miss, rule_f1, s_max=sm, tier="mcu")
            put(idx, ds, d, "evade_tailored", 0.3, rule_miss, rule_f1, tier="mcu"); put(idx, ds, d, "evade_gate", 0.3, rule_miss, rule_f1, tier="mcu")
            for f in A.MAJ:
                put(idx, ds, d, "evade_adaptive", f, rule_miss, rule_f1, s_max=6.0); put(idx, ds, d, "evade_tailored", f, rule_miss, rule_f1); put(idx, ds, d, "evade_gate", f, rule_miss, rule_f1)
                if d == A.CVAP:
                    put(idx, ds, d, "evade_span", f, rule_miss, rule_f1)
    return idx


def test_rules_better_than_server_pass():
    r = E18.evaluate(scenario(0.1, 0.9))
    assert all(r[k]["pass"] for k in ("S1", "S2", "S3", "S4"))
    assert r["n_seeds"]["iot23"] == 10


def test_rules_worse_than_server_fail():
    r = E18.evaluate(scenario(0.4, 0.7))
    assert not any(r[k]["pass"] for k in ("S1", "S2", "S3", "S4"))


def test_s3_needs_a_margin():
    r = E18.evaluate(scenario(0.1, 0.81))
    assert not r["S3"]["pass"] and r["S4"]["pass"]


def test_family_f1_takes_the_minimum():
    idx = scenario(0.1, 0.9)
    key = ("iot23", "binary", A.CVAP, "evade_span", 0.5, None, "any", 40, 0.0)
    for s in idx[key]:
        idx[key][s]["final"]["f1"] = 0.3
    assert abs(E18.evaluate(idx)["majority_f1"]["iot23@0.5"][A.CVAP] - 0.3) < 1e-9
