from dataclasses import replace

import numpy as np

from fedq.fl import Config, run
from synth import make_data

DATA = make_data()
BASE = Config(rounds=15, clients_per_round=15, local_epochs=1, lr=0.05, hidden=(32,), seed=1)


def test_same_seed_replays_identically():
    a = run(BASE, DATA); b = run(BASE, DATA)
    assert a["final"]["f1"] == b["final"]["f1"]
    assert a["bytes_up"] == b["bytes_up"]


def test_clean_training_learns():
    r = run(BASE, DATA)
    assert r["final"]["f1"] > 0.7


def test_fedavg_is_hurt_by_sign_flip_and_robust_rules_recover():
    atk = replace(BASE, attack="sign_flip", mal_frac=0.3, rounds=20)
    f_avg = run(atk, DATA)["final"]["f1"]
    f_med = run(replace(atk, defense="median"), DATA)["final"]["f1"]
    f_nat = run(replace(atk, defense="nat"), DATA)
    assert f_avg < 0.6
    assert f_med > f_avg + 0.15
    assert f_nat["final"]["f1"] > f_avg + 0.15
    assert f_nat["mal_tpr"] > 0.7


def test_bytes_follow_bit_width():
    a = run(replace(BASE, uniform_bits=8, rounds=3), DATA)["bytes_up"]
    b = run(replace(BASE, uniform_bits=4, rounds=3), DATA)["bytes_up"]
    assert 1.8 < a / b < 2.1


def test_label_flip_and_other_attacks_run():
    for atk in ("label_flip", "gaussian", "ipm", "alie", "min_max", "noise_cover"):
        r = run(replace(BASE, attack=atk, mal_frac=0.2, rounds=3, defense="nat"), DATA)
        assert np.isfinite(r["final"]["f1"])
