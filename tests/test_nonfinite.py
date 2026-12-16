"""Tests for the 2026-10-26 fix of DnC and FreqFed (docs/disclosures.md): a diverged update is dropped, and with finite
updates both rules return exactly what the version hashed in docs/freeze_manifest_a4.json returned
(docs/defenses_a4_as_hashed.py.txt)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from fedq import defenses as D

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_loader("defenses_a4_as_hashed", loader=None)
OLD = importlib.util.module_from_spec(_spec)
exec((ROOT / "docs" / "defenses_a4_as_hashed.py.txt").read_text(), OLD.__dict__)
SHAPES = [(6, 8), (8,), (8, 3), (3,)]
DIM = sum(int(np.prod(s)) for s in SHAPES)


def updates(seed, n=20, outliers=4):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=DIM)
    u = base + 0.3 * rng.normal(size=(n, DIM))
    u[:outliers] = -5.0 * base + 0.05 * rng.normal(size=(outliers, DIM))
    return u


def info(u):
    return {"glob": np.full(DIM, 0.1), "shapes": SHAPES, "ids": np.arange(len(u)), "f_frac": 0.2, "noise": np.zeros(len(u))}


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("name", ["dnc", "freqfed"])
def test_unchanged_on_finite_updates(name, seed):
    u = updates(seed)
    new_agg, new_kept = getattr(D, name)(u.copy(), np.ones(len(u)), info(u), {})
    old_agg, old_kept = getattr(OLD, name)(u.copy(), np.ones(len(u)), info(u), {})
    assert np.array_equal(new_agg, old_agg) and np.array_equal(new_kept, old_kept)


@pytest.mark.parametrize("name", ["dnc", "freqfed"])
def test_diverged_updates_dropped(name):
    u = updates(0)
    u[5] = np.nan
    u[6, 3] = np.inf
    agg, kept = getattr(D, name)(u, np.ones(len(u)), info(u), {})
    assert np.isfinite(agg).all() and not kept[5] and not kept[6] and kept.any()


@pytest.mark.parametrize("name", ["dnc", "freqfed"])
def test_all_diverged_gives_zero_update(name):
    u = np.full((20, DIM), np.nan)
    agg, kept = getattr(D, name)(u, np.ones(len(u)), info(u), {})
    assert np.array_equal(agg, np.zeros(DIM))


def test_old_version_crashed_on_diverged_update():
    u = updates(0)
    u[5] = np.nan
    with pytest.raises((np.linalg.LinAlgError, ValueError)):
        OLD.dnc(u, np.ones(len(u)), info(u), {})
    with pytest.raises(ValueError):
        OLD.freqfed(u, np.ones(len(u)), info(u), {})
