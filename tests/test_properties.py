"""Property tests: invariances every aggregation rule and the quantizer must satisfy."""
import numpy as np
import pytest
from fedq import defenses as D
from fedq.quant import quantize_layer

RULES = dict(fedavg=D.fedavg, median=D.median, trimmed_mean=D.trimmed_mean, multikrum=D.multikrum, bulyan=D.bulyan,
             cclip=D.centered_clipping, rfa=D.geometric_median)


@pytest.fixture
def updates():
    rng = np.random.default_rng(3)
    return rng.normal(size=(20, 50)), np.ones(20) / 20


@pytest.mark.parametrize("name", RULES)
def test_permutation_invariance(name, updates):
    u, w = updates
    perm = np.random.default_rng(5).permutation(len(u))
    a, ka = RULES[name](u, w, {}, {})
    b, kb = RULES[name](u[perm], w[perm], {}, {})
    assert np.allclose(a, b, atol=1e-8)
    assert np.array_equal(np.asarray(ka, bool)[perm], np.asarray(kb, bool))


@pytest.mark.parametrize("name", RULES)
def test_identical_updates_are_a_fixed_point(name):
    v = np.random.default_rng(1).normal(size=30)
    u = np.tile(v, (20, 1))
    agg, _ = RULES[name](u, np.ones(20) / 20, {}, {})
    assert np.allclose(agg, v, atol=1e-6)


@pytest.mark.parametrize("name", ["median", "trimmed_mean", "multikrum", "bulyan", "cclip", "rfa"])
def test_robust_rules_bound_a_single_huge_outlier(name, updates):
    u, w = updates
    clean, _ = RULES[name](u, w, {}, {})
    u2 = u.copy(); u2[0] = 1e6
    agg, _ = RULES[name](u2, w, {}, {})
    assert np.linalg.norm(agg - clean) < 5.0          # FedAvg would move by ~5e4


def test_fedavg_is_not_robust(updates):
    u, w = updates
    u2 = u.copy(); u2[0] = 1e6
    assert np.linalg.norm(D.fedavg(u2, w, {}, {})[0] - D.fedavg(u, w, {}, {})[0]) > 1e4


@pytest.mark.parametrize("bits", [2, 4, 8, 16])
def test_quantization_error_within_half_step(bits):
    w = np.random.default_rng(0).normal(size=500)
    q, step, _ = quantize_layer(w, bits)
    assert np.abs(q - w).max() <= step / 2 + 1e-9


def test_quantization_is_idempotent():
    w = np.random.default_rng(0).normal(size=200)
    q, _, _ = quantize_layer(w, 4)
    q2, _, _ = quantize_layer(q, 4)
    assert np.allclose(q, q2)
