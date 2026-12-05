import numpy as np
import pytest

from fedq.quant import (flatten, noise_energy, quantize_layer, quantize_update,
                        unflatten)


@pytest.mark.parametrize("bits", [2, 4, 8, 16])
def test_error_at_most_half_step(bits):
    rng = np.random.default_rng(0)
    w = rng.normal(size=(50, 40))
    d, s, _ = quantize_layer(w, bits)
    assert np.abs(d - w).max() <= s / 2 + 1e-12


@pytest.mark.parametrize("bits", [4, 8])
def test_error_variance_close_to_s2_over_12(bits):
    rng = np.random.default_rng(1)
    w = rng.normal(size=(400, 300))
    d, s, _ = quantize_layer(w, bits)
    var = np.mean((d - w) ** 2)
    assert var == pytest.approx(s * s / 12, rel=0.05)


def test_stochastic_rounding_is_unbiased():
    rng = np.random.default_rng(2)
    w = rng.normal(size=20000)
    d, s, _ = quantize_layer(w, 4, np.random.default_rng(3))
    assert abs(np.mean(d - w)) < s * 0.02


def test_float32_passthrough_has_no_step():
    w = np.random.default_rng(4).normal(size=100)
    d, s, nbytes = quantize_layer(w, 32)
    assert s == 0.0 and nbytes == 400
    assert np.allclose(d, w, atol=1e-6)


def test_payload_bytes_match_formula():
    w = np.zeros((10, 10)) + np.arange(100).reshape(10, 10)
    _, _, nb8 = quantize_layer(w, 8)
    _, _, nb4 = quantize_layer(w, 4)
    _, _, nb2 = quantize_layer(w, 2)
    assert nb8 == 100 + 8 and nb4 == 50 + 8 and nb2 == 25 + 8


def test_noise_energy_matches_measured():
    rng = np.random.default_rng(5)
    layers = [rng.normal(size=(200, 100)), rng.normal(size=300)]
    d, steps, _ = quantize_update(layers, [4, 8])
    measured = sum(np.sum((a - b) ** 2) for a, b in zip(d, layers))
    predicted = noise_energy([l.size for l in layers], steps)
    assert measured == pytest.approx(predicted, rel=0.05)


def test_flatten_roundtrip():
    shapes = [(3, 4), (5,), (2, 2)]
    layers = [np.random.default_rng(i).normal(size=s) for i, s in enumerate(shapes)]
    back = unflatten(flatten(layers), shapes)
    assert all(np.array_equal(a, b) for a, b in zip(layers, back))


def test_constant_layer_does_not_divide_by_zero():
    d, s, _ = quantize_layer(np.ones(10), 4)
    assert s == 0.0 and np.allclose(d, 1.0)
