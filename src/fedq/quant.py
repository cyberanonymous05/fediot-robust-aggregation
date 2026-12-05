"""Per-layer uniform quantization of client updates.

A client update is a list of tensors (one per layer). Each layer gets its own
bit-width. Deterministic rounding to a uniform grid of 2^b - 1 steps has
error variance close to s^2 / 12 per element (s = step size), which the
server can compute from the bit-widths and scales it already receives.
"""
from __future__ import annotations

import numpy as np

SUPPORTED_BITS = (2, 4, 8, 16, 32)


def quantize_layer(w: np.ndarray, bits: int, rng: np.random.Generator | None = None):
    """Return (dequantized array, step size s, payload bytes).

    bits == 32 is passed through unchanged (step 0). With `rng`, rounding is
    stochastic (unbiased); otherwise it is deterministic nearest.
    """
    w = np.asarray(w, dtype=np.float64)
    if bits >= 32:
        return w.astype(np.float32).astype(np.float64), 0.0, w.size * 4
    lo, hi = float(w.min()), float(w.max())
    levels = (1 << bits) - 1
    if hi == lo:
        return np.full_like(w, lo), 0.0, _payload_bytes(w.size, bits)
    s = (hi - lo) / levels
    x = (w - lo) / s
    if rng is None:
        q = np.rint(x)
    else:
        floor = np.floor(x)
        q = floor + (rng.random(x.shape) < (x - floor))
    q = np.clip(q, 0, levels)
    return q * s + lo, s, _payload_bytes(w.size, bits)


def _payload_bytes(n: int, bits: int) -> int:
    """Packed payload plus two float32 values (min, step) per layer."""
    return (n * bits + 7) // 8 + 8


def quantize_update(layers, bits_per_layer, rng: np.random.Generator | None = None):
    """Quantize every layer. Returns (dequantized layers, steps, total bytes)."""
    out, steps, nbytes = [], [], 0
    for w, b in zip(layers, bits_per_layer):
        d, s, nb = quantize_layer(w, b, rng)
        out.append(d)
        steps.append(s)
        nbytes += nb
    return out, steps, nbytes


def noise_energy(sizes, steps, stochastic: bool = False) -> float:
    """Expected squared L2 quantization error, sum_l n_l * s_l^2 / 12.

    Stochastic rounding variance is up to s^2/4 per element; the average over
    a uniform fractional part is s^2/6, which is used here.
    """
    c = 1.0 / 6.0 if stochastic else 1.0 / 12.0
    return float(sum(n * s * s * c for n, s in zip(sizes, steps)))


def flatten(layers) -> np.ndarray:
    return np.concatenate([np.asarray(l).ravel() for l in layers])


def unflatten(vec: np.ndarray, shapes):
    out, i = [], 0
    for sh in shapes:
        n = int(np.prod(sh))
        out.append(vec[i:i + n].reshape(sh))
        i += n
    return out
