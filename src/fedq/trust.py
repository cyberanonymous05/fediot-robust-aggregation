"""Noise-aware Bayesian trust aggregation.

Server-side only: clients never report a trust score.

For each client i the server holds the dequantized update u_i and the exact
expected quantization energy q_i = sum_l n_l * s_l^2 / 12 (from the bit-widths
and layer scales it assigned/received). It measures the squared distance to a
robust reference m (coordinate-wise median):

    D_i = ||u_i - m||^2          (naive score; inflated by quantization noise)
    r_i = D_i - q_i              (noise-corrected score)

r_i is standardized across clients with the median and MAD, giving z_i.
Likelihoods: benign z ~ N(0,1) (one-sided), attack z ~ N(mu_a, sd_a).
The prior comes from a Beta(alpha, beta) reputation with forgetting lambda.
A per-client CUSUM catches slow, persistent drift.
"""
from __future__ import annotations

import numpy as np

MAD_SCALE = 1.4826


class NoiseAwareTrust:
    def __init__(self, tau=0.5, lam=0.9, mu_a=4.0, sd_a=3.0, cusum_k=1.0,
                 cusum_h=8.0, clip_factor=2.0, noise_aware=True, n_clients=0, latch=True, max_excl=0.0):
        self.tau, self.lam = tau, lam
        self.mu_a, self.sd_a = mu_a, sd_a
        self.cusum_k, self.cusum_h = cusum_k, cusum_h
        self.clip_factor = clip_factor
        self.noise_aware = noise_aware
        self.latch, self.max_excl = latch, max_excl      # v2: no permanent flags, cap on exclusions per round
        self.alpha = np.ones(n_clients)
        self.beta = np.ones(n_clients)
        self.cusum = np.zeros(n_clients)
        self.flagged = np.zeros(n_clients, bool)

    def scores(self, u, noise):
        """Standardized deviation z_i. With noise_aware=True the expected
        quantization energy q_i is subtracted (mean correction) and each
        client's scale is widened by the variance the rounding error adds:

            D_i = ||h_i + e_i||^2 = ||h_i||^2 + 2<h_i, e_i> + ||e_i||^2
            Var(2<h,e>) ~ 4 H q_i / d,   Var(||e||^2) ~ 0.8 q_i^2 / d

        (H = typical honest ||h||^2, d = dimension, e_i uniform rounding error).
        The honest spread s_h comes from the lower-noise half of the clients so
        low-bit attackers cannot inflate it.
        """
        n, d = u.shape
        ref = np.median(u, axis=0)
        D = ((u - ref) ** 2).sum(1)
        if not self.noise_aware:
            med = np.median(D)
            mad = np.median(np.abs(D - med)) * MAD_SCALE + 1e-12
            return (D - med) / mad
        r = D - noise
        med = np.median(r)
        H = max(med, 0.0)
        low = noise <= np.median(noise)
        base = r[low]
        s_h = np.median(np.abs(base - np.median(base))) * MAD_SCALE + 1e-12
        s2 = s_h ** 2 + 4.0 * H * noise / d + 0.8 * noise ** 2 / d
        return (r - med) / np.sqrt(s2)

    def posterior_benign(self, z, prior):
        zp = np.maximum(z, 0.0)  # only large positive deviations are suspicious
        lb = 2.0 * np.exp(-0.5 * zp ** 2) / np.sqrt(2 * np.pi)
        la = np.exp(-0.5 * ((zp - self.mu_a) / self.sd_a) ** 2) / (self.sd_a * np.sqrt(2 * np.pi))
        return prior * lb / (prior * lb + (1 - prior) * la + 1e-300)

    def aggregate(self, u, w, ids, noise):
        """u: (n,d) dequantized updates, ids: client indices, noise: (n,) q_i."""
        z = self.scores(u, noise)
        prior = self.alpha[ids] / (self.alpha[ids] + self.beta[ids])
        T = self.posterior_benign(z, prior)
        # CUSUM on standardized scores
        self.cusum[ids] = np.maximum(0.0, self.cusum[ids] + z - self.cusum_k)
        slow = self.cusum[ids] > self.cusum_h
        if self.latch:
            self.flagged[ids] |= slow
            T = np.where(self.flagged[ids], 0.0, T)
        else:                                            # v2: a flag lasts one round and resets the statistic
            T = np.where(slow, 0.0, T)
            self.cusum[ids[slow]] = 0.0
        # reputation update with forgetting
        self.alpha[ids] = self.lam * self.alpha[ids] + T
        self.beta[ids] = self.lam * self.beta[ids] + (1 - T)
        kept = T >= self.tau
        if self.max_excl > 0 and (~kept).mean() > self.max_excl:
            n_ex = int(np.floor(self.max_excl * len(T)))
            kept = np.ones(len(T), bool)
            kept[np.argsort(-z)[:n_ex]] = False          # exclude only the most extreme n_ex clients
            T = np.where(kept, np.maximum(T, self.tau), 0.0)
        if not kept.any():
            kept = T >= np.max(T) - 1e-12
        # clip norms to clip_factor * median norm of kept clients, then trust-weighted mean
        nrm = np.linalg.norm(u, axis=1) + 1e-12
        cap = self.clip_factor * np.median(nrm[kept])
        us = u * np.minimum(1.0, cap / nrm)[:, None]
        wt = np.asarray(w, float) * T * kept
        agg = (wt[:, None] * us).sum(0) / wt.sum()
        return agg, kept, T, z
