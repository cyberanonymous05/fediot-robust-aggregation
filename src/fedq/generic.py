"""Lightweight non-MLP client models and model-agnostic loss functions for the server-side rules (revision R1, reviewer 1
comment 7). The MLP keeps its NumPy path in validated._ce_rows / projected.row_grads; any other model is evaluated with
torch.func (functional_call + vmap) in float64, so the gate, the projection and the attackers see exactly the same model
the clients train.

Models (both well under 3k parameters for the feature counts used here):
  cnn1d  Conv1d(1,8,5) - ReLU - MaxPool(2) - Conv1d(8,16,3) - ReLU - AdaptiveAvgPool(4) - Linear(64,32) - ReLU - Linear(32,C)
  gru    the feature vector is cut into 8 tokens (zero padded); one GRU layer with 16 hidden units written out with Linear
         layers (vmap-compatible), the last hidden state goes to Linear(16,C)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap


class CNN1D(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.c1 = nn.Conv1d(1, 8, 5, padding=2)
        self.c2 = nn.Conv1d(8, 16, 3, padding=1)
        self.f1 = nn.Linear(64, 32)
        self.f2 = nn.Linear(32, n_out)

    def forward(self, x):
        h = F.max_pool1d(F.relu(self.c1(x.unsqueeze(1))), 2)
        h = F.adaptive_avg_pool1d(F.relu(self.c2(h)), 4).flatten(1)
        return self.f2(F.relu(self.f1(h)))


class TinyGRU(nn.Module):
    def __init__(self, n_in, n_out, tokens=8, hidden=16):
        super().__init__()
        self.L, self.t, self.h = tokens, math.ceil(n_in / tokens), hidden
        self.xg = nn.Linear(self.t, 3 * hidden)
        self.hg = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, n_out)

    def forward(self, x):
        pad = self.L * self.t - x.shape[1]
        xs = F.pad(x, (0, pad)).view(x.shape[0], self.L, self.t)
        h = x.new_zeros(x.shape[0], self.h)
        for s in range(self.L):
            gx, gh = self.xg(xs[:, s]), self.hg(h)
            rx, zx, nx = gx.chunk(3, 1)
            rh, zh, nh = gh.chunk(3, 1)
            r, zt = torch.sigmoid(rx + rh), torch.sigmoid(zx + zh)
            n = torch.tanh(nx + r * nh)
            h = (1 - zt) * n + zt * h
        return self.out(h)


ARCHS = {"cnn1d": CNN1D, "gru": TinyGRU}


def make(arch, n_in, n_out):
    return ARCHS[arch](n_in, n_out)


class Functional:
    """Batched per-row losses and per-row gradients for flat parameter vectors, in the order of model.parameters()."""

    def __init__(self, model):
        self.model = model
        self.names = [n for n, _ in model.named_parameters()]
        self.shapes = [tuple(p.shape) for _, p in model.named_parameters()]
        self.sizes = [int(np.prod(s)) for s in self.shapes]

    def _params(self, theta):
        out, i = {}, 0
        for n, s, k in zip(self.names, self.shapes, self.sizes):
            out[n] = theta[i:i + k].view(s)
            i += k
        return out

    def loss_rows(self, thetas, x, y):
        T = torch.from_numpy(np.ascontiguousarray(np.atleast_2d(thetas), dtype=np.float64))
        X = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
        Y = torch.from_numpy(np.asarray(y)).long()

        def f(theta):
            return F.cross_entropy(functional_call(self.model, self._params(theta), (X,)), Y, reduction="none")

        with torch.no_grad():
            return vmap(f)(T).numpy()

    def row_grads(self, theta, x, y):
        th = torch.from_numpy(np.ascontiguousarray(theta, dtype=np.float64))
        X = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
        Y = torch.from_numpy(np.asarray(y)).long()

        def l1(t, xi, yi):
            return F.cross_entropy(functional_call(self.model, self._params(t), (xi[None],)), yi[None])

        return vmap(grad(l1), in_dims=(None, 0, 0))(th, X, Y).numpy()
