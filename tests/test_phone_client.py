"""The numpy client of Addendum 16 against torch: one SGD step and the wire format."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import deploy_fl as DF
import phone_client as PC
from fedq.fl import make_model


def test_sgd_step_matches_torch():
    torch.manual_seed(0)
    model = make_model(12, 3, (8, 6)).double()
    x = np.random.default_rng(1).normal(size=(32, 12)); y = np.random.default_rng(2).integers(0, 3, 32)
    ps = [p.detach().numpy().copy() for p in model.parameters()]
    layers = [(ps[i], ps[i + 1]) for i in range(0, len(ps), 2)]
    new = PC.sgd_step(layers, x, y, 0.2)
    opt = torch.optim.SGD(model.parameters(), lr=0.2)
    opt.zero_grad(); F.cross_entropy(model(torch.from_numpy(x)), torch.from_numpy(y)).backward(); opt.step()
    for (w, b), (tw, tb) in zip(new, [(a, c) for a, c in zip(list(model.parameters())[::2], list(model.parameters())[1::2])]):
        assert np.allclose(w, tw.detach().numpy(), atol=1e-12) and np.allclose(b, tb.detach().numpy(), atol=1e-12)


def test_wire_format_matches_the_deployment_harness():
    w = np.random.default_rng(3).normal(size=(5, 7)).astype(np.float32)
    for bits in (2, 4, 8, 16):
        buf = PC.pack_layer(w, bits)
        v, step, off = DF.unpack_layer(buf, 0, w.size, "f4")
        assert off == len(buf)
        assert np.abs(v.reshape(w.shape) - w).max() <= step * 0.51 + 1e-6
