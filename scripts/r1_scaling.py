"""Revision R1 (reviewer 1 comment 9): server-side cost of one aggregation call against the number of participating clients m,
the number of model parameters d, and the number of server rows per class n_c. One CPU thread, median of `reps` calls, on
real IoT-23 rows (binary task). Updates: the server update r plus Gaussian noise for honest clients and a scaled -r for 40%
attackers, so that the removal loop of CVA has work to do (the worst case for its O(m^2) evaluations).
Usage: OPENBLAS_NUM_THREADS=1 python3 -I scripts/r1_scaling.py  -> results/tables/r1_scaling.json"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedq import defenses as D, validated as V  # noqa: E402
from fedq.data import load_nbaiot  # noqa: E402
from fedq.fl import get_params, local_train, make_model  # noqa: E402
from fedq.quant import flatten  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import run_r1 as RR  # noqa: E402  (the frozen rule strings)
RULES = {"FedAvg": "fedavg", "FLTrust": "fltrust", "FedGreed": "fedgreed", "CVA-H-F": RR.CVAHF, "CVA-P-F": RR.CVAPF}


def setup(data, hidden, n_c, m, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(data["n_features"], 2, hidden)
    xs = torch.cat([c["x_train"] for c in data["clients"]]); ys = torch.cat([c["y_train"] for c in data["clients"]])
    warm = rng.choice(len(xs), 3000, replace=False)
    local_train(model, xs[warm], ys[warm], 1, 64, 0.2, torch.Generator().manual_seed(1))       # a model past its first round
    glob = flatten(get_params(model))
    idx = np.concatenate([rng.choice(np.where(ys.numpy() == k)[0], n_c, replace=False) for k in (0, 1)])
    x, y = xs[idx], ys[idx]
    before = [p.detach().clone() for p in model.parameters()]
    local_train(model, x, y, 1, 64, 0.2, torch.Generator().manual_seed(2))
    r = flatten(get_params(model)) - glob
    with torch.no_grad():
        for p, b in zip(model.parameters(), before):
            p.copy_(b)
    shapes = [p.shape for p in model.parameters()]
    n_mal = int(0.4 * m)
    u = r[None, :] + rng.normal(0, 1.0, (m, len(r))) * np.linalg.norm(r) / np.sqrt(len(r))
    u[:n_mal] = -3.0 * r[None, :]
    info = {"glob": glob, "shapes": shapes, "root_update": r, "f_frac": 0.2, "noise": np.zeros(m), "ids": np.arange(m), "bits": [4] * m}
    state = {"root_xy": (x.numpy().astype(np.float64), y.numpy())}
    return u, np.full(m, 100.0), info, state, len(r)


def time_rule(name, u, w, info, state, reps):
    fn = (lambda *a: V.get(name)(*a)) if V.needs_root(name) else {"fedavg": D.fedavg, "fltrust": D.fltrust}[name]
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(u, w, dict(info), dict(state)); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e3)


def main():
    torch.set_num_threads(1)
    data = load_nbaiot(task="binary", dataset="iot23")
    base = dict(hidden=(64, 32), n_c=40, m=20)
    sweeps = {"m": [10, 20, 50, 100, 200], "hidden": [(32, 16), (64, 32), (128, 64), (256, 128), (512, 256)], "n_c": [10, 20, 40, 80, 160, 320]}
    out = {"machine": __import__("platform").platform(), "rows": []}
    for factor, values in sweeps.items():
        for v in values:
            cfg = dict(base, **{factor: v})
            u, w, info, state, d = setup(data, cfg["hidden"], cfg["n_c"], cfg["m"])
            row = dict(factor=factor, m=cfg["m"], hidden=list(cfg["hidden"]), n_c=cfg["n_c"], d=d)
            for lab, name in RULES.items():
                reps = 3 if (cfg["m"] >= 100 or d > 100_000) and lab.startswith("CVA") else 5
                row[lab] = time_rule(name, u, w, info, state, reps)
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
    (ROOT / "results" / "tables" / "r1_scaling.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
