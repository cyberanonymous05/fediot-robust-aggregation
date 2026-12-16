"""Validation-only hyperparameter sweep for clean FedAvg (mixed precision default tiers), 3 seeds.
Picks one setting per dataset/task; the choice is frozen before any robustness grid or test run."""
import itertools, json, sys
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedq.data import load_nbaiot  # noqa: E402
from fedq.fl import Config, run  # noqa: E402

TASKS = [("nbaiot", "family"), ("nbaiot", "binary"), ("iot23", "binary"), ("iot23", "behavior")]
GRID = list(itertools.product((0.01, 0.05, 0.1, 0.2), (1, 2, 5), (40, 100), ((64, 32), (128, 64))))
DATA = {}


def job(a):
    ds, task, lr, ep, rounds, hid, seed = a
    if (ds, task) not in DATA:
        DATA[(ds, task)] = load_nbaiot(task=task, dataset=ds)
    r = run(Config(dataset=ds, seed=seed, lr=lr, local_epochs=ep, rounds=rounds, hidden=hid), DATA[(ds, task)])
    return dict(ds=ds, task=task, lr=lr, ep=ep, rounds=rounds, hid=list(hid), seed=seed, f1=r["final"]["f1"])


if __name__ == "__main__":
    jobs = [(ds, t, *g, s) for ds, t in TASKS for g in GRID for s in range(3)]
    print(len(jobs), "runs", flush=True)
    with Pool(9) as p:
        res = p.map(job, jobs, chunksize=4)
    (ROOT / "results" / "hparam_sweep.json").write_text(json.dumps(res))
    for ds, t in TASKS:
        rows = {}
        for r in res:
            if (r["ds"], r["task"]) == (ds, t):
                rows.setdefault((r["lr"], r["ep"], r["rounds"], tuple(r["hid"])), []).append(r["f1"])
        best = sorted(rows.items(), key=lambda kv: -np.mean(kv[1]))[:3]
        default = rows[(0.05, 2, 40, (64, 32))]
        print(f"{ds}/{t}: default {np.mean(default):.4f}; top3:", [(k, round(float(np.mean(v)), 4)) for k, v in best], flush=True)
