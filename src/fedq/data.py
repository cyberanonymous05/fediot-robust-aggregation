"""Load the processed federated benchmark into the dict format used by fl.run."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


TASKS = {  # label maps from the 11 processed classes
    "binary": (2, lambda y: (y > 0).long()),
    "family": (3, lambda y: torch.where(y == 0, 0, torch.where(y <= 5, 1, 2))),
    "multiclass": (11, lambda y: y),
}


IOT23_TASKS = {  # classes: benign, scan, ddos, c2, attack
    "binary": (2, lambda y: (y > 0).long()),
    "behavior": (5, lambda y: y),
}


CICIOT_TASKS = {  # families: benign, ddos, dos, mirai, recon, spoofing, web, bruteforce
    "binary": (2, lambda y: (y > 0).long()),
    "family": (8, lambda y: y),
}


MEDBIOT_TASKS = {  # families: benign, bashlite, mirai, torii
    "binary": (2, lambda y: (y > 0).long()),
    "family": (4, lambda y: y),
}


TONIOT_TASKS = {  # classes: normal, scanning, flood (ddos, dos), web (injection, xss, password, mitm), malware (backdoor, ransomware)
    "binary": (2, lambda y: (y > 0).long()),
    "family": (5, lambda y: y),
}


def load_nbaiot(path=None, root_per_class=80, seed=0, task="family", dataset="nbaiot"):
    tasks = (IOT23_TASKS if dataset.startswith("iot23") else CICIOT_TASKS if dataset.startswith("ciciot")
             else MEDBIOT_TASKS if dataset.startswith("medbiot")
             else TONIOT_TASKS if dataset.startswith("toniot") else TASKS)
    n_classes, relabel = tasks[task]
    z = np.load(path or ROOT / "data" / "processed" / f"{dataset}.npz")
    n = int(z["n_clients"])
    clients = []
    for i in range(n):
        c = {k: torch.from_numpy(z[f"c{i}_{k}"]) for k in
             ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test")}
        for k in ("y_train", "y_val", "y_test"):
            c["yf" + k[1:]] = c[k]                # fine class labels, kept for per-class analysis only
            c[k] = relabel(c[k])
        c["device"] = int(z[f"c{i}_device"])
        clients.append(c)
    fpath = (Path(path).with_name(Path(path).stem + "_fresh.npz") if path else ROOT / "data" / "processed" / f"{dataset}_fresh.npz")
    if fpath.exists():                             # revision R1: fresh-row masks of a second realization (scripts/r1_overlap.py)
        fz = np.load(fpath)
        for i, c in enumerate(clients):
            for part in ("val", "test"):
                c["fresh_" + part] = fz[f"c{i}_{part}"]
    # server-held clean root set (FLTrust): a few rows per class from pooled training data
    rng = np.random.default_rng(seed)
    xs = torch.cat([c["x_train"] for c in clients]); ys = torch.cat([c["y_train"] for c in clients])
    idx = np.concatenate([rng.choice(np.where(ys.numpy() == k)[0], size=min(root_per_class, int((ys == k).sum())), replace=False)
                          for k in np.unique(ys.numpy())])
    # alternative root set: clean rows from ONE device only (a server that owns a single testbed device)
    d0 = clients[0]["device"]
    xd = torch.cat([c["x_train"] for c in clients if c["device"] == d0]); yd = torch.cat([c["y_train"] for c in clients if c["device"] == d0])
    idd = np.concatenate([rng.choice(np.where(yd.numpy() == k)[0], size=min(root_per_class, int((yd == k).sum())), replace=False)
                          for k in np.unique(yd.numpy())])
    return {"clients": clients, "root_single": {"x": xd[idd], "y": yd[idd]}, "dataset": dataset, "n_features": clients[0]["x_train"].shape[1], "n_classes": n_classes, "task": task,
            "root": {"x": xs[idx], "y": ys[idx]}}
