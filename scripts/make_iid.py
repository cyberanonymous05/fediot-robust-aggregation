"""IID control: pool every client's training rows and redistribute them uniformly at random with the original
client sizes. Val/test rows are untouched. Used to tell a real non-IID effect from an implementation bug.
Usage: python scripts/make_iid.py nbaiot|iot23  -> data/processed/<name>_iid.npz"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
name = sys.argv[1]
z = np.load(ROOT / "data" / "processed" / f"{name}.npz")
n = int(z["n_clients"])
xs = np.concatenate([z[f"c{i}_x_train"] for i in range(n)]); ys = np.concatenate([z[f"c{i}_y_train"] for i in range(n)])
sizes = [len(z[f"c{i}_y_train"]) for i in range(n)]
perm = np.random.default_rng(0).permutation(len(ys))
cuts = np.cumsum(sizes)[:-1]
parts = np.split(perm, cuts)
out = {k: z[k] for k in z.files if "_x_train" not in k and "_y_train" not in k}
for i, idx in enumerate(parts):
    out[f"c{i}_x_train"], out[f"c{i}_y_train"] = xs[idx], ys[idx]
np.savez_compressed(ROOT / "data" / "processed" / f"{name}_iid.npz", **out)
print(name, "iid written", n, "clients")
