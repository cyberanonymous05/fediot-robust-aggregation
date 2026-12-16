"""Heterogeneity dose-response data: for each client replace a fraction lam of its training rows by rows drawn
uniformly from the pooled training set (client sizes kept). lam=0 is the capture split, lam=1 is the IID re-partition
of make_iid.py (up to the random draw). Val/test rows are untouched.
Usage: python scripts/make_mix.py iot23 25 50 75  -> data/processed/iot23_mix25.npz ..."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
name, pcts = sys.argv[1], [int(p) for p in sys.argv[2:]]
z = np.load(ROOT / "data" / "processed" / f"{name}.npz")
n = int(z["n_clients"])
xs = np.concatenate([z[f"c{i}_x_train"] for i in range(n)]); ys = np.concatenate([z[f"c{i}_y_train"] for i in range(n)])
for pct in pcts:
    rng = np.random.default_rng(1000 + pct)
    out = {k: z[k] for k in z.files if "_x_train" not in k and "_y_train" not in k}
    for i in range(n):
        x, y = z[f"c{i}_x_train"].copy(), z[f"c{i}_y_train"].copy()
        k = int(round(len(y) * pct / 100))
        pos = rng.choice(len(y), size=k, replace=False)
        src = rng.choice(len(ys), size=k, replace=False)
        x[pos], y[pos] = xs[src], ys[src]
        out[f"c{i}_x_train"], out[f"c{i}_y_train"] = x, y
    np.savez_compressed(ROOT / "data" / "processed" / f"{name}_mix{pct}.npz", **out)
    print(name, f"mix{pct}", "written")
