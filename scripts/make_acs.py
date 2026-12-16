"""Attack-class sharing (ACS): give every client the same small public pool of attack traffic.

A pool of m training rows per ATTACK class (fine labels; never benign rows) is drawn once from the pooled training
data and appended to every client's training set. The pool stands in for shared threat intelligence (attack traffic in
the same feature format, e.g. from honeypots or public captures); benign traffic, the privacy-sensitive part, is never
shared. Validation and test rows are untouched, and pool rows are drawn from training rows only.
Usage: python scripts/make_acs.py iot23 20 50  -> data/processed/iot23_acs20.npz, iot23_acs50.npz"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
name, ms = sys.argv[1], [int(m) for m in sys.argv[2:]]
z = np.load(ROOT / "data" / "processed" / f"{name}.npz")
n = int(z["n_clients"])
xs = np.concatenate([z[f"c{i}_x_train"] for i in range(n)]); ys = np.concatenate([z[f"c{i}_y_train"] for i in range(n)])
for m in ms:
    rng = np.random.default_rng(3000 + m)
    pick = np.concatenate([rng.choice(np.where(ys == k)[0], size=min(m, int((ys == k).sum())), replace=False)
                           for k in np.unique(ys) if k > 0])
    px, py = xs[pick], ys[pick]
    out = {k: z[k] for k in z.files if "_x_train" not in k and "_y_train" not in k}
    for i in range(n):
        out[f"c{i}_x_train"] = np.concatenate([z[f"c{i}_x_train"], px])
        out[f"c{i}_y_train"] = np.concatenate([z[f"c{i}_y_train"], py])
    np.savez_compressed(ROOT / "data" / "processed" / f"{name}_acs{m}.npz", **out)
    print(name, f"acs{m}", "pool rows", len(py), "classes", sorted(set(py.tolist())))
