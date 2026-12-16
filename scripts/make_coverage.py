"""Class-coverage intervention: move every training row of one class onto a random minority of clients.

For a target class k, the training rows of k (pooled over all clients) are redistributed over a random subset holding
--share of the clients (in proportion to those clients' sizes); every other row stays where it is, and validation and
test rows are untouched. Only the coverage of class k changes, so a change in how a defense treats class k can be
attributed to coverage. Usage: python scripts/make_coverage.py ciciot 1 3 4 [--share 0.3]
-> data/processed/ciciot_cov<k>.npz"""
import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("classes", nargs="+", type=int); ap.add_argument("--share", type=float, default=0.3)
    a = ap.parse_args()
    z = np.load(ROOT / "data" / "processed" / f"{a.name}.npz")
    n = int(z["n_clients"])
    for k in a.classes:
        rng = np.random.default_rng(2000 + k)
        holders = np.sort(rng.choice(n, size=max(1, int(round(a.share * n))), replace=False))
        out = {key: z[key] for key in z.files if "_x_train" not in key and "_y_train" not in key}
        moved_x, keep = [], {}
        for i in range(n):
            x, y = z[f"c{i}_x_train"], z[f"c{i}_y_train"]
            m = y == k
            moved_x.append(x[m]); keep[i] = (x[~m], y[~m])
        mx = np.concatenate(moved_x)
        sizes = np.array([len(keep[i][1]) for i in holders], float)
        cuts = (np.cumsum(sizes / sizes.sum())[:-1] * len(mx)).astype(int)
        parts = dict(zip(holders, np.split(rng.permutation(len(mx)), cuts)))
        for i in range(n):
            x, y = keep[i]
            if i in parts:
                x = np.concatenate([x, mx[parts[i]]]); y = np.concatenate([y, np.full(len(parts[i]), k, y.dtype)])
            out[f"c{i}_x_train"], out[f"c{i}_y_train"] = x, y
        np.savez_compressed(ROOT / "data" / "processed" / f"{a.name}_cov{k}.npz", **out)
        print(a.name, f"cov{k}", "holders", len(holders), "rows moved", len(mx))


if __name__ == "__main__":
    main()
