"""Small synthetic federated dataset for simulator tests (not used for any result)."""
import numpy as np
import torch


def make_data(n_clients=30, n_features=20, n_classes=4, n_train=300, n_test=100, seed=0, skew=2):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_classes, n_features)) * 2.0
    clients = []
    for c in range(n_clients):
        cls = rng.choice(n_classes, size=skew, replace=False)

        def sample(n):
            y = np.where(rng.random(n) < 0.8, rng.choice(cls, size=n), rng.integers(0, n_classes, size=n))
            x = centers[y] + rng.normal(size=(n, n_features))
            return torch.tensor(x, dtype=torch.float32), torch.tensor(y)

        xt, yt = sample(n_train); xe, ye = sample(n_test)
        clients.append({"x_train": xt, "y_train": yt, "x_val": xe, "y_val": ye, "x_test": xe, "y_test": ye})
    ry = rng.integers(0, n_classes, size=200)
    root = {"x": torch.tensor(centers[ry] + rng.normal(size=(200, n_features)), dtype=torch.float32), "y": torch.tensor(ry)}
    return {"clients": clients, "n_features": n_features, "n_classes": n_classes, "root": root}
