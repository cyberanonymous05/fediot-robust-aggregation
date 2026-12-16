"""Single-feature leakage audit for the processed benchmark.

For every feature, fit a one-feature decision stump on the training rows and score
binary (benign vs attack) AUC on the validation rows. A feature that alone
separates the classes almost perfectly is flagged. Also reports exact duplicate
rows shared between train and test.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
NAME = sys.argv[1] if len(sys.argv) > 1 else "nbaiot"
z = np.load(ROOT / "data" / "processed" / f"{NAME}.npz")
n = int(z["n_clients"])
cat = lambda k: np.concatenate([z[f"c{i}_{k}"] for i in range(n)])
xtr, ytr, xva, yva, xte = cat("x_train"), cat("y_train"), cat("x_val"), cat("y_val"), cat("x_test")
btr, bva = (ytr > 0).astype(int), (yva > 0).astype(int)
aucs = []
for j in range(xtr.shape[1]):
    # orientation learned on train, scored on val
    a_tr = roc_auc_score(btr, xtr[:, j]) if xtr[:, j].std() > 0 else 0.5
    s = 1 if a_tr >= 0.5 else -1
    aucs.append(roc_auc_score(bva, s * xva[:, j]) if xva[:, j].std() > 0 else 0.5)
aucs = np.array(aucs)
top = np.argsort(-aucs)[:8]
rows_tr = {r.tobytes() for r in xtr}
dup = sum(r.tobytes() in rows_tr for r in xte) / len(xte)
rep = {"max_single_feature_auc": float(aucs.max()), "n_features_auc_gt_0.99": int((aucs > 0.99).sum()),
       "n_features_auc_gt_0.95": int((aucs > 0.95).sum()), "top_features": [(int(j), float(aucs[j])) for j in top],
       "test_rows_exactly_in_train": float(dup)}
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / f"leakage_audit_{NAME}.json").write_text(json.dumps(rep, indent=2))
print(json.dumps(rep, indent=2))
