"""Gate G1: centralized and federated clean baselines on validation data."""
import json, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.data import load_nbaiot
from fedq.fl import Config, make_model, run

TASK = sys.argv[1] if len(sys.argv) > 1 else 'family'
DS = sys.argv[2] if len(sys.argv) > 2 else 'nbaiot'
data = load_nbaiot(task=TASK, dataset=DS)
NC = data['n_classes']
out = {}
# centralized MLP on pooled training data, 3 seeds
cent = []
x = torch.cat([c["x_train"] for c in data["clients"]]); y = torch.cat([c["y_train"] for c in data["clients"]])
xv = torch.cat([c["x_val"] for c in data["clients"]]); yv = torch.cat([c["y_val"] for c in data["clients"]])
for seed in range(3):
    torch.manual_seed(seed); m = make_model(data['n_features'], NC, (64, 32)); opt = torch.optim.SGD(m.parameters(), lr=0.05)
    for ep in range(10):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 64):
            idx = perm[i:i + 64]; opt.zero_grad(); F.cross_entropy(m(x[idx]), y[idx]).backward(); opt.step()
    with torch.no_grad(): p = m(xv).argmax(1).numpy()
    cent.append(f1_score(yv.numpy(), p, average="macro"))
out["centralized_macroF1_val"] = [float(v) for v in cent]
print("centralized", np.round(cent, 4), flush=True)
# FedAvg, uniform fp32 (bits=32) and uniform INT8, clean
for name, bits in (("fedavg_fp32", 32), ("fedavg_int8", 8)):
    r = []
    for seed in range(3):
        t = time.time()
        res = run(Config(seed=seed, rounds=40, uniform_bits=bits, dataset=DS), data)
        r.append(res["final"]["f1"]); print(name, seed, round(res["final"]["f1"], 4), f"{time.time()-t:.0f}s", flush=True)
    out[name + "_macroF1_val"] = r
Path("results").mkdir(exist_ok=True)
json.dump(out, open(f"results/g1_baselines_{TASK}.json" if DS == "nbaiot" else f"results/g1_baselines_{DS}_{TASK}.json", "w"), indent=2)
