"""Client heterogeneity of a federated partition, measured on honest local updates along a clean FedAvg trajectory.

The trajectory is the clean FedAvg run of fl.run (mixed precision, same seeds and random streams), replicated here so
that every client's update can be computed at checkpoint rounds. Statistics (all from training data only):
  kappa      = mean_i ||u_i - u_bar||^2 / ||u_bar||^2 over ALL clients' unquantized updates from the current global
               model (u_bar = unweighted mean), at rounds 10, 20, ..., 100; median over rounds.
  kappa_srv  = the same ratio from the 20 dequantized updates the server receives in that round, after subtracting the
               expected quantization noise ((1 - 1/n) * mean q_i, q_i from the known bit-widths): what a server can
               estimate without extra communication.
  zeta_share = mean_i ||g_i - g_bar||^2 / mean_i ||g_i||^2 with g_i the FULL-BATCH gradient of client i's training loss at
               the current global model (no SGD noise): the share of gradient energy that is client-specific, 0 for
               identical clients, 1 when client gradients cancel. This is the (normalized) heterogeneity constant of
               the Byzantine lower bounds (zeta^2 of Karimireddy et al. 2022; G^2 of Allouah et al. 2023).
  zeta_ratio = mean_i ||g_i - g_bar||^2 / ||g_bar||^2 (the same numerator relative to the mean gradient).
  zeta_rel   = the numerator of zeta_share divided by the same quantity for a random re-partition of the pooled
               training rows into clients of the same sizes, at the same model: heterogeneity in excess of what
               finite client samples alone produce (1 = as homogeneous as a random split).
  label_tv   = mean total-variation distance between each client's training label distribution and the pooled one.
Usage: python3 -I scripts/heterogeneity.py <dataset> [<dataset> ...] [--seeds 300,301,302] [--task binary]
       -> results/heterogeneity/<dataset>_<task>.json"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import run_grid as rg
from fedq import defenses as D
from fedq.fl import (Config, assign_tiers, evaluate, flatten, get_params, local_train, make_model, noise_energy,
                     quantize_update, set_params, stream, unflatten)

OUT = ROOT / "results" / "heterogeneity"
CHECK = set(range(10, 101, 10))


def ratio(u, q=None):
    ub = u.mean(0)
    disp = float(((u - ub) ** 2).sum(1).mean())
    if q is not None:
        disp -= (1 - 1 / len(u)) * float(np.mean(q))
    return max(disp, 0.0) / (float(ub @ ub) + 1e-30)


def full_grads(model, clients, glob):
    out = []
    for c in clients:
        set_params(model, glob); model.zero_grad()
        F.cross_entropy(model(c["x_train"]), c["y_train"]).backward()
        out.append(np.concatenate([p.grad.detach().numpy().astype(np.float64).ravel() for p in model.parameters()]))
    return np.stack(out)


def zeta(g):
    gb = g.mean(0)
    num = float(((g - gb) ** 2).sum(1).mean())
    return num / (float((g ** 2).sum(1).mean()) + 1e-30), num / (float(gb @ gb) + 1e-30)


def trajectory(cfg, data):
    """Clean FedAvg exactly as fl.run (defense fedavg, attack none, deterministic quantization)."""
    sel_rng, tier_rng = stream(cfg.seed, 3), stream(cfg.seed, 1)
    torch.manual_seed(cfg.seed)
    n = len(data["clients"])
    model = make_model(data["n_features"], data["n_classes"], cfg.hidden)
    shapes = [p.shape for p in model.parameters()]; sizes = [int(np.prod(s)) for s in shapes]
    glob = get_params(model)
    tiers = assign_tiers(n, cfg.tier_mix, tier_rng)
    bits_of = {t: [cfg.uniform_bits or cfg.tier_bits[t]] * len(shapes) for t in set(tiers)}
    stream(cfg.seed, 2)                                   # attacker stream unused in clean runs (kept for clarity)
    out = {"kappa": [], "kappa_srv": [], "zeta_share": [], "zeta_ratio": [], "zeta_rel": [], "round": []}
    pool_x = torch.cat([c["x_train"] for c in data["clients"]]); pool_y = torch.cat([c["y_train"] for c in data["clients"]])
    perm = torch.from_numpy(np.random.default_rng(12345).permutation(len(pool_y)))
    cuts = np.cumsum([0] + [len(c["y_train"]) for c in data["clients"]])
    shuffled = [{"x_train": pool_x[perm[a:b]], "y_train": pool_y[perm[a:b]]} for a, b in zip(cuts[:-1], cuts[1:])]
    for r in range(cfg.rounds):
        ids = np.sort(sel_rng.choice(n, size=min(cfg.clients_per_round, n), replace=False))
        recv = glob
        raw, w = [], []
        for i in ids:
            c = data["clients"][i]
            set_params(model, recv)
            gen = torch.Generator().manual_seed(int(cfg.seed) * 1_000_003 + r * 1009 + int(i))
            local_train(model, c["x_train"], c["y_train"], cfg.local_epochs, cfg.batch_size, cfg.lr, gen)
            raw.append(flatten([a - b for a, b in zip(get_params(model), recv)])); w.append(len(c["x_train"]))
        raw = np.stack(raw)
        deq, noise = [], []
        for j, i in enumerate(ids):
            lay, steps, _ = quantize_update(unflatten(raw[j], shapes), bits_of[tiers[i]], None)
            deq.append(flatten(lay)); noise.append(noise_energy(sizes, steps))
        deq, noise = np.stack(deq), np.array(noise)
        if r + 1 in CHECK:
            allu = []
            for i, c in enumerate(data["clients"]):
                set_params(model, glob)
                gen = torch.Generator().manual_seed(7_777_777 + int(cfg.seed) * 1009 + r * 101 + i)
                local_train(model, c["x_train"], c["y_train"], cfg.local_epochs, cfg.batch_size, cfg.lr, gen)
                allu.append(flatten([a - b for a, b in zip(get_params(model), glob)]))
            out["kappa"].append(ratio(np.stack(allu))); out["kappa_srv"].append(ratio(deq, noise)); out["round"].append(r + 1)
            g = full_grads(model, data["clients"], glob); gi = full_grads(model, shuffled, glob)
            zs, zr = zeta(g); out["zeta_share"].append(zs); out["zeta_ratio"].append(zr)
            out["zeta_rel"].append(float(((g - g.mean(0)) ** 2).sum(1).mean() / (((gi - gi.mean(0)) ** 2).sum(1).mean() + 1e-30)))
        agg, _ = D.fedavg(deq, np.array(w, float))
        glob = [g + d for g, d in zip(glob, unflatten(agg, shapes))]
    set_params(model, glob)
    out["final"] = evaluate(model, data, tiers, cfg.eval_split)
    return out


def label_tv(data):
    ys = [c["y_train"].numpy() for c in data["clients"]]
    k = data["n_classes"]
    pooled = np.bincount(np.concatenate(ys), minlength=k) / sum(len(y) for y in ys)
    return float(np.mean([0.5 * np.abs(np.bincount(y, minlength=k) / len(y) - pooled).sum() for y in ys]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+"); ap.add_argument("--seeds", default="300,301,302"); ap.add_argument("--task", default="binary")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        data = rg.get_data(a.task, ds)
        rec = {"dataset": ds, "task": a.task, "n_clients": len(data["clients"]), "label_tv": label_tv(data), "seeds": {}}
        t0 = time.time()
        for s in [int(x) for x in a.seeds.split(",")]:
            meta, _ = rg.mk(ds, a.task, "mixed", s, "test", defense="fedavg", attack="none", mal_frac=0.0)
            meta = {k: v for k, v in meta.items() if k != "bits_setting"}
            rec["seeds"][s] = trajectory(Config(**meta), data)
        ks = [np.median(v["kappa"]) for v in rec["seeds"].values()]; kv = [np.median(v["kappa_srv"]) for v in rec["seeds"].values()]
        rec["kappa"], rec["kappa_srv"] = float(np.mean(ks)), float(np.mean(kv))
        for k in ("zeta_share", "zeta_ratio", "zeta_rel"):
            rec[k] = float(np.mean([np.median(v[k]) for v in rec["seeds"].values()]))
        (OUT / f"{ds}_{a.task}.json").write_text(json.dumps(rec, indent=1, default=float))
        print(ds, a.task, f"kappa={rec['kappa']:.2f} zeta_share={rec['zeta_share']:.3f} zeta_ratio={rec['zeta_ratio']:.2f} zeta_rel={rec['zeta_rel']:.2f} tv={rec['label_tv']:.3f}",
              f"f1={np.mean([v['final']['f1'] for v in rec['seeds'].values()]):.4f}", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
