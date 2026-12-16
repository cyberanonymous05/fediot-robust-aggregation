"""Out-of-distribution attack-class sharing: the shared pool comes from devices that are not clients.

A seeded random set of source devices (natural groups: IoT-23 captures, MedBIoT device-deployment groups) is removed
from the federation; their attack training rows become the threat-intelligence pool. Writes, for --m rows per attack
class:  <name>_red.npz        clients of the remaining devices, no sharing;
        <name>_red_acsin<m>    the same clients plus a pool drawn from their own (pooled) training rows;
        <name>_red_acsood<m>   the same clients plus a pool drawn from the held-out devices' attack rows.
Validation and test rows of held-out devices are dropped with them, so all three files share one test set.
MedBIoT holds out one random group per botnet campaign (three groups), so that the pool covers every family.
Usage: python3 -I scripts/make_ood.py iot23 --hold 3 [--m 20] [--seed 7]"""
import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def pool(xs, ys, m, rng):
    pick = [rng.choice(np.where(ys == k)[0], size=min(m, int((ys == k).sum())), replace=False) for k in np.unique(ys) if k > 0]
    pick = np.concatenate(pick) if pick else np.zeros(0, int)
    return xs[pick], ys[pick]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--hold", type=int, default=3); ap.add_argument("--m", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    z = np.load(ROOT / "data" / "processed" / f"{a.name}.npz")
    n = int(z["n_clients"])
    dev = np.array([int(z[f"c{i}_device"]) for i in range(n)])
    rng = np.random.default_rng(a.seed)
    if a.name.startswith("medbiot"):                        # one group per botnet campaign, so the pool covers every family
        import json
        groups = json.loads((ROOT / "data" / "processed" / "medbiot_manifest.json").read_text())["groups"]
        camps = sorted({g.split("/")[0] for g in groups})
        held = np.sort([rng.choice([j for j, g in enumerate(groups) if g.startswith(c + "/")]) for c in camps])
    else:
        held = np.sort(rng.choice(np.unique(dev), size=a.hold, replace=False))
    keep = [i for i in range(n) if dev[i] not in held]
    src = [i for i in range(n) if dev[i] in held]
    cat = lambda ids, k: np.concatenate([z[f"c{i}_{k}"] for i in ids])
    ox, oy = cat(src, "x_train"), cat(src, "y_train")
    ix, iy = cat(keep, "x_train"), cat(keep, "y_train")
    variants = {"red": None, f"red_acsin{a.m}": pool(ix, iy, a.m, np.random.default_rng(4000 + a.m)),
                f"red_acsood{a.m}": pool(ox, oy, a.m, np.random.default_rng(5000 + a.m))}
    for tag, pl in variants.items():
        out = {"n_clients": np.array(len(keep)), "mu": z["mu"], "sd": z["sd"]}
        for j, i in enumerate(keep):
            for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test", "device"):
                out[f"c{j}_{k}"] = z[f"c{i}_{k}"]
            if pl is not None:
                out[f"c{j}_x_train"] = np.concatenate([z[f"c{i}_x_train"], pl[0]])
                out[f"c{j}_y_train"] = np.concatenate([z[f"c{i}_y_train"], pl[1]])
        np.savez_compressed(ROOT / "data" / "processed" / f"{a.name}_{tag}.npz", **out)
        print(a.name, tag, "clients", len(keep), "held-out devices", held.tolist(),
              "pool classes", (sorted(set(pl[1].tolist())) if pl is not None else "-"), "pool rows", (len(pl[1]) if pl is not None else 0))


if __name__ == "__main__":
    main()
