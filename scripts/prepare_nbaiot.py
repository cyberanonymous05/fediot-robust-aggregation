"""Build the federated N-BaIoT benchmark from the raw UCI download.

Usage: python scripts/prepare_nbaiot.py [--per-class 3000] [--shards 6] [--alpha 1.0]

Design (logged as decisions in the tracker):
  * 11 classes: benign + 5 BASHLITE (gafgyt) + 5 Mirai attacks.
  * Rows stay in capture order. Each (device, class) file is subsampled
    systematically (every k-th row) to at most --per-class rows, then split by
    position 60/20/20 into train/val/test with a --gap row buffer between
    segments, so neighbouring (highly correlated) rows never straddle a split.
  * Clients = device x shard. Within a device, each class's training rows are
    divided across shards with Dirichlet(alpha) proportions (smaller alpha =
    more skew). Val/test rows are divided uniformly at random.
  * Features get a signed log transform sign(x)*log1p(|x|) (the HH_jit_* columns
    contain Unix-timestamp-sized spikes from the extractor), then are z-scored
    with training statistics and clipped to [-10, 10].
Devices whose archive entries were incomplete are skipped and listed in the manifest.
"""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "nbaiot" / "ex"
OUT = ROOT / "data" / "processed"

CLASSES = ["benign",
           "gafgyt_combo", "gafgyt_junk", "gafgyt_scan", "gafgyt_tcp", "gafgyt_udp",
           "mirai_ack", "mirai_scan", "mirai_syn", "mirai_udp", "mirai_udpplain"]
CID = {c: i for i, c in enumerate(CLASSES)}


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def sysample(df, cap):
    n = len(df)
    if n <= cap:
        return df.to_numpy(np.float32)
    idx = np.linspace(0, n - 1, cap).round().astype(int)
    return df.iloc[idx].to_numpy(np.float32)


def read_csv(path, cap):
    # Deduplicate in float32 space (the precision used for training): the flood
    # classes gafgyt_tcp/udp hold ~100 distinct vectors among >90k rows.
    df = pd.DataFrame(pd.read_csv(path).to_numpy(np.float32)).drop_duplicates()
    return sysample(df, cap)


def device_files(dev_dir):
    """Yield (class name, array) for every complete file of a device."""
    out = {}
    b = dev_dir / "benign_traffic.csv"
    if b.exists():
        out["benign"] = b
    for fam in ("gafgyt", "mirai"):
        rar = dev_dir / f"{fam}_attacks.rar"
        if rar.exists():
            out[fam] = rar
    return out


def extract_rar(rar, tmp):
    r = subprocess.run(["bsdtar", "-xf", str(rar), "-C", str(tmp)], capture_output=True, text=True)
    return r.returncode == 0, r.stderr.strip()[-200:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3000)
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    devices, skipped, counts = {}, {}, {}
    for dev_dir in sorted(p for p in RAW.iterdir() if p.is_dir()):
        files = device_files(dev_dir)
        segs = {}
        if "benign" in files:
            segs["benign"] = read_csv(files["benign"], a.per_class + 1000)
        for fam in ("gafgyt", "mirai"):
            if fam not in files:
                continue
            with tempfile.TemporaryDirectory() as tmp:
                ok, err = extract_rar(files[fam], tmp)
                got = sorted(Path(tmp).glob("*.csv"))
                if not ok or not got:
                    skipped[f"{dev_dir.name}/{fam}"] = err or "no csv extracted"
                    continue
                for f in got:
                    name = f"{fam}_{f.stem}"
                    if name in CID:
                        segs[name] = read_csv(f, a.per_class)
        attack_classes = [c for c in segs if c != "benign"]
        if "benign" not in segs or not attack_classes:
            skipped[dev_dir.name] = "missing benign or attack data"
            continue
        devices[dev_dir.name] = segs
        counts[dev_dir.name] = {c: len(v) for c, v in segs.items()}
        print(dev_dir.name, counts[dev_dir.name], flush=True)

    # positional split per (device, class) with gaps
    split = {}
    for dev, segs in devices.items():
        for c, arr in segs.items():
            n = len(arr)
            i1, i2 = int(0.6 * n), int(0.8 * n)
            g = min(a.gap, max(1, int(0.05 * n)))  # buffer scales down for tiny classes
            split[(dev, c)] = (arr[:max(i1 - g, 1)], arr[i1:max(i2 - g, i1 + 1)], arr[i2:])

    train_keys = {r.tobytes() for s_ in split.values() for r in s_[0]}
    dropped = {"val": 0, "test": 0}
    for key, (tr, va, te) in list(split.items()):
        keep_va = np.array([r.tobytes() not in train_keys for r in va], bool)
        keep_te = np.array([r.tobytes() not in train_keys for r in te], bool)
        dropped["val"] += int((~keep_va).sum()); dropped["test"] += int((~keep_te).sum())
        split[key] = (tr, va[keep_va], te[keep_te])

    train_all = slog(np.concatenate([s[0] for s in split.values()]).astype(np.float64))
    mu, sd = train_all.mean(0), train_all.std(0) + 1e-6
    assert np.isfinite(mu).all() and np.isfinite(sd).all()

    def prep(x):
        return np.clip((slog(x.astype(np.float64)) - mu) / sd, -10, 10).astype(np.float32)

    clients = []
    for dev in devices:
        parts = {k: [[] for _ in range(a.shards)] for k in ("tr", "va", "te")}
        for c in devices[dev]:
            tr, va, te = split[(dev, c)]
            y = CID[c]
            p = rng.dirichlet(np.full(a.shards, a.alpha))
            cuts = (np.cumsum(p)[:-1] * len(tr)).astype(int)
            for s, chunk in enumerate(np.split(rng.permutation(len(tr)), cuts)):
                parts["tr"][s].append((tr[chunk], y))
            for key, arr in (("va", va), ("te", te)):
                for s, chunk in enumerate(np.array_split(rng.permutation(len(arr)), a.shards)):
                    parts[key][s].append((arr[chunk], y))
        for s in range(a.shards):
            rec = {"device": dev, "shard": s}
            for key, nm in (("tr", "train"), ("va", "val"), ("te", "test")):
                xs = [prep(x) for x, _ in parts[key][s] if len(x)]
                ys = [np.full(len(x), y, np.int64) for x, y in parts[key][s] if len(x)]
                rec["x_" + nm] = np.concatenate(xs) if xs else np.zeros((0, 115), np.float32)
                rec["y_" + nm] = np.concatenate(ys) if ys else np.zeros(0, np.int64)
            if len(rec["x_train"]) >= 50:
                clients.append(rec)

    dev_names = sorted(devices)
    arrays = {"n_clients": np.array(len(clients)), "mu": mu, "sd": sd}
    for i, c in enumerate(clients):
        for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test"):
            arrays[f"c{i}_{k}"] = c[k]
        arrays[f"c{i}_device"] = np.array(dev_names.index(c["device"]))
    np.savez_compressed(OUT / "nbaiot.npz", **arrays)

    h = hashlib.sha256((OUT / "nbaiot.npz").read_bytes()).hexdigest()
    manifest = {"classes": CLASSES, "devices": dev_names, "skipped": skipped, "counts": counts,
                "n_clients": len(clients), "dropped_seen_in_train": dropped, "args": vars(a), "sha256": h,
                "clients_per_device": {d: sum(c["device"] == d for c in clients) for d in dev_names},
                "train_rows": int(sum(len(c["x_train"]) for c in clients)),
                "val_rows": int(sum(len(c["x_val"]) for c in clients)),
                "test_rows": int(sum(len(c["x_test"]) for c in clients))}
    (OUT / "nbaiot_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("n_clients", "train_rows", "val_rows", "test_rows", "dropped_seen_in_train", "sha256")}, indent=2))


if __name__ == "__main__":
    main()
