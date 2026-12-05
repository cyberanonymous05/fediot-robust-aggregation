"""Build the federated MedBIoT benchmark from the byte-range slices of the fine-grained structured CSVs
(scripts/download_medbiot.py; official TalTech server; Guerra-Manzanares et al., ICISSP 2020).

Usage: python3 -I scripts/prepare_medbiot.py [--per-class 3000] [--shards 3] [--alpha 1.0]

Same protocol as prepare_iot23.py, so results across datasets are comparable:
  * A natural client group is one device type during one botnet deployment (file names <campaign>_<leg|mal>_..._<device>):
    3 campaigns (BashLite, Mirai, Torii) x device types (fan, light, lock, switch; Torii also raspberry1/2) = 14 groups.
    Clients = group x shard. Every group holds benign traffic and the malware of its own campaign only.
  * Classes: 0 benign (leg), 1 BashLite, 2 Mirai, 3 Torii (mal, C&C and spreading phases). Binary task = class > 0.
  * Each (group, file) stream keeps file order (slices are evenly spaced in the file and concatenated in order), is
    deduplicated in float32 space, subsampled evenly to at most --per-class rows, split by position 60/20/20 with a gap,
    and val/test rows that also occur in any training stream are dropped.
  * 100 Kitsune features (MI_dir, HH, HH_jit, HpHp at five decay windows), signed log1p then train z-scores.
"""
import argparse, hashlib, io, json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "medbiot"
OUT = ROOT / "data" / "processed"
CLASSES = ["benign", "bashlite", "mirai", "torii"]
NAME = re.compile(r"^(bashlite|mirai|torii)_(leg|mal)(?:_(CC|spread))?_([a-z0-9]+)$")



PHASE = [0.0]


def _even(n, cap, phase):
    """Evenly spaced subsample of cap rows out of n. phase 0 reproduces the original np.linspace rule exactly; phase 0.5
    (revision R1, second realization) takes the rows half a step later, disjoint from phase 0 whenever n >= 2 cap."""
    if phase == 0:
        return np.linspace(0, n - 1, cap).round().astype(int)
    return np.minimum(np.floor((np.arange(cap) + phase) * n / cap).astype(int), n - 1)

def read_slices(stem, header):
    """Concatenate the slices of one file in order; drop the partial first and last line of every slice."""
    parts = []
    for p in sorted(RAW.glob(stem + ".s*.csv"), key=lambda q: int(q.suffixes[-2][2:])):
        lines = p.read_bytes().split(b"\n")
        body = [l for l in lines[1:-1] if l.count(b",") == len(header) - 1]     # line 0: header (s0) or partial
        if body:
            parts.append(pd.read_csv(io.BytesIO(b"\n".join(body)), header=None, names=header, dtype=np.float64))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=header)


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3000); ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phase", type=float, default=0.0); ap.add_argument("--name", default="medbiot")   # revision R1: new realization
    a = ap.parse_args()
    PHASE[0] = a.phase
    rng = np.random.default_rng(a.seed)
    man_dl = json.loads((RAW / "manifest.json").read_text())
    header = (RAW / "torii_mal_lock.s0.csv").read_bytes().split(b"\n")[0].decode().strip().split(",")
    assert len(header) == 100, len(header)
    streams, raw_counts = {}, {}
    for rec in sorted(man_dl["files"], key=lambda r: r["file"]):
        stem = rec["file"][:-4]
        camp, kind, phase, dev = NAME.match(stem).groups()
        h0 = (RAW / f"{stem}.s0.csv").read_bytes().split(b"\n")[0].decode().strip().split(",")
        assert h0 == header, (stem, "schema differs")
        x = read_slices(stem, header).to_numpy(np.float32)
        x = x[np.isfinite(x).all(1)]
        raw_counts[stem] = len(x)
        _, first = np.unique(pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy(), return_index=True)
        x = x[np.sort(first)]
        if len(x) > a.per_class:
            x = x[_even(len(x), a.per_class, PHASE[0])]
        y = 0 if kind == "leg" else CLASSES.index(camp)
        streams[(f"{camp}/{dev}", stem)] = (x, y)
        print(stem, "raw", raw_counts[stem], "kept", len(x), flush=True)
    split = {}
    for key, (arr, y) in streams.items():
        n = len(arr); i1, i2 = int(0.6 * n), int(0.8 * n); g = min(a.gap, max(1, int(0.05 * n)))
        split[key] = (arr[:max(i1 - g, 1)], arr[i1:max(i2 - g, i1 + 1)], arr[i2:], y)
    train_keys = {r.tobytes() for s in split.values() for r in s[0]}
    dropped = {"val": 0, "test": 0}
    for key, (tr, va, te, y) in list(split.items()):
        kv = np.array([r.tobytes() not in train_keys for r in va], bool); kt = np.array([r.tobytes() not in train_keys for r in te], bool)
        dropped["val"] += int((~kv).sum()); dropped["test"] += int((~kt).sum())
        split[key] = (tr, va[kv], te[kt], y)
    train_all = slog(np.concatenate([s[0] for s in split.values()]).astype(np.float64))
    mu, sd = train_all.mean(0), train_all.std(0) + 1e-6
    prep = lambda x: np.clip((slog(x.astype(np.float64)) - mu) / sd, -10, 10).astype(np.float32)
    groups = sorted({g for g, _ in split})
    clients = []
    for grp in groups:
        parts = {k: [[] for _ in range(a.shards)] for k in ("tr", "va", "te")}
        for (g, stem), (tr, va, te, y) in split.items():
            if g != grp:
                continue
            p = rng.dirichlet(np.full(a.shards, a.alpha))
            cuts = (np.cumsum(p)[:-1] * len(tr)).astype(int)
            for s, chunk in enumerate(np.split(rng.permutation(len(tr)), cuts)):
                parts["tr"][s].append((tr[chunk], y))
            for key, arr in (("va", va), ("te", te)):
                for s, chunk in enumerate(np.array_split(rng.permutation(len(arr)), a.shards)):
                    parts[key][s].append((arr[chunk], y))
        for s in range(a.shards):
            rec = {"group": grp, "shard": s}
            for key, nm in (("tr", "train"), ("va", "val"), ("te", "test")):
                xs = [prep(x) for x, _ in parts[key][s] if len(x)]; ys = [np.full(len(x), y, np.int64) for x, y in parts[key][s] if len(x)]
                rec["x_" + nm] = np.concatenate(xs) if xs else np.zeros((0, 100), np.float32)
                rec["y_" + nm] = np.concatenate(ys) if ys else np.zeros(0, np.int64)
            if len(rec["x_train"]) >= 50:
                clients.append(rec)
    arrays = {"n_clients": np.array(len(clients)), "mu": mu, "sd": sd}
    for i, c in enumerate(clients):
        for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test"):
            arrays[f"c{i}_{k}"] = c[k]
        arrays[f"c{i}_device"] = np.array(groups.index(c["group"]))
    np.savez_compressed(OUT / f"{a.name}.npz", **arrays)
    man = {"classes": CLASSES, "features": header, "groups": groups, "raw_counts": raw_counts,
           "kept": {s: len(v[0]) for (_, s), v in streams.items()}, "dropped_seen_in_train": dropped, "n_clients": len(clients),
           "clients_per_group": {g: sum(c["group"] == g for c in clients) for g in groups}, "args": vars(a),
           "sha256": hashlib.sha256((OUT / f"{a.name}.npz").read_bytes()).hexdigest(),
           "source": man_dl["source"], "retrieved": man_dl["retrieved"], "slices_per_file": man_dl["K"], "slice_bytes": man_dl["chunk"],
           "train_rows": int(sum(len(c["y_train"]) for c in clients)), "val_rows": int(sum(len(c["y_val"]) for c in clients)),
           "test_rows": int(sum(len(c["y_test"]) for c in clients)),
           "class_rows_train": {CLASSES[k]: int(sum((c["y_train"] == k).sum() for c in clients)) for k in range(4)}}
    (OUT / f"{a.name}_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: man[k] for k in ("n_clients", "train_rows", "val_rows", "test_rows", "class_rows_train", "dropped_seen_in_train", "sha256")}, indent=2))


if __name__ == "__main__":
    main()
