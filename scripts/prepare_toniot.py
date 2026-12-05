"""Build the federated TON_IoT network benchmark (fifth dataset, out of sample for the coverage account).

Usage: python3 -I scripts/prepare_toniot.py [--per-class 3000] [--shards 3] [--alpha 1.0] [--min-rows 2000]

Source: TON_IoT 'train_test_network' flows (Moustafa 2021, UNSW), as hosted by the Hugging Face mirror codymlewis/TON_IoT_network
(third-party mirror; 211,043 Zeek-style connection records, 10 labelled types). Same protocol as prepare_iot23.py where the data allow:
  * Clients = victim device (dst_ip with at least --min-rows records; the rest form one 'misc' group) x shard.
  * Classes (fine labels, also the family task): 0 normal, 1 scanning, 2 flood (ddos, dos), 3 web (injection, xss, password, mitm),
    4 malware (backdoor, ransomware). Binary task = class > 0.
  * Identity columns (addresses, source port) and all application-layer text fields (dns/ssl/http strings, weird_*) are never
    features. Features are flow statistics, protocol, connection state, service and the responder-port range.
  * Each (device, class) stream is deduplicated in float32 feature space, subsampled to at most --per-class rows, split 60/20/20,
    and val/test rows that also occur in train are dropped.
DIFFERENCE from the other datasets: the file carries no timestamp, so the 60/20/20 split is a stratified random split with a fixed
seed, not a positional split with a gap. Rows of one attack burst can therefore sit on both sides of a split; the leakage audit
(max single-feature AUC, train/test duplicates) is reported and the limitation must be stated wherever the dataset is used.
"""
import argparse, hashlib, json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "toniot" / "ton_network.csv"
OUT = ROOT / "data" / "processed"
CLASSES = ["normal", "scanning", "flood", "web", "malware"]
MAP = {"normal": 0, "scanning": 1, "ddos": 2, "dos": 2, "injection": 3, "xss": 3, "password": 3, "mitm": 3, "backdoor": 4, "ransomware": 4}
NUM = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes"]
STATES = ["S0", "S1", "SF", "REJ", "S2", "S3", "RSTO", "RSTR", "RSTOS0", "RSTRH", "SH", "SHR", "OTH"]
SERVICES = ["dns", "http", "ssh", "ssl", "ftp"]
PORTS = [80, 443, 53, 22, 21, 445, 139, 1883, 502]


def feature_names():
    return (NUM + ["proto_" + p for p in ("tcp", "udp", "icmp")] + ["state_" + s for s in STATES]
            + ["svc_none", "svc_other"] + ["svc_" + s for s in SERVICES]
            + ["dport_wellknown", "dport_registered", "dport_ephemeral"] + [f"dport_{p}" for p in PORTS])


def features(df):
    cols = [np.log1p(pd.to_numeric(df[c], errors="coerce").fillna(0).clip(lower=0)).to_numpy() for c in NUM]
    proto = df["proto"].fillna("").astype(str)
    cols += [(proto == p).to_numpy().astype(float) for p in ("tcp", "udp", "icmp")]
    cs = df["conn_state"].fillna("").astype(str)
    cols += [(cs == s).to_numpy().astype(float) for s in STATES]
    svc = df["service"].fillna("-").astype(str)
    none = svc.isin(["-", ""])
    cols += [none.to_numpy().astype(float), (~none & ~svc.isin(SERVICES)).to_numpy().astype(float)]
    cols += [(svc == s).to_numpy().astype(float) for s in SERVICES]
    dp = pd.to_numeric(df["dst_port"], errors="coerce").fillna(-1).to_numpy()
    cols += [((dp >= 0) & (dp < 1024)).astype(float), ((dp >= 1024) & (dp < 49152)).astype(float), (dp >= 49152).astype(float)]
    cols += [(dp == p).astype(float) for p in PORTS]
    return np.stack(cols, 1).astype(np.float32)


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3000); ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--min-rows", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phase", type=float, default=0.0); ap.add_argument("--name", default="toniot")   # revision R1: new realization
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    df = pd.read_csv(RAW, low_memory=False)
    df = df[df["type"].isin(MAP)].reset_index(drop=True)
    y_all = df["type"].map(MAP).to_numpy()
    vc = df["dst_ip"].value_counts()
    big = set(vc[vc >= a.min_rows].index)
    dev = np.where(df["dst_ip"].isin(big), df["dst_ip"], "misc")
    x_all = features(df)
    devices, raw_counts, kept_counts = {}, {}, {}
    for d in sorted(set(dev)):
        segs, cnt = {}, {}
        for c in range(len(CLASSES)):
            m = (dev == d) & (y_all == c)
            if not m.any():
                continue
            cnt[CLASSES[c]] = int(m.sum())
            x = x_all[m]
            _, first = np.unique(pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy(), return_index=True)
            x = x[np.sort(first)]
            x = x[rng.permutation(len(x))][:a.per_class]
            if len(x) >= 10:
                segs[CLASSES[c]] = x
        if segs:
            devices[d], raw_counts[d], kept_counts[d] = segs, cnt, {k: len(v) for k, v in segs.items()}
            print(d, "raw", cnt, "kept", kept_counts[d], flush=True)

    split = {}
    for d, segs in devices.items():
        for c, arr in segs.items():
            n = len(arr); i1, i2 = int(0.6 * n), int(0.8 * n)
            split[(d, c)] = (arr[:i1], arr[i1:i2], arr[i2:])
    train_keys = {r.tobytes() for s_ in split.values() for r in s_[0]}
    dropped = {"val": 0, "test": 0}
    for key, (tr, va, te) in list(split.items()):
        kv = np.array([r.tobytes() not in train_keys for r in va], bool)
        kt = np.array([r.tobytes() not in train_keys for r in te], bool)
        dropped["val"] += int((~kv).sum()); dropped["test"] += int((~kt).sum())
        split[key] = (tr, va[kv], te[kt])
    train_all = slog(np.concatenate([s_[0] for s_ in split.values()]).astype(np.float64))
    mu, sd = train_all.mean(0), train_all.std(0) + 1e-6
    prep = lambda x: np.clip((slog(x.astype(np.float64)) - mu) / sd, -10, 10).astype(np.float32)

    cid, nf, clients = {c: i for i, c in enumerate(CLASSES)}, len(feature_names()), []
    for d in devices:
        parts = {k: [[] for _ in range(a.shards)] for k in ("tr", "va", "te")}
        for c in devices[d]:
            tr, va, te = split[(d, c)]
            p = rng.dirichlet(np.full(a.shards, a.alpha))
            cuts = (np.cumsum(p)[:-1] * len(tr)).astype(int)
            for s, chunk in enumerate(np.split(rng.permutation(len(tr)), cuts)):
                parts["tr"][s].append((tr[chunk], cid[c]))
            for key, arr in (("va", va), ("te", te)):
                for s, chunk in enumerate(np.array_split(rng.permutation(len(arr)), a.shards)):
                    parts[key][s].append((arr[chunk], cid[c]))
        for s in range(a.shards):
            rec = {"device": d}
            for key, nm in (("tr", "train"), ("va", "val"), ("te", "test")):
                xs = [prep(x) for x, _ in parts[key][s] if len(x)]
                ys = [np.full(len(x), y, np.int64) for x, y in parts[key][s] if len(x)]
                rec["x_" + nm] = np.concatenate(xs) if xs else np.zeros((0, nf), np.float32)
                rec["y_" + nm] = np.concatenate(ys) if ys else np.zeros(0, np.int64)
            if len(rec["x_train"]) >= 50:
                clients.append(rec)
    names = sorted(devices)
    arrays = {"n_clients": np.array(len(clients)), "mu": mu, "sd": sd}
    for i, c in enumerate(clients):
        for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test"):
            arrays[f"c{i}_{k}"] = c[k]
        arrays[f"c{i}_device"] = np.array(names.index(c["device"]))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{a.name}.npz", **arrays)
    man = {"classes": CLASSES, "features": feature_names(), "devices": names, "n_clients": len(clients), "raw_label_counts": raw_counts,
           "kept_counts": kept_counts, "dropped_seen_in_train": dropped, "args": vars(a), "split": "stratified random 60/20/20 (no timestamp)",
           "sha256": hashlib.sha256((OUT / f"{a.name}.npz").read_bytes()).hexdigest(),
           "train_rows": int(sum(len(c["x_train"]) for c in clients)), "val_rows": int(sum(len(c["x_val"]) for c in clients)),
           "test_rows": int(sum(len(c["x_test"]) for c in clients))}
    (OUT / f"{a.name}_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: man[k] for k in ("n_clients", "train_rows", "val_rows", "test_rows", "dropped_seen_in_train", "sha256")}, indent=2))


if __name__ == "__main__":
    main()
