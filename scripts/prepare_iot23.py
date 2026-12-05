"""Build the federated IoT-23 benchmark from the labelled Zeek conn.log files.

Usage: python scripts/prepare_iot23.py [--per-class 3000] [--shards 4] [--alpha 1.0]

Same protocol as prepare_nbaiot.py, so results across datasets are comparable:
  * One capture = one infected (or benign) device. Clients = capture x shard.
  * Classes: 0 benign, 1 scan (PartOfAHorizontalPortScan), 2 ddos, 3 c2 (C&C*, HeartBeat,
    Torii, FileDownload), 4 attack (brute-force / other). Binary task = class > 0.
  * Each (capture, class) stream is time-ordered, subsampled with a streaming stride to at
    most --per-class rows, deduplicated in float32 space, split by position 60/20/20 with a
    gap, and val/test rows that also occur in train are dropped.
  * Identity columns (ts, uid, addresses, source port) are never features. Features are
    flow statistics, protocol, connection state, service, history flags and the responder
    port range. Port-23/2323 indicators are kept and the leakage audit reports their AUC.
Captures whose download returned an HTTP error page are skipped and listed in the manifest.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "iot23"
OUT = ROOT / "data" / "processed"

COLS = ["ts", "uid", "orig_h", "orig_p", "resp_h", "resp_p", "proto", "service", "duration", "orig_bytes",
        "resp_bytes", "conn_state", "local_orig", "local_resp", "missed_bytes", "history", "orig_pkts",
        "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "tail"]
CLASSES = ["benign", "scan", "ddos", "c2", "attack"]
STATES = ["S0", "S1", "SF", "REJ", "S2", "S3", "RSTO", "RSTR", "RSTOS0", "RSTRH", "SH", "SHR", "OTH"]
SERVICES = ["dns", "http", "ssh", "dhcp", "irc", "ssl", "ntp"]
HIST = list("ShADadFfRrCcGgTtWwIiQq")
NUM = ["duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts", "orig_ip_bytes", "resp_pkts",
       "resp_ip_bytes"]



PHASE = [0.0]


def _even(n, cap, phase):
    """Evenly spaced subsample of cap rows out of n. phase 0 reproduces the original np.linspace rule exactly; phase 0.5
    (revision R1, second realization) takes the rows half a step later, disjoint from phase 0 whenever n >= 2 cap."""
    if phase == 0:
        return np.linspace(0, n - 1, cap).round().astype(int)
    return np.minimum(np.floor((np.arange(cap) + phase) * n / cap).astype(int), n - 1)

def feature_names():
    return (NUM + [n + "_missing" for n in ("duration", "orig_bytes", "resp_bytes")]
            + ["proto_" + p for p in ("tcp", "udp", "icmp")] + ["state_" + s for s in STATES]
            + ["svc_none", "svc_other"] + ["svc_" + s for s in SERVICES] + ["hist_len"]
            + ["hist_" + h for h in HIST] + ["rport_wellknown", "rport_registered", "rport_ephemeral",
                                             "rport_23", "rport_2323", "rport_80", "rport_443", "rport_53"])


def classify(tail):
    """Map the trailing 'tunnel label detailed-label' field to a class id (-1 = unusable)."""
    ex = tail.str.extract(r"(?i)(malicious|benign)\s*(\S*)")
    lab, det = ex[0].str.capitalize(), ex[1].fillna("")
    cls = pd.Series(-1, index=tail.index)
    cls[lab == "Benign"] = 0
    mal = lab == "Malicious"
    cls[mal] = 4
    cls[mal & det.str.contains("PartOfAHorizontalPortScan") & ~det.str.startswith("C&C")] = 1
    cls[mal & det.str.contains("DDoS")] = 2
    cls[mal & (det.str.startswith("C&C") | det.str.contains("HeartBeat|Torii|FileDownload"))] = 3
    return cls.to_numpy()


def features(df):
    n = len(df)
    num = {c: pd.to_numeric(df[c], errors="coerce") for c in NUM}
    cols = []
    for c in NUM:
        cols.append(np.log1p(num[c].fillna(0).clip(lower=0)).to_numpy())
    for c in ("duration", "orig_bytes", "resp_bytes"):
        cols.append(num[c].isna().to_numpy().astype(float))
    proto = df["proto"].fillna("")
    cols += [(proto == p).to_numpy().astype(float) for p in ("tcp", "udp", "icmp")]
    cs = df["conn_state"].fillna("")
    cols += [(cs == s).to_numpy().astype(float) for s in STATES]
    svc = df["service"].fillna("")
    known = svc.isin(SERVICES)
    cols.append(svc.eq("").to_numpy().astype(float))
    cols.append((~known & svc.ne("")).to_numpy().astype(float))
    cols += [(svc == s).to_numpy().astype(float) for s in SERVICES]
    hist = df["history"].fillna("")
    cols.append(np.log1p(hist.str.len().to_numpy().astype(float)))
    for h in HIST:
        cols.append(np.log1p(hist.str.count(h).to_numpy().astype(float)))
    rp = pd.to_numeric(df["resp_p"], errors="coerce").fillna(-1).to_numpy()
    cols += [((rp >= 0) & (rp < 1024)).astype(float), ((rp >= 1024) & (rp < 49152)).astype(float),
             (rp >= 49152).astype(float)]
    cols += [(rp == p).astype(float) for p in (23, 2323, 80, 443, 53)]
    return np.stack(cols, 1).astype(np.float32)


class Stride:
    """Streaming time-ordered subsample: keeps <= 2*cap rows by doubling the stride."""

    def __init__(self, cap):
        self.cap, self.stride, self.seen, self.rows = cap, 1, 0, []

    def add(self, x):
        idx = self.seen + np.arange(len(x))
        keep = idx % self.stride == 0
        if keep.any():
            self.rows.append(x[keep])
        self.seen += len(x)
        cur = np.concatenate(self.rows) if self.rows else np.zeros((0, x.shape[1]), np.float32)
        while len(cur) > 2 * self.cap:
            cur, self.stride = cur[::2], self.stride * 2
        self.rows = [cur]

    def get(self):
        return self.rows[0] if self.rows else np.zeros((0, 0), np.float32)


def row_hash(x):
    return pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()


def read_capture(path, cap):
    # Deduplicate (float32 feature space) while streaming, before the stride subsample, so the
    # flood classes (millions of near-identical flows) are not reduced to a handful of rows.
    streams = {c: Stride(cap) for c in range(5)}
    seen = {c: np.zeros(0, np.uint64) for c in range(5)}
    counts = np.zeros(5, int)
    with open(path) as fh:  # capture 34-1 separates label and detailed-label by tabs, the others by spaces
        first = next(line for line in fh if not line.startswith("#"))
    names = COLS if first.count("\t") == 20 else COLS[:-1] + ["label", "detail"]
    for ch in pd.read_csv(path, sep="\t", comment="#", names=names, dtype=str, na_values=["-", "(empty)"],
                          chunksize=400_000, on_bad_lines="skip", engine="c"):
        if "tail" not in ch:
            ch["tail"] = ch["label"].fillna("") + " " + ch["detail"].fillna("")
        cls = classify(ch["tail"].fillna(""))
        ok = cls >= 0
        ch, cls = ch[ok], cls[ok]
        if not len(ch):
            continue
        x = features(ch)
        for c in np.unique(cls):
            counts[c] += int((cls == c).sum())
            xc = x[cls == c]
            h = row_hash(xc)
            _, first = np.unique(h, return_index=True)
            first = np.sort(first)
            new = first[~np.isin(h[first], seen[c])]
            if len(new):
                seen[c] = np.union1d(seen[c], h[new])
                streams[c].add(xc[new])
    out = {}
    for c in range(5):
        x = streams[c].get()
        if len(x) == 0:
            continue
        if len(x) > cap:
            x = x[_even(len(x), cap, PHASE[0])]
        out[CLASSES[c]] = x
    return out, {CLASSES[c]: int(counts[c]) for c in range(5) if counts[c]}


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3000)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phase", type=float, default=0.0); ap.add_argument("--name", default="iot23")   # revision R1: new realization
    a = ap.parse_args()
    PHASE[0] = a.phase
    rng = np.random.default_rng(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    devices, skipped, raw_counts, kept_counts = {}, {}, {}, {}
    for p in sorted(RAW.glob("*.conn.log.labeled")):
        name = p.name.replace(".conn.log.labeled", "")
        if p.stat().st_size < 10_000:
            skipped[name] = f"file {p.stat().st_size} bytes (download returned an error page or is empty)"
            continue
        segs, cnt = read_capture(p, a.per_class)
        if not segs:
            skipped[name] = "no labelled rows"
            continue
        devices[name] = segs
        raw_counts[name] = cnt
        kept_counts[name] = {c: len(v) for c, v in segs.items()}
        print(name, "raw", cnt, "kept", kept_counts[name], flush=True)

    split = {}
    for dev, segs in devices.items():
        for c, arr in segs.items():
            n = len(arr)
            i1, i2 = int(0.6 * n), int(0.8 * n)
            g = min(a.gap, max(1, int(0.05 * n)))
            split[(dev, c)] = (arr[:max(i1 - g, 1)], arr[i1:max(i2 - g, i1 + 1)], arr[i2:])

    train_keys = {r.tobytes() for s_ in split.values() for r in s_[0]}
    dropped = {"val": 0, "test": 0}
    for key, (tr, va, te) in list(split.items()):
        kv = np.array([r.tobytes() not in train_keys for r in va], bool)
        kt = np.array([r.tobytes() not in train_keys for r in te], bool)
        dropped["val"] += int((~kv).sum()); dropped["test"] += int((~kt).sum())
        split[key] = (tr, va[kv], te[kt])

    train_all = slog(np.concatenate([s[0] for s in split.values()]).astype(np.float64))
    mu, sd = train_all.mean(0), train_all.std(0) + 1e-6
    assert np.isfinite(mu).all() and np.isfinite(sd).all()

    def prep(x):
        return np.clip((slog(x.astype(np.float64)) - mu) / sd, -10, 10).astype(np.float32)

    cid = {c: i for i, c in enumerate(CLASSES)}
    nf = len(feature_names())
    clients = []
    for dev in devices:
        parts = {k: [[] for _ in range(a.shards)] for k in ("tr", "va", "te")}
        for c in devices[dev]:
            tr, va, te = split[(dev, c)]
            y = cid[c]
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
                rec["x_" + nm] = np.concatenate(xs) if xs else np.zeros((0, nf), np.float32)
                rec["y_" + nm] = np.concatenate(ys) if ys else np.zeros(0, np.int64)
            if len(rec["x_train"]) >= 50:
                clients.append(rec)

    dev_names = sorted(devices)
    arrays = {"n_clients": np.array(len(clients)), "mu": mu, "sd": sd}
    for i, c in enumerate(clients):
        for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test"):
            arrays[f"c{i}_{k}"] = c[k]
        arrays[f"c{i}_device"] = np.array(dev_names.index(c["device"]))
    np.savez_compressed(OUT / f"{a.name}.npz", **arrays)

    h = hashlib.sha256((OUT / f"{a.name}.npz").read_bytes()).hexdigest()
    manifest = {"classes": CLASSES, "features": feature_names(), "devices": dev_names, "skipped": skipped,
                "raw_label_counts": raw_counts, "kept_counts": kept_counts, "n_clients": len(clients),
                "dropped_seen_in_train": dropped, "args": vars(a), "sha256": h,
                "clients_per_device": {d: sum(c["device"] == d for c in clients) for d in dev_names},
                "train_rows": int(sum(len(c["x_train"]) for c in clients)),
                "val_rows": int(sum(len(c["x_val"]) for c in clients)),
                "test_rows": int(sum(len(c["x_test"]) for c in clients))}
    (OUT / f"{a.name}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("n_clients", "train_rows", "val_rows", "test_rows",
                                               "dropped_seen_in_train", "skipped", "sha256")}, indent=2))


if __name__ == "__main__":
    main()
