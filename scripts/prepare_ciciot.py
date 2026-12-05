"""Build the federated CICIoT2023 benchmark from the per-pcap feature CSVs (mirror bencorn/CIC-IoT-2023, folder CSV/CSV).

Usage: python3 -I scripts/prepare_ciciot.py [--per-class 3000] [--benign 20000] [--clients 40] [--alpha 0.5]

Source facts (verified on the downloaded files): 39 numeric feature columns, no label column; the label is the attack
folder name (one folder per traffic type, 33 attacks + benign), as in the dataset's directory layout. This is NOT the
46-feature merged release described in the paper; provenance and differences are recorded in the manifest.
Protocol (same as prepare_nbaiot / prepare_iot23 where applicable):
  * Each class stream (all rows of that folder, files concatenated in name order) is deduplicated in float32 space
    BEFORE a deterministic evenly-spaced subsample to --per-class rows (--benign for benign), split by position
    60/20/20 with a gap, and val/test rows that also occur in train are dropped.
  * Features: signed log1p then train z-scores (clipped to +-10).
  * There is no device identifier, so heterogeneity is created by a documented rule: for each class, rows of train, val
    and test are split over --clients clients with proportions drawn from Dirichlet(alpha) (label-skew partition).
  * Families (task 'family'): benign, ddos, dos, mirai, recon, spoofing, web (sql, xss, command injection, backdoor,
    uploading, browser hijacking), bruteforce (dictionary). Task 'binary' = family > 0.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ciciot" / "CSV" / "CSV"
OUT = ROOT / "data" / "processed"
FAMILIES = ["benign", "ddos", "dos", "mirai", "recon", "spoofing", "web", "bruteforce"]



PHASE = [0.0]


def _even(n, cap, phase):
    """Evenly spaced subsample of cap rows out of n. phase 0 reproduces the original np.linspace rule exactly; phase 0.5
    (revision R1, second realization) takes the rows half a step later, disjoint from phase 0 whenever n >= 2 cap."""
    if phase == 0:
        return np.linspace(0, n - 1, cap).round().astype(int)
    return np.minimum(np.floor((np.arange(cap) + phase) * n / cap).astype(int), n - 1)

def family(folder):
    if folder.startswith("Benign"): return 0
    if folder.startswith("DDoS"): return 1
    if folder.startswith("DoS"): return 2
    if folder.startswith("Mirai"): return 3
    if folder.startswith("Recon") or folder == "VulnerabilityScan": return 4
    if folder in ("DNS_Spoofing", "MITM-ArpSpoofing"): return 5
    if folder == "DictionaryBruteForce": return 7
    if folder in ("SqlInjection", "XSS", "CommandInjection", "Backdoor_Malware", "Uploading_Attack", "BrowserHijacking"): return 6
    raise ValueError(folder)


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3000); ap.add_argument("--benign", type=int, default=20000)
    ap.add_argument("--clients", type=int, default=40); ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--gap", type=int, default=30); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phase", type=float, default=0.0); ap.add_argument("--name", default="ciciot")   # revision R1: new realization
    a = ap.parse_args()
    PHASE[0] = a.phase
    rng = np.random.default_rng(a.seed)
    classes = sorted(p.name for p in RAW.iterdir() if p.is_dir())
    streams, raw_counts, feat = {}, {}, None
    for c in classes:
        files = sorted((RAW / c).glob("*.csv"))
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        feat = feat or list(df.columns)
        assert list(df.columns) == feat, (c, "schema differs between folders")
        x = df.to_numpy(np.float32)
        x = x[np.isfinite(x).all(1)]
        raw_counts[c] = len(x)
        _, first = np.unique(pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy(), return_index=True)
        x = x[np.sort(first)]
        cap = a.benign if c.startswith("Benign") else a.per_class
        if len(x) > cap:
            x = x[_even(len(x), cap, PHASE[0])]
        streams[c] = x
        print(c, "raw", raw_counts[c], "kept", len(x), flush=True)
    split = {}
    for c, arr in streams.items():
        n = len(arr); i1, i2 = int(0.6 * n), int(0.8 * n); g = min(a.gap, max(1, int(0.05 * n)))
        split[c] = (arr[:max(i1 - g, 1)], arr[i1:max(i2 - g, i1 + 1)], arr[i2:])
    train_keys = {r.tobytes() for s in split.values() for r in s[0]}
    dropped = {"val": 0, "test": 0}
    for c, (tr, va, te) in list(split.items()):
        kv = np.array([r.tobytes() not in train_keys for r in va], bool); kt = np.array([r.tobytes() not in train_keys for r in te], bool)
        dropped["val"] += int((~kv).sum()); dropped["test"] += int((~kt).sum())
        split[c] = (tr, va[kv], te[kt])
    train_all = slog(np.concatenate([s[0] for s in split.values()]).astype(np.float64))
    mu, sd = train_all.mean(0), train_all.std(0) + 1e-6
    prep = lambda x: np.clip((slog(x.astype(np.float64)) - mu) / sd, -10, 10).astype(np.float32)
    K, nf = a.clients, len(feat)
    parts = {k: [[] for _ in range(K)] for k in ("tr", "va", "te")}
    for c, (tr, va, te) in split.items():
        y = family(c); p = rng.dirichlet(np.full(K, a.alpha))
        for key, arr in (("tr", tr), ("va", va), ("te", te)):
            cuts = (np.cumsum(p)[:-1] * len(arr)).astype(int)
            for k, chunk in enumerate(np.split(rng.permutation(len(arr)), cuts)):
                parts[key][k].append((arr[chunk], y))
    arrays, kept = {"mu": mu, "sd": sd}, 0
    for k in range(K):
        rec = {}
        for key, nm in (("tr", "train"), ("va", "val"), ("te", "test")):
            xs = [prep(x) for x, _ in parts[key][k] if len(x)]; ys = [np.full(len(x), y, np.int64) for x, y in parts[key][k] if len(x)]
            rec["x_" + nm] = np.concatenate(xs) if xs else np.zeros((0, nf), np.float32)
            rec["y_" + nm] = np.concatenate(ys) if ys else np.zeros(0, np.int64)
        if len(rec["x_train"]) < 50:
            continue
        for nm, v in rec.items():
            arrays[f"c{kept}_{nm}"] = v
        arrays[f"c{kept}_device"] = np.array(0)
        kept += 1
    arrays["n_clients"] = np.array(kept)
    np.savez_compressed(OUT / f"{a.name}.npz", **arrays)
    man = {"features": feat, "classes": classes, "families": FAMILIES, "raw_counts": raw_counts, "kept": {c: len(v) for c, v in streams.items()},
           "dropped_seen_in_train": dropped, "n_clients": kept, "args": vars(a), "sha256": hashlib.sha256((OUT / f"{a.name}.npz").read_bytes()).hexdigest(),
           "source": "Hugging Face mirror bencorn/CIC-IoT-2023, CSV/CSV/<attack>/*.csv subset (87 files, 1.3 GB); original: Neto et al. 2023, 10.3390/s23135941",
           "train_rows": int(sum(len(arrays[f'c{i}_y_train']) for i in range(kept))), "val_rows": int(sum(len(arrays[f'c{i}_y_val']) for i in range(kept))),
           "test_rows": int(sum(len(arrays[f'c{i}_y_test']) for i in range(kept)))}
    (OUT / f"{a.name}_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: man[k] for k in ("n_clients", "train_rows", "val_rows", "test_rows", "dropped_seen_in_train", "sha256")}, indent=2))


if __name__ == "__main__":
    main()
