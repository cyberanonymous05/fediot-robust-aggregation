"""Revision R1: how much of the second data realization (r2) was already used by the first (r1), and which r2 rows are fresh?
Re-runs each builder in memory with both settings and records the raw feature rows that reach the normalisation step (first
call: all training rows; later calls: per-client chunks, of which rows outside the training set are validation/test rows).
A row of r2 is fresh if its raw feature vector occurs in no split of r1. To mark fresh rows in the stored r2 file, every raw
r1 row is normalised exactly as the r2 builder normalises (r2 training statistics, clip +-10, float32), so identical raw rows
give bitwise identical stored rows. Writes data/processed/<ds>_r2_fresh.npz (c<i>_val, c<i>_test boolean masks) and
results/tables/r1_overlap.json. Temporary dataset files are deleted.
Usage: nice python3 -I scripts/r1_overlap.py [datasets...]"""
import hashlib, importlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SETTINGS = {"r1": ["--seed", "0"], "r2": ["--seed", "1", "--phase", "0.5"]}
BUILDERS = {"toniot": "prepare_toniot", "medbiot": "prepare_medbiot", "ciciot": "prepare_ciciot", "iot23": "prepare_iot23"}
H = lambda r: hashlib.sha1(r.tobytes()).digest()


def capture(mod_name, args):
    mod = importlib.import_module(mod_name)
    calls = []
    orig = mod.slog

    def slog(x):
        calls.append(np.array(x, dtype=np.float64, copy=True))
        return orig(x)
    mod.slog = slog
    old_argv = sys.argv
    sys.argv = [mod_name, *args, "--name", "tmp_overlap_" + mod_name]
    try:
        mod.main()
    finally:
        sys.argv, mod.slog = old_argv, orig
    for p in (ROOT / "data" / "processed").glob("tmp_overlap_*"):
        p.unlink()
    train = calls[0]
    rest = np.concatenate(calls[1:])
    th = {H(r) for r in train}
    ev = rest[[H(r) not in th for r in rest]]
    return train, ev, orig


def main():
    names = sys.argv[1:] or list(BUILDERS)
    path = ROOT / "results" / "tables" / "r1_overlap.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for ds in names:
        mod = BUILDERS[ds]
        a_tr, a_ev, slog = capture(mod, SETTINGS["r1"])
        b_tr, b_ev, _ = capture(mod, SETTINGS["r2"])
        A = {H(r) for r in a_tr} | {H(r) for r in a_ev}
        Btr, Bev = {H(r) for r in b_tr}, {H(r) for r in b_ev}
        s2 = slog(b_tr)
        mu, sd = s2.mean(0), s2.std(0) + 1e-6
        prep = lambda x: np.clip((slog(x) - mu) / sd, -10, 10).astype(np.float32)
        used = {r.tobytes() for r in prep(np.concatenate([a_tr, a_ev]))}
        own = {r.tobytes() for r in prep(np.concatenate([b_tr, b_ev]))}
        z = np.load(ROOT / "data" / "processed" / f"{ds}_r2.npz")
        masks, n_fresh, n_all, n_unmatched = {}, 0, 0, 0
        for i in range(int(z["n_clients"])):
            for part in ("val", "test"):
                X = z[f"c{i}_x_{part}"]
                m = np.array([r.tobytes() not in used for r in X], bool)
                n_unmatched += int(sum(r.tobytes() not in own for r in X))
                masks[f"c{i}_{part}"] = m
                if part == "test":
                    n_fresh += int(m.sum()); n_all += len(m)
        np.savez_compressed(ROOT / "data" / "processed" / f"{ds}_r2_fresh.npz", **masks)
        out[ds] = {"r1_train": len(a_tr), "r1_eval": len(a_ev), "r2_train": len(b_tr), "r2_eval": len(b_ev),
                   "r2_eval_unused_in_r1": 1 - len(Bev & A) / max(1, len(Bev)),
                   "r2_eval_in_r1_train": len(Bev & {H(r) for r in a_tr}) / max(1, len(Bev)),
                   "r2_train_unused_in_r1": 1 - len(Btr & A) / max(1, len(Btr)),
                   "r2_test_rows": n_all, "r2_test_fresh": n_fresh, "r2_test_fresh_share": n_fresh / max(1, n_all),
                   "stored_rows_not_matched_to_own_raw": n_unmatched}
        print(ds, out[ds], flush=True)
        path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
