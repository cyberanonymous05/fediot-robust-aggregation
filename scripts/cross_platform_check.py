"""Cross-platform equivalence of stored runs (docs/disclosures.md, 2026-10-27).
Stored runs were produced on a Mac; bitwise reproduction on another platform fails for runs whose rules use BLAS products
or norms, because last-bit differences are amplified over 100 rounds. This script re-executes a random sample of finished
runs on the current platform and reports the paired differences of the headline metrics, so the claim is "reproduces within
X" rather than "bitwise identical". Re-executed records are NOT written back; stored results are never modified.
Usage: python3 -I scripts/cross_platform_check.py [--n 96] [--workers 8] [--seed 11] -> results/tables/cross_platform_check.json"""
import argparse, json, platform, random, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import repro_check as rc
import run_grid as rg
from fedq.fl import run

GRIDS = ["final_main", "final_evade", "final_ctrl", "final_root", "a4_medbiot", "a4_attacks"]
DATASETS = ("nbaiot", "medbiot", "iot23")
SLOW = ("evade_tailored", "agr_tailored", "dba")        # rule-in-the-loop attackers are slow and covered by the Addendum-10 grids
METRICS = ("f1", "acc", "miss", "fpr")


def candidates():
    out = []
    for g in GRIDS:
        for f in sorted((ROOT / "results" / "runs" / g).glob("*.json")):
            r = json.loads(f.read_text())
            c = r.get("config", {})
            if "error" in r or c.get("dataset") not in DATASETS or c.get("rounds") != 100 or c.get("attack") in SLOW:
                continue
            if c.get("defense") in ("fldetector", "fldetector_na") or c.get("eval_split") != "test":
                continue
            out.append(str(f))
    return out


def one(f):
    r = json.loads(Path(f).read_text()); cfg = rc.config(r)
    new = rc.canon(run(cfg, rg.get_data(r["task"], cfg.dataset)))
    d, n = rc.diffs(r, new)
    return {"file": Path(f).name, "grid": Path(f).parent.name, "dataset": cfg.dataset, "defense": cfg.defense, "attack": cfg.attack,
            "task": r["task"], "bitwise": len(d) == 0, "fields_differing": len(d), "fields": n,
            **{m: [r["final"][m], new["final"][m]] for m in METRICS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    cand = candidates()
    random.Random(a.seed).shuffle(cand)
    pick = cand[:a.n]
    with Pool(a.workers) as p:
        rows = list(p.imap_unordered(one, pick))
    s = {"platform": platform.platform(), "n_candidates": len(cand), "n_rerun": len(rows), "bitwise_identical": sum(r["bitwise"] for r in rows)}
    for m in METRICS:
        dd = np.array([r[m][1] - r[m][0] for r in rows])
        s[m] = {"mean_diff": float(dd.mean()), "sd_diff": float(dd.std(ddof=1)), "mean_abs_diff": float(np.abs(dd).mean()),
                "max_abs_diff": float(np.abs(dd).max()), "share_within_0.01": float((np.abs(dd) <= 0.01).mean()),
                "share_within_0.05": float((np.abs(dd) <= 0.05).mean())}
    by = {}
    for r in rows:
        by.setdefault(r["defense"], []).append(abs(r["f1"][1] - r["f1"][0]))
    s["mean_abs_f1_diff_by_defense"] = {k: float(np.mean(v)) for k, v in sorted(by.items())}
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / "cross_platform_check.json").write_text(json.dumps({"summary": s, "runs": rows}, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
