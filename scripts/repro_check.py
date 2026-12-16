"""Re-run a random sample of finished runs in a fresh process and compare the stored record with the new one.
Every stored field is compared except the timings (wall_s, server_s); a field the stored record lacks (added to the
simulator later, such as the per-class benign rate) is not compared. Both sides go through the JSON serialization of
the run files, so equality is bitwise.
The first version of this script (until 2026-10-26) looked for the metrics at the top level of the record, where only
bytes_up is stored, and so compared bytes_up alone; its output is kept in results/tables/repro_check.json and the
defect is recorded in docs/disclosures.md.
Usage: python3 -I scripts/repro_check.py [--n 2] [--grids g1 g2 ...] [--defense d1,d2] [--out repro_check_full]
       -> results/tables/<out>.json"""
import argparse, json, math, random, sys
from dataclasses import fields
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import run_grid as rg
from fedq.fl import Config, run, run_fldetector

GRIDS = ["final_main", "final_evade", "final_ctrl", "final_root", "final_iid", "ext_share", "ext_arch", "ext_dose",
         "ext_ciciot_main", "a4_medbiot"]
SKIP = {"wall_s", "server_s"}


def canon(x):
    return json.loads(json.dumps(x, default=float))


def diffs(old, new, path=""):
    """Paths at which the stored record and the re-run differ, and the number of leaves compared."""
    if isinstance(old, dict):
        out, n = [], 0
        for k, v in old.items():
            if not path and k in SKIP:
                continue
            if not isinstance(new, dict) or k not in new:
                out.append(f"{path}{k} (absent in re-run)")
                continue
            d, m = diffs(v, new[k], f"{path}{k}.")
            out += d; n += m
        return out, n
    if isinstance(old, list):
        if not isinstance(new, list) or len(old) != len(new):
            return [path.rstrip(".") + " (length)"], 1
        out, n = [], 0
        for i, (a, b) in enumerate(zip(old, new)):
            d, m = diffs(a, b, f"{path}{i}.")
            out += d; n += m
        return out, n
    same = old == new or (isinstance(old, float) and isinstance(new, float) and math.isnan(old) and math.isnan(new))
    return ([] if same else [path.rstrip(".")]), 1


def config(r):
    names = {x.name for x in fields(Config)}
    return Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in r["config"].items() if k in names})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2); ap.add_argument("--grids", nargs="*", default=GRIDS)
    ap.add_argument("--defense", default=""); ap.add_argument("--out", default="repro_check_full")
    a = ap.parse_args()
    keep = set(a.defense.split(",")) - {""}
    rnd = random.Random(0)
    out = []
    for grid in a.grids:
        files = []
        for f in sorted((ROOT / "results" / "runs" / grid).glob("*.json")):
            r = json.loads(f.read_text())
            if "error" not in r and (not keep or r["config"]["defense"] in keep):
                files.append((f, r))
        for f, r in rnd.sample(files, min(a.n, len(files))):
            cfg = config(r)
            data = rg.get_data(r["task"], cfg.dataset)
            again = run_fldetector(cfg, data) if cfg.defense in ("fldetector", "fldetector_na") else run(cfg, data)
            again["task"], again["bits_setting"] = r["task"], r.get("bits_setting")
            d, n = diffs(r, canon(again))
            out.append(dict(grid=grid, file=f.name, defense=cfg.defense, attack=cfg.attack, leaves=n, exact=not d, diffs=d[:10]))
            print(grid, f.name, cfg.defense, cfg.attack, f"{n} fields compared,", "exact" if not d else f"DIFF {d[:3]}", flush=True)
    (ROOT / "results" / "tables" / f"{a.out}.json").write_text(json.dumps(out, indent=1))
    print("all exact" if all(o["exact"] for o in out) else "DIFFERENCES FOUND", f"({len(out)} runs)")


if __name__ == "__main__":
    main()
