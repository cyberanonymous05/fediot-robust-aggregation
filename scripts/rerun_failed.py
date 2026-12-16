"""Re-run the runs of a grid that ended in an error, after a code fix recorded in docs/post_freeze_changes.md.
Each error record is moved to results/runs_failed/<grid>/ (kept, never deleted) and its config is run again with the
job function of scripts/run_a4.py, so the new record lands at the same path. Run it only after the grid's own pool has
finished, or both would compute the same configs.
Usage: python3 -I scripts/rerun_failed.py <grid> [--workers 2] [--dry]"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a4 as A
import run_grid as rg

ROOT = rg.ROOT


def failed(grid):
    out = []
    for p in sorted((ROOT / "results" / "runs" / grid).glob("*.json")):
        r = json.loads(p.read_text())
        if "error" not in r:
            continue
        meta = dict(r["config"], bits_setting=r["bits_setting"])
        ident = dict(r["config"], bits_setting=r["bits_setting"], task=r["task"])
        if rg.cid(ident) != p.stem:
            raise SystemExit(f"{p.name}: config does not hash back to its file name; not touching it")
        out.append((p, meta, r["task"], r["error"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    todo = failed(a.grid)
    print(f"{len(todo)} failed runs in {a.grid}", flush=True)
    for p, meta, task, err in todo:
        print(f"  {p.name} {meta['dataset']} {meta['defense']} {meta['attack']} seed {meta['seed']}: {err[:70]}")
    if a.dry or not todo:
        return
    keep = ROOT / "results" / "runs_failed" / a.grid
    keep.mkdir(parents=True, exist_ok=True)
    for p, *_ in todo:
        p.rename(keep / p.name)
    with Pool(a.workers) as pool:
        for path, status in pool.imap_unordered(A.job, [(a.grid, meta, task) for _, meta, task, _ in todo]):
            r = json.loads(Path(path).read_text())
            print(Path(path).name, status, "ERROR " + r["error"][:70] if "error" in r else "ok", flush=True)


if __name__ == "__main__":
    main()
