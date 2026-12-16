"""Confirmatory test H2' (IoT-23, seeds 100-109, validation split): is the macro-F1 drop caused by the
noise_cover attack larger under 2-bit (mixed2) clients than under uniform INT8? Paired by seed, Wilcoxon."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
runs = [json.loads(p.read_text()) for p in (ROOT / "results" / "runs" / "iot23_nc").glob("*.json")]
bad = [r for r in runs if "error" in r]; runs = [r for r in runs if "error" not in r]
print(len(runs), "ok", len(bad), "failed")
cell = {}
for r in runs:
    c = r["config"]; cell[(r["task"], c["defense"], c["attack"], r["bits_setting"], c["seed"])] = r["final"]["f1"]
out = {}
for task in ("behavior", "binary"):
    print(f"\n## {task}: F1 drop = F1(no attack) - F1(noise_cover), mean±sd over 10 seeds")
    for d in ["fedavg", "median", "trimmed_mean", "multikrum", "cclip", "rfa", "fltrust"]:
        drops, row = {}, []
        for b in ("uniform8", "mixed", "mixed2"):
            dr = np.array([cell[(task, d, "none", b, s)] - cell[(task, d, "noise_cover", b, s)] for s in range(100, 110)])
            drops[b] = dr; row.append(f"{b}:{dr.mean():+.3f}±{dr.std():.3f}")
        diff = drops["mixed2"] - drops["uniform8"]
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else float("nan")
        out[f"{task}|{d}"] = {"drop": {b: float(v.mean()) for b, v in drops.items()}, "mixed2_minus_uniform": float(diff.mean()), "wilcoxon_p": float(p)}
        print(d.ljust(13), " ".join(row), f" mixed2-uniform={diff.mean():+.3f} p={p:.3f}")
(ROOT / "results" / "iot23_nc_summary.json").write_text(json.dumps(out, indent=2))
