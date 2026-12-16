"""Summarize the motivation grid (validation data only) and evaluate gate G2.

H1: under mixed precision, filtering defenses wrongly exclude honest low-bit (mcu) clients
    at >= 2x the rate they exclude honest clients under uniform INT8, or lose >= 3 F1 points.
H2: the noise-cover attack does clearly more damage under mixed precision than under uniform.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
runs = [json.loads(p.read_text()) for p in (ROOT / "results" / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "motivation")).glob("*.json")]
bad = [r for r in runs if "error" in r]
runs = [r for r in runs if "error" not in r]
print(f"{len(runs)} runs ok, {len(bad)} failed")
for r in bad[:3]: print("  FAIL", r["config"].get("defense"), r["config"].get("attack"), r["error"])

cell = defaultdict(list)
for r in runs:
    c = r["config"]
    cell[(r["bits_setting"], c["defense"], c["attack"])].append(r)

def agg(key, f):
    v = [f(r) for r in cell[key] if f(r) is not None]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (None, None, 0)

F1 = lambda r: r["final"]["f1"]
EXA = lambda r: r["honest_excl_all"]
EXM = lambda r: r["honest_excl"].get("mcu")
TPR = lambda r: r["mal_tpr"]
defs = ["fedavg", "median", "trimmed_mean", "multikrum", "cclip", "rfa", "fltrust", "nat_naive", "nat"]
atks = ["none", "alie", "min_max", "sign_flip", "noise_cover"]
sets = ["uniform8", "mixed", "mixed2"]
fmt = lambda t: "  -  " if t[0] is None else f"{t[0]:.3f}"

out = {"cells": {}}
print("\nMacro-F1 (family task, validation), mean over 3 seeds")
print("defense".ljust(13) + "".join(f"{s}/{a}".ljust(19) for a in ("none", "alie", "noise_cover") for s in sets[:1]))
for atk in atks:
    print(f"\n-- attack: {atk}")
    print("defense".ljust(14) + "".join(s.ljust(10) for s in sets) + " | honest-excl(all): " + "".join(s.ljust(10) for s in sets) + "| mal-TPR: " + "".join(s.ljust(10) for s in sets))
    for d in defs:
        row = d.ljust(14) + "".join(fmt(agg((s, d, atk), F1)).ljust(10) for s in sets)
        row += " | " + " " * 19 + "".join(fmt(agg((s, d, atk), EXA)).ljust(10) for s in sets)
        row += "| " + " " * 9 + "".join(fmt(agg((s, d, atk), TPR)).ljust(10) for s in sets)
        print(row)
        for s in sets:
            out["cells"][f"{s}|{d}|{atk}"] = {"f1": agg((s, d, atk), F1), "excl_all": agg((s, d, atk), EXA),
                                               "excl_mcu": agg((s, d, atk), EXM), "mal_tpr": agg((s, d, atk), TPR)}

print("\n=== G2 / H1: honest-client exclusion in the no-attack setting")
h1 = {}
for d in ["multikrum", "fltrust", "nat_naive", "nat"]:
    u = agg(("uniform8", d, "none"), EXA)[0]
    for s in ("mixed", "mixed2"):
        m = agg((s, d, "none"), EXM)[0]
        fu, fm = agg(("uniform8", d, "none"), F1)[0], agg((s, d, "none"), F1)[0]
        ratio = (m / u) if (u and m is not None) else None
        h1[f"{d}|{s}"] = {"uniform_excl": u, "mcu_excl": m, "ratio": ratio, "f1_uniform": fu, "f1_mixed": fm}
        print(f"{d:10s} {s:7s} excl uniform8={fmt((u,0,1))} mcu-tier={fmt((m,0,1))} ratio={'n/a' if ratio is None else f'{ratio:.2f}'}  F1 {fu:.4f} -> {fm:.4f}")
print("\n=== G2 / H2: noise_cover attack damage (F1 drop vs no-attack, same defense)")
h2 = {}
for d in defs:
    row = []
    for s in sets:
        base, att = agg((s, d, "none"), F1)[0], agg((s, d, "noise_cover"), F1)[0]
        row.append(None if base is None or att is None else base - att)
    h2[d] = dict(zip(sets, row))
    print(f"{d:14s}" + "".join((f"{v:+.3f}" if v is not None else "  n/a").ljust(10) for v in row))
out["h1"], out["h2"] = h1, h2
(ROOT / "results" / "g2_motivation_summary.json").write_text(json.dumps(out, indent=2))
