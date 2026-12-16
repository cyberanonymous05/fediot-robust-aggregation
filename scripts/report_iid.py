"""IID control (gap A5): do robust rules recover when client data is IID? Validation split, mixed precision."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedq.analysis import load_runs

df = load_runs("bench_iid")
print(len(df), "runs;", df.attrs["failed"], "failed")
pd.set_option("display.width", 200)
for (ds, task), g in df.groupby(["dataset", "task"]):
    print(f"\n## {ds}/{task}: macro-F1 (mean of seeds)")
    print(g.pivot_table(index="defense", columns="attack", values="f1", aggfunc="mean").round(3))
    print(f"miss rate, evade_adaptive:")
    print(g[g.attack == "evade_adaptive"].pivot_table(index="defense", values="miss", aggfunc="mean").round(3).T)
