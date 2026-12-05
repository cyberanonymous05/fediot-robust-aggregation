"""The Addendum-19 evaluation script runs end to end on synthetic run records shaped like the simulator's output, for every
grid of scripts/run_r1.py, and its verdicts respond to the data (a rule made better passes, made worse fails)."""
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import eval_r1 as E  # noqa: E402
import run_r1 as R  # noqa: E402
from fedq.fl import Config  # noqa: E402


def fake_run(meta, task, rng, better=None, loop_violation=False):
    cfg = asdict(Config(**{k: v for k, v in meta.items() if k in Config.__dataclass_fields__}))
    cfg.update({k: v for k, v in meta.items() if k not in cfg})
    base = 0.3 if meta.get("attack", "none") != "none" or cfg["defense"] == "server_only" else 0.05   # server only: attackers cannot reach it
    if better is not None and cfg["defense"] == better:
        base -= 0.2
    miss = float(np.clip(base + rng.normal(0, 0.02), 0, 1))
    C = 2 if task == "binary" else 4
    cm = rng.integers(10, 100, (C, C)); np.fill_diagonal(cm, 500)
    diag = [dict(round=t, n=20, n_mal=int(20 * cfg["mal_frac"]), kept_mal=1, kept_honest=5, cap_bound=bool(t % 3 == 0),
                 deployed_r=bool(t % 4 == 0), fallback=("final" if t % 4 == 0 else None), violates=loop_violation, stat_r=-1.0,
                 stat_out=0.4 if loop_violation else -1.0, hold_out=-0.5, hold_r=-0.6, deployed_zero=False, se_tiny=0, basis_rank=60, basis_k=60,
                 **({"fviolates": False, "fstat_out": -0.2, "fstat_r": -0.1, "fhold_out": 0.1, "fhold_r": -0.1, "fhold_viol": bool(t % 2)}
                    if ",final=1" in cfg["defense"] else {}))
            for t in range(1, 6)] if cfg["defense"].startswith("cva") else []
    return {"config": cfg, "task": task, "wall_s": 1.0, "diag": diag, "span_dims": [[60, 58]] * 3 if cfg["attack"] == "evade_span" else [],
            "final": {"f1": 1 - miss / 2, "miss": miss, "fpr": 0.05, "recall_by_class": {str(k): 0.8 for k in range(C)},
                      "confusion": cm.tolist(), "benign_rate_by_class": {str(k): miss for k in range(8)},
                      "fresh": {"miss": miss, "f1": 1 - miss / 2, "fpr": 0.05}}}


@pytest.fixture
def synthetic(monkeypatch):
    def fill(better=None):
        rng = np.random.default_rng(0)
        E.RUNS.clear()
        for g in ("r1_t8", "r1_t9", "r1_t10", "r1_t11", "r1_s2", "r1_s3", "r1_t12", "r1_t13"):
            E.RUNS[g] = [fake_run(meta, task, rng, better) for meta, task in R.GRIDS[g]()]
    yield fill
    E.RUNS.clear()


@pytest.mark.parametrize("study", list(E.STUDIES))
def test_every_study_runs(synthetic, study):
    synthetic()
    out = E.STUDIES[study]()
    assert isinstance(out, dict) and out


def test_verdicts_follow_the_data(synthetic):
    synthetic(better=R.CVAPF)
    out = E.t8()
    assert out["H8.1"]["pass"] and out["H8.2"]["pass"]
    synthetic(better=R.FL)
    out = E.t8()
    assert not out["H8.1"]["pass"]


def test_grids_are_well_formed():
    for g in R.GRIDS:
        jobs = R.GRIDS[g]()
        assert jobs and all(isinstance(m, dict) and isinstance(t, str) for m, t in jobs)
        keys = [tuple(sorted((k, str(v)) for k, v in m.items())) + (t,) for m, t in jobs]
        assert len(keys) == len(set(keys)), g                       # no duplicated run in a grid
    assert all(m["eval_split"] == "test" for g in ("r1_t8", "r1_t9", "r1_t10", "r1_t11", "r1_s2", "r1_t12", "r1_t13")
               for m, _ in R.GRIDS[g]())
    assert all(500 <= m["seed"] <= 509 for g in ("r1_t8", "r1_t9", "r1_t10", "r1_t11", "r1_s2", "r1_t12", "r1_t13") for m, _ in R.GRIDS[g]())
    assert all(m["dataset"].endswith("_r2") for g in ("r1_t8", "r1_t9", "r1_t10", "r1_t11", "r1_s2", "r1_t12", "r1_t13") for m, _ in R.GRIDS[g]())


def test_proposition_1_check_uses_the_final_test():
    """H8.8: a deployed update may fail the loop's test (it ranks removals) as long as it passes the final test"""
    rng = np.random.default_rng(0)
    E.RUNS.clear()
    E.RUNS["r1_t8"] = [fake_run(meta, task, rng, loop_violation=True) for meta, task in R.GRIDS["r1_t8"]()]
    try:
        out = E.t8()
        assert out["H8.8_check"]["statistic"] == "final test" and out["H8.8_check"]["runs_with_deployed_violation"] == 0
        dg = E.load("r1_t8")
        f = [r["diag"] for r in dg if r["defense"] == R.CVAPF and r.get("diag")][0]
        assert f["fhold_gap"] > 0 and f["fhold_minus_server"] > 0
    finally:
        E.RUNS.clear()
