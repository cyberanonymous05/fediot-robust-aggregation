"""Revision R1, Addendum 19: hash code, tests, pre-registration and the r2 data files before any run of tests 8-13.
Writes docs/freeze_manifest_a19.json; refuses to overwrite. Presentation scripts (make_tables_r1.py, make_figures_r1.py) and the
paper are not hashed: they format verdicts and do not compute them.
Usage: python3 -I scripts/freeze_a19.py"""
import datetime, hashlib, json, platform, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "docs" / "freeze_manifest_a19.json"
if out.exists():
    sys.exit(f"{out} exists: a freeze is final")
runs = [p for g in ("r1_t8", "r1_t9", "r1_t10", "r1_t11", "r1_s2", "r1_s3", "r1_t12", "r1_t13") for p in (ROOT / "results" / "runs" / g).glob("*.json")]
if runs:
    sys.exit(f"{len(runs)} test runs exist already: not a valid freeze")
files = sorted([*ROOT.glob("src/fedq/*.py"), *(ROOT / "scripts" / n for n in ("run_r1.py", "run_grid.py", "run_a4.py", "eval_r1.py", "freeze_check.py",
                "r1_select_final.py", "r1_scaling.py", "r1_repro_check.py", "r1_overlap.py", "prepare_iot23.py", "prepare_medbiot.py",
                "prepare_toniot.py", "prepare_ciciot.py")),
                *ROOT.glob("tests/*.py"), ROOT / "docs/preregistration_extension.md", ROOT / "docs/disclosures.md", ROOT / "pyproject.toml",
                *ROOT.glob("data/processed/*_r2*.npz"), *ROOT.glob("data/processed/*_r2*.json")])
missing = [str(f) for f in files if not f.exists()]
if missing:
    sys.exit(f"missing: {missing}")
import numpy, scipy, torch
h = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
out.write_text(json.dumps({"written": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                           "note": "Addendum 19 freeze (revision R1); test runs of r1_t8..r1_t13, r1_s2, r1_s3 before this manifest: 0",
                           "environment": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
                                           "torch": torch.__version__, "machine": platform.machine()},
                           "files": h}, indent=1))
print("froze", len(h), "files; sha256 of manifest", hashlib.sha256(out.read_bytes()).hexdigest())
