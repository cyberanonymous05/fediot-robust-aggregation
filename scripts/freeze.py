"""Freeze the analysis before the test-split run: SHA-256 of code, protocol, pre-registration, grid definitions,
data manifests and processed data files, written with a UTC timestamp to docs/freeze_manifest.json.
No git commit is needed; the manifest is the record. Refuses to overwrite an existing manifest."""
import hashlib, json, sys, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "docs" / "freeze_manifest.json"
if out.exists():
    sys.exit(f"{out} already exists: a freeze is final. Log a decision and write freeze_manifest_2.json by hand if needed.")
files = sorted([*ROOT.glob("src/fedq/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("tests/*.py"),
                ROOT / "docs/preregistration_final.md", ROOT / "docs/frozen_protocol.md", ROOT / "pyproject.toml",
                *ROOT.glob("data/processed/*.json"), *ROOT.glob("data/processed/*.npz")])
h = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
out.write_text(json.dumps({"frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                           "test_runs_before_freeze": 0, "files": h}, indent=1))
print("froze", len(h), "files at", json.load(open(out))["frozen_at_utc"])
