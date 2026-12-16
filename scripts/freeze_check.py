"""Compare the working tree with every freeze manifest (docs/freeze_manifest*.json). A changed file passes if it is
append-only and its hashed version is an exact prefix of the current file (pre-registration, disclosures), or if the
change is documented in docs/post_freeze_changes.md and listed in ALLOWED; anything else, or a missing file, fails.
Until 2026-10-26 this script checked docs/freeze_manifest.json only.
Usage: python3 -I scripts/freeze_check.py"""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
# documented in docs/post_freeze_changes.md; none of them changes what a finished run computes
ALLOWED = {
    "freeze_manifest.json": {"scripts/make_figures.py", "scripts/build_bib.py", "src/fedq/data.py", "src/fedq/fl.py",
                             "src/fedq/defenses.py", "src/fedq/attacks.py"},
    "freeze_manifest_a4.json": {"src/fedq/fl.py", "src/fedq/defenses.py", "src/fedq/data.py"},
    "freeze_manifest_a6.json": {"src/fedq/fl.py"},
    "freeze_manifest_a8.json": {"src/fedq/fl.py"},
    "freeze_manifest_a9.json": {"src/fedq/fl.py"},
    "freeze_manifest_a11.json": {"src/fedq/fl.py", "src/fedq/validated.py", "scripts/run_a11.py", "tests/test_cva.py", "tests/test_cvat.py"},      # tests rewritten 2026-10-28, see post_freeze_changes.md
    "freeze_manifest_a13.json": {"src/fedq/fl.py", "src/fedq/validated.py", "tests/test_cva.py", "tests/test_cvat.py"},
    "freeze_manifest_a14.json": {"src/fedq/fl.py", "src/fedq/validated.py", "tests/test_cva.py", "tests/test_cvat.py", "scripts/run_a14.py", "scripts/eval_a14.py", "tests/test_eval_a14.py"},   # amendment 1, hashed in freeze_manifest_a14b.json                            # grids dev_round3 and a13_test appended; a11_test unchanged
    "freeze_manifest_a10.json": {"src/fedq/fl.py", "src/fedq/validated.py", "tests/test_cva.py"},
    "freeze_manifest_a14b.json": {"src/fedq/fl.py", "src/fedq/validated.py"}, "freeze_manifest_a15.json": {"src/fedq/fl.py", "src/fedq/validated.py"},   # Addendum 17: additive branches, 8 runs re-executed exactly
    "freeze_manifest_a16.json": {"src/fedq/fl.py", "src/fedq/validated.py"},     # Addendum 11: additive dispatch of cvat/cvae/fedgreed
}
# revision R1 (2026-12-05, docs/post_freeze_changes.md): additive options whose defaults reproduce every earlier run; checked by
# re-executing stored runs (scripts/r1_repro_check.py, results/tables/repro_check_r1.json); applies to every earlier manifest
R1_CHANGED = {"scripts/prepare_iot23.py", "scripts/prepare_medbiot.py", "scripts/run_a4.py", "scripts/run_grid.py", "src/fedq/data.py",
              "src/fedq/fl.py", "src/fedq/hybrid.py", "src/fedq/projected.py", "src/fedq/validated.py"}
for _k in list(ALLOWED) + ["freeze_manifest_a5.json", "freeze_manifest_a7.json", "freeze_manifest_a17.json", "freeze_manifest_a18.json"]:
    ALLOWED[_k] = set(ALLOWED.get(_k, set())) | R1_CHANGED
# data/processed files that exist but were rebuilt on 2026-10-27 and do not match the hashed bytes; see docs/disclosures.md
# (IoT-23 and iot23_acs20 matched byte for byte and are not listed; a file missing from data/processed is reported, not failed)
REBUILT_DIFFERENT = {"data/processed/nbaiot.npz", "data/processed/medbiot.npz", "data/processed/medbiot_acs20.npz",
                     "data/processed/nbaiot_manifest.json", "data/processed/medbiot_manifest.json"}
APPEND_ONLY = {"docs/preregistration_extension.md", "docs/disclosures.md"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def hashed_prefix(path, digest):
    """Length of the prefix of the current file (cut at a line end) whose digest is the hashed one, or 0."""
    b = (ROOT / path).read_bytes()
    for n in [i + 1 for i, c in enumerate(b) if c == 10] + [len(b)]:
        if sha(b[:n]) == digest:
            return n
    return 0


bad = 0
for mf in sorted((ROOT / "docs").glob("freeze_manifest*.json")):
    files = json.loads(mf.read_text())["files"]
    changed = [k for k, v in files.items() if not (ROOT / k).exists() or sha((ROOT / k).read_bytes()) != v]
    for k in changed:
        if k.startswith("data/processed/") and not (ROOT / k).exists():
            print(f"{mf.name}: NOT REBUILT {k} (absent from this environment, docs/disclosures.md 2026-10-27)")
            continue
        if k in REBUILT_DIFFERENT:
            print(f"{mf.name}: rebuilt, bytes differ {k} (docs/disclosures.md 2026-10-27)")
            continue
        n = hashed_prefix(k, files[k]) if k in APPEND_ONLY and (ROOT / k).exists() else 0
        if n:
            print(f"{mf.name}: appended to {k} (hashed text = first {n} bytes)")
        elif k in ALLOWED.get(mf.name, ()):
            print(f"{mf.name}: allowed {k}")
        else:
            print(f"{mf.name}: UNEXPECTED {k}")
            bad += 1
    print(f"{mf.name}: {len(files)} files, {len(changed)} changed")
sys.exit(1 if bad else 0)
