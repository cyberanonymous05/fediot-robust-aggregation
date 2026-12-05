"""Check every file listed in docs/freeze_manifest_a19.json against its SHA-256. Usage: python3 verify_a19.py"""
import hashlib, json
from pathlib import Path

m = json.loads(Path("docs/freeze_manifest_a19.json").read_text())
ok, bad, absent = [], [], []
for f, h in sorted(m["files"].items()):
    p = Path(f)
    if not p.exists():
        absent.append(f)
    elif hashlib.sha256(p.read_bytes()).hexdigest() == h:
        ok.append(f)
    else:
        bad.append(f)
print(f"manifest written {m['written']}: {len(m['files'])} files")
print(f"  match: {len(ok)}")
print(f"  mismatch: {bad or 'none'}")
print(f"  not in this repository: {absent or 'none'}")
