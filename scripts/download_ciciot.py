"""Download a class-balanced CSV subset of CICIoT2023 from the Hugging Face mirror bencorn/CIC-IoT-2023 (CSV files only,
never the PCAPs). Original dataset: Neto et al., Sensors 2023, 10.3390/s23135941 (UNB CIC). Mirror is third-party:
provenance is checked afterwards by scripts/prepare_ciciot.py (schema and class set against the published description).
Usage: python3 -I scripts/download_ciciot.py <list.txt>"""
import sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ciciot"
BASE = "https://huggingface.co/datasets/bencorn/CIC-IoT-2023/resolve/main/"
paths = [p for p in Path(sys.argv[1]).read_text().split("\n") if p]
assert all(p.startswith("CSV/CSV/") and p.endswith(".csv") for p in paths)


def get(p):
    out = ROOT / p
    if out.exists() and out.stat().st_size > 0:
        return p, "skip"
    out.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        try:
            urllib.request.urlretrieve(BASE + p, str(out) + ".part")
            Path(str(out) + ".part").rename(out)
            return p, "ok"
        except Exception as e:
            err = repr(e)
    return p, "FAIL " + err


with ThreadPoolExecutor(4) as ex:
    for i, (p, s) in enumerate(ex.map(get, paths), 1):
        if s.startswith("FAIL") or i % 10 == 0:
            print(i, len(paths), p, s, flush=True)
print("CIC_DL_DONE", flush=True)
