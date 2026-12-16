"""Download evenly spaced byte-range slices of the MedBIoT fine-grained structured CSVs (official TalTech server).
The full release is ~40 GB; each file larger than K*CHUNK bytes contributes K slices of CHUNK bytes at evenly spaced
offsets (kept in file order, so the positional train/val/test split still follows capture time); smaller files are
downloaded whole. Writes data/raw/medbiot/<file>.s<k>.csv and data/raw/medbiot/manifest.json (offsets, sizes, sha256).
Usage: python3 -I scripts/download_medbiot.py"""
import hashlib, json, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "medbiot"
BASE = "https://cs.taltech.ee/research/data/medbiot/fine-grained/structured_dataset/"
K, CHUNK = 6, 3_000_000


def listing(sub):
    html = urllib.request.urlopen(BASE + sub + "/", timeout=60).read().decode()
    return sorted(set(re.findall(r'href="([^"/?]+\.csv)"', html)))


def size_of(url):
    req = urllib.request.Request(url, method="HEAD")
    return int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])


def fetch(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(5):
        try:
            return urllib.request.urlopen(req, timeout=300).read()
        except Exception:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed {url} {start}-{end}")


def job(item):
    sub, name = item
    url = BASE + sub + "/" + name
    size = size_of(url)
    if size <= K * CHUNK:
        spans = [(0, size - 1)]
    else:
        starts = [round(i * (size - CHUNK) / (K - 1)) for i in range(K)]
        spans = [(s, s + CHUNK - 1) for s in starts]
    rec = {"file": name, "kind": sub, "url": url, "size": size, "slices": []}
    for k, (a, b) in enumerate(spans):
        dst = OUT / f"{name[:-4]}.s{k}.csv"
        if not dst.exists() or dst.stat().st_size != b - a + 1:
            dst.write_bytes(fetch(url, a, b))
        rec["slices"].append({"k": k, "start": a, "end": b, "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = [(sub, n) for sub in ("malware", "normal") for n in listing(sub)]
    print(len(items), "files", flush=True)
    with ThreadPoolExecutor(4) as ex:
        recs = []
        for rec in ex.map(job, items):
            recs.append(rec)
            print("done", rec["file"], rec["size"], len(rec["slices"]), flush=True)
    (OUT / "manifest.json").write_text(json.dumps({"source": BASE, "retrieved": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                                                   "K": K, "chunk": CHUNK, "files": recs}, indent=1))
    print("MEDBIOT_DONE", flush=True)


if __name__ == "__main__":
    main()
