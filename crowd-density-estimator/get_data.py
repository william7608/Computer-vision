"""Download ShanghaiTech (1,198 photos with every head marked) and the Mall video into data/ (0.5 GB)."""
import argparse
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://huggingface.co/datasets/Bach8/crowd-counting-mixed-dataset/resolve/main/data/raw/"
PARTS = {("A", "train"): 300, ("A", "test"): 182, ("B", "train"): 400, ("B", "test"): 316}


def fetch(job):
    url, path = job
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for k in range(15):
        try:
            data = urllib.request.urlopen(url, timeout=90).read()
            break
        except OSError as e:
            if k == 14:
                raise
            time.sleep(30 if "429" in str(e) else 3)        # 429: too many requests
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data")
    out = Path(ap.parse_args().out)
    jobs = [(BASE + "mall_dataset.zip", out / "mall_dataset.zip")]
    for (part, split), n in PARTS.items():
        for i in range(1, n + 1):
            d = f"ShanghaiTech/part_{part}/{split}_data/"
            jobs.append((f"{BASE}{d}images/IMG_{i}.jpg", out / part / split / f"IMG_{i}.jpg"))
            jobs.append((f"{BASE}{d}ground-truth/GT_IMG_{i}.mat", out / part / split / f"GT_IMG_{i}.mat"))
    with ThreadPoolExecutor(5) as ex:
        for k, _ in enumerate(ex.map(fetch, jobs), 1):
            if k % 400 == 0:
                print(f"{k}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
