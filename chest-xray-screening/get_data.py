"""Download Chest X-ray Pneumonia (Kermany et al. 2018) as parquet files into data/ (about 1.2 GB)."""
import argparse
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/resolve/main/data/"
FILES = {"test.parquet": "test-00000-of-00001.parquet",
         **{f"train{i}.parquet": f"train-{i:05d}-of-00007.parquet" for i in range(7)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data")
    out = Path(ap.parse_args().out)
    out.mkdir(exist_ok=True)
    for name, remote in FILES.items():
        if not (out / name).exists():
            print("downloading", name, flush=True)
            part = out / (name + ".part")
            urllib.request.urlretrieve(BASE + remote, part)
            part.rename(out / name)


if __name__ == "__main__":
    main()
