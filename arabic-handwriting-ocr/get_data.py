"""Download AHCD and Hijja into data/ (14 MB)."""
import argparse
import urllib.request
import zipfile
from pathlib import Path

AHCD = ("https://github.com/mloey/Arabic-Handwritten-Characters-Dataset/raw/master/"
        "Arabic%20Handwritten%20Characters%20Dataset%20CSV.zip")
HIJJA = "https://huggingface.co/datasets/arbml/Hijja2/resolve/main/data/train-00000-of-00001.parquet"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data")
    out = Path(ap.parse_args().out)
    out.mkdir(exist_ok=True)
    for url, name in ((AHCD, "ahcd_csv.zip"), (HIJJA, "hijja.parquet")):
        if not (out / name).exists():
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(url, out / name)
    with zipfile.ZipFile(out / "ahcd_csv.zip") as z:
        z.extractall(out / "ahcd")


if __name__ == "__main__":
    main()
