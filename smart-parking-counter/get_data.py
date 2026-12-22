"""Download CNRPark-EXT (1.1 GB, full frames at 1000x750) into data/."""
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://github.com/fabiocarrara/deep-parking/releases/download/archive/"


def main():
    d = Path("data")
    d.mkdir(exist_ok=True)
    for name in ("CNRPark+EXT.csv", "CNR-EXT_FULL_IMAGE_1000x750.tar"):
        if not (d / name).exists():
            print("downloading", name)
            urllib.request.urlretrieve(BASE + name, d / (name + ".part"))
            (d / (name + ".part")).rename(d / name)
    with tarfile.open(d / "CNR-EXT_FULL_IMAGE_1000x750.tar") as t:
        t.extractall(d, filter="data")


if __name__ == "__main__":
    main()
