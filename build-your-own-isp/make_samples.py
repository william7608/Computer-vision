"""Turn phone DNG files into the small samples in samples/ (the Bayer pattern is kept).

    python make_samples.py data/dng/*.dng
"""
import sys
from dataclasses import replace
from glob import glob
from pathlib import Path

from isp.raw import bin_bayer, load, save_sample

if __name__ == "__main__":
    for f in [x for a in sys.argv[1:] for x in glob(a)]:
        raw = load(f)
        save_sample(replace(raw, mosaic=bin_bayer(raw, 4)), Path("samples") / Path(f).stem)
        print(f, "->", Path("samples") / (Path(f).stem + ".json"))
