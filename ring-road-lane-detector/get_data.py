"""Download the TuSimple clips used in the evaluation (about 400 MB) into data/tusimple.

The 24 clips per recording day are drawn with a fixed seed, so every run scores
the same frames. Source: the TuSimple lane benchmark mirror on Hugging Face.
"""
import collections
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "datasets/dotblue/TuSimple"
BASE = f"https://huggingface.co/{REPO}/resolve/main/"
OUT = Path("data/tusimple")


def fetch(name):
    p = OUT / name
    if p.exists():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(BASE + name, tmp)
            tmp.replace(p)
            return
        except OSError:
            if attempt == 3:
                raise


def main():
    info = json.load(urllib.request.urlopen(f"https://huggingface.co/api/{REPO}"))
    files = [s["rfilename"] for s in info["siblings"]]
    clips = collections.defaultdict(set)
    for f in files:
        if f.startswith("clips/"):
            _, day, clip, _ = f.split("/")
            clips[day].add(clip)
    rng = random.Random(381)
    todo = [f for f in files if f.endswith(".json") and "/" not in f]
    for day in sorted(clips):
        for clip in rng.sample(sorted(clips[day]), 24):
            todo += [f"clips/{day}/{clip}/{i}.jpg" for i in range(1, 21)]
    with ThreadPoolExecutor(12) as ex:
        for i, _ in enumerate(ex.map(fetch, todo), 1):
            if i % 200 == 0:
                print(f"{i}/{len(todo)}")


if __name__ == "__main__":
    main()
