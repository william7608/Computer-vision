"""Download the tomato classes of PlantVillage and PlantDoc into data/ (2.3 GB, the archive
can be deleted afterwards)."""
import argparse
import hashlib
import json
import shutil
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VILLAGE = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/"
DOC = "pratikkayal/PlantDoc-Dataset"


def fetch(url, path):
    if not path.exists():
        print("downloading", path.name, flush=True)
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)


def plantvillage(root):
    for name in ("splits/color_train.txt", "splits/color_test.txt", "leaf_grouping/leaf-map.json", "data.zip"):
        fetch(VILLAGE + name, root / name.split("/")[-1])
    with zipfile.ZipFile(root / "data.zip") as z:
        for n in z.namelist():
            parts = n.split("/")
            if len(parts) > 2 and parts[-3] == "color" and parts[-2].startswith("Tomato") and parts[-1]:
                out = root / "tomato" / parts[-2] / parts[-1]
                if not out.exists():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(n) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)


def plantdoc(root):
    with urllib.request.urlopen(f"https://api.github.com/repos/{DOC}/git/trees/master?recursive=1") as r:
        files = [x["path"] for x in json.load(r)["tree"] if x["type"] == "blob" and x["path"].count("/") > 1]

    def get(p):
        split, folder, name = p.split("/")[0], p.split("/")[-2], p.split("/")[-1]
        if "omato" not in folder:
            return
        # some names contain characters that Windows does not allow
        ext = Path(name.split("?")[0]).suffix.lower()[:5]
        out = root / "plantdoc" / split / folder / (hashlib.md5(p.encode()).hexdigest()[:12] + ext)
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(f"https://raw.githubusercontent.com/{DOC}/master/{urllib.parse.quote(p)}") as r:
                out.write_bytes(r.read())
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, files))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data")
    root = Path(ap.parse_args().out)
    root.mkdir(exist_ok=True)
    plantdoc(root)
    plantvillage(root)


if __name__ == "__main__":
    main()
