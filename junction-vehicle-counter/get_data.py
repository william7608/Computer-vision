"""Fetch the parts of UA-DETRAC this project uses (about 2 GB) into data/.

The public archive is one 9.9 GB zip. Its index is read remotely and only the needed
files are downloaded: complete sequences for the counting cameras, every 40th frame of
the others (training crops), and all annotation files.
"""
import argparse
import io
import struct
import time
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://huggingface.co/datasets/ShantyCam/ua-detrac/resolve/main/ua-detrac-orig.zip"
FULL = {"MVI_40201", "MVI_40141", "MVI_40743", "MVI_40962", "MVI_41073", "MVI_63544", "MVI_40712", "MVI_40854",
        "MVI_39771", "MVI_39851"}
LIMIT = {"MVI_40201": 925, "MVI_40141": 1000, "MVI_40743": 1000, "MVI_40962": 1200, "MVI_41073": 1200, "MVI_40712": 1500}


def fetch(a, b):
    for k in range(12):
        try:
            return urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"}), timeout=60).read()
        except OSError as e:
            if k == 11:
                raise
            time.sleep(30 if "429" in str(e) else 3)        # 429: too many requests


class Remote(io.RawIOBase):
    """Seekable view of the remote file, enough for zipfile to read the index."""

    def __init__(self):
        self.pos = 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(URL, method="HEAD")).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        d = fetch(self.pos, min(self.pos + len(buf), self.size) - 1)
        buf[:len(d)] = d
        self.pos += len(d)
        return len(d)


def save(job):
    info, path = job
    if path.exists():
        return
    raw = fetch(info.header_offset, info.header_offset + 330 + len(info.filename) + info.compress_size)
    n, e = struct.unpack("<HH", raw[26:30])
    body = raw[30 + n + e:30 + n + e + info.compress_size]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body if info.compress_type == 0 else zlib.decompress(body, -15))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    out = Path(ap.parse_args().out)
    index = zipfile.ZipFile(io.BufferedReader(Remote(), 1 << 20)).infolist()
    jobs, seqs = [], defaultdict(list)
    for i in index:
        name = i.filename.split("/")[-1]
        if name.endswith(".xml") and "Annotations-XML" in i.filename:
            jobs.append((i, out / "xml" / name))
        elif name.endswith(".jpg"):
            seqs[i.filename.split("/")[-2]].append(i)
    for s, items in seqs.items():
        items.sort(key=lambda i: i.filename)
        for i in items[:LIMIT.get(s)] if s in FULL else items[::40]:
            jobs.append((i, out / "images" / s / i.filename.split("/")[-1]))
    print(f"{len(jobs)} files, {sum(i.compress_size for i, _ in jobs) / 1e9:.1f} GB")
    with ThreadPoolExecutor(5) as ex:
        for k, _ in enumerate(ex.map(save, jobs), 1):
            if k % 500 == 0:
                print(k, flush=True)


if __name__ == "__main__":
    main()
