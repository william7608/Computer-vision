"""Turn a raw dataset into face crops + a manifest CSV, and split it.

Supported layouts (``--dataset``):

* ``dfdc``   - Kaggle Deepfake Detection Challenge: folders that each hold
               ``metadata.json`` + ``*.mp4`` (e.g. ``train_sample_videos/``
               or ``dfdc_train_part_0/``).
* ``ffpp``   - FaceForensics++ as written by its download script:
               ``original_sequences/youtube/<c>/videos`` and
               ``manipulated_sequences/<Method>/<c>/videos``.
* ``folder`` - any ``root/real/...`` and ``root/fake/...`` tree of videos or
               images. Images inside a sub-folder are treated as frames of one
               video named after that sub-folder.

The manifest has one row per face crop:
``path, label, video_id, group, source[, split]``.

``group`` is what keeps the split honest: every video that shares a person
(a DFDC fake and its original, an FF++ source/target pair) gets the same
group, and whole groups go to train, val or test. Splitting frames - or even
videos - at random leaks identities across the split and inflates accuracy.
"""

from __future__ import annotations

import logging
import multiprocessing
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from . import LABELS
from .faces import FaceDetector, faces_from_frames, faces_from_image, faces_from_video, sample_frame_indices
from .utils import is_image, is_video, load_json

log = logging.getLogger(__name__)


@dataclass
class Item:
    """One source video (or one image / folder of frames)."""
    path: Path            # video file, image file, or directory of frames
    label: str            # "real" | "fake"
    video_id: str
    group: str
    source: str = ""


# --------------------------------------------------------------------------- #
# Dataset listers
# --------------------------------------------------------------------------- #
def list_dfdc(root: str | Path) -> list[Item]:
    root = Path(root)
    items = []
    metas = sorted(root.rglob("metadata.json"))
    if not metas:
        raise FileNotFoundError(f"No metadata.json found under {root}")
    for meta_path in metas:
        meta = load_json(meta_path)
        for name, info in meta.items():
            vpath = meta_path.parent / name
            if not vpath.exists():
                continue
            label = "fake" if str(info.get("label", "")).upper() == "FAKE" else "real"
            vid = Path(name).stem
            original = info.get("original")
            group = Path(original).stem if (label == "fake" and original) else vid
            items.append(Item(vpath, label, vid, group, f"dfdc/{meta_path.parent.name}"))
    return items


FFPP_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]


def list_ffpp(root: str | Path, compression: str = "c23", methods: list[str] | None = None) -> list[Item]:
    root = Path(root)
    methods = methods or ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    fakes, partner = [], {}
    for m in methods:
        d = root / "manipulated_sequences" / m / compression / "videos"
        if not d.is_dir():
            log.warning("FF++: missing %s", d)
            continue
        for v in sorted(d.glob("*.mp4")):
            a, b = v.stem.split("_")[:2]
            group = "_".join(sorted((a, b)))  # each FF++ id lives in exactly one pair
            partner[a] = partner[b] = group
            fakes.append(Item(v, "fake", f"{m}/{v.stem}", group, f"ffpp/{m}"))
    reals = []
    d = root / "original_sequences" / "youtube" / compression / "videos"
    if d.is_dir():
        for v in sorted(d.glob("*.mp4")):
            reals.append(Item(v, "real", f"original/{v.stem}", partner.get(v.stem, v.stem), "ffpp/original"))
    else:
        log.warning("FF++: missing %s", d)
    if not fakes and not reals:
        raise FileNotFoundError(f"No FF++ videos found under {root} (compression={compression})")
    return reals + fakes


def list_folder(root: str | Path) -> list[Item]:
    root = Path(root)
    items = []
    for label in LABELS:
        base = root / label
        if not base.is_dir():
            raise FileNotFoundError(f"Expected folder {base}")
        frame_dirs = set()
        for p in sorted(base.rglob("*")):
            if is_video(p):
                vid = str(p.relative_to(base).with_suffix(""))
                items.append(Item(p, label, f"{label}/{vid}", f"{label}/{vid}", "folder"))
            elif is_image(p):
                if p.parent == base:  # loose image = its own "video"
                    items.append(Item(p, label, f"{label}/{p.stem}", f"{label}/{p.stem}", "folder"))
                else:
                    frame_dirs.add(p.parent)
        for d in sorted(frame_dirs):
            vid = str(d.relative_to(base))
            items.append(Item(d, label, f"{label}/{vid}", f"{label}/{vid}", "folder"))
    return items


def list_items(dataset: str, root: str | Path, **kw) -> list[Item]:
    if dataset == "dfdc":
        return list_dfdc(root)
    if dataset == "ffpp":
        return list_ffpp(root, kw.get("compression", "c23"), kw.get("methods"))
    if dataset == "folder":
        return list_folder(root)
    raise ValueError(f"Unknown dataset '{dataset}'")


def subsample_balanced(items: list[Item], max_per_class: int | None, seed: int = 42) -> list[Item]:
    """Keep at most ``max_per_class`` videos per label, chosen group-by-group so
    that a fake and its original tend to be kept together."""
    if not max_per_class:
        return items
    rng = random.Random(seed)
    by_group = defaultdict(list)
    for it in items:
        by_group[it.group].append(it)
    groups = list(by_group)
    rng.shuffle(groups)
    kept, count = [], defaultdict(int)
    for g in groups:
        for it in by_group[g]:
            if count[it.label] < max_per_class:
                kept.append(it)
                count[it.label] += 1
        if all(count[label] >= max_per_class for label in LABELS):
            break
    return kept


# --------------------------------------------------------------------------- #
# Face extraction
# --------------------------------------------------------------------------- #
_DETECTOR: FaceDetector | None = None


def _init_worker(backend: str):
    global _DETECTOR
    cv2.setNumThreads(1)
    _DETECTOR = FaceDetector(backend)


def _extract_one(args) -> list[dict]:
    it, out_dir, n_frames, size, margin = args
    dest = out_dir / "faces" / it.label / _safe(it.video_id)
    rows = []
    existing = sorted(dest.glob("*.jpg")) if dest.is_dir() else []
    if existing:  # resume support
        crops = [(int(p.stem), None) for p in existing]
    else:
        try:
            if it.path.is_dir():
                files = sorted(q for q in it.path.iterdir() if is_image(q))
                keep = sample_frame_indices(len(files), n_frames) if n_frames else range(len(files))
                frames = [(i, cv2.imread(str(files[i]))) for i in keep]  # read only sampled frames
                frames = [(i, f) for i, f in frames if f is not None]
                crops = faces_from_frames(frames, _DETECTOR, size, margin)
            elif is_video(it.path):
                crops = faces_from_video(it.path, _DETECTOR, n_frames, size, margin)
            else:
                crops = faces_from_image(it.path, _DETECTOR, size, margin)
        except Exception as e:  # noqa: BLE001 - one bad file must not kill the run
            log.warning("Skipping %s: %s", it.path, e)
            return []
        if crops:
            dest.mkdir(parents=True, exist_ok=True)
        for idx, crop in crops:
            cv2.imwrite(str(dest / f"{idx:05d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    for idx, _ in crops:
        rows.append({
            "path": (dest / f"{idx:05d}.jpg").relative_to(out_dir).as_posix(),  # portable across OSes
            "label": LABELS[it.label],
            "video_id": it.video_id,
            "group": it.group,
            "source": it.source,
        })
    return rows


def _safe(name: str) -> str:
    return name.replace("\\", "/").replace("/", "__")


def extract_faces(items: list[Item], out_dir: str | Path, n_frames: int = 16, size: int = 224,
                  margin: float = 1.3, backend: str = "auto", workers: int = 2) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(it, out_dir, n_frames, size, margin) for it in items]
    rows: list[dict] = []
    FaceDetector(backend)  # fail fast, and download the YuNet model once before workers start
    if workers <= 1:
        _init_worker(backend)
        for r in tqdm(map(_extract_one, jobs), total=len(jobs), desc="faces"):
            rows.extend(r)
    else:
        # "spawn": forking a process that already used OpenCV's thread pool can deadlock.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker, initargs=(backend,)) as ex:
            for r in tqdm(ex.map(_extract_one, jobs, chunksize=4), total=len(jobs), desc="faces"):
                rows.extend(r)
    df = pd.DataFrame(rows, columns=["path", "label", "video_id", "group", "source"])
    n_missing = len({it.video_id for it in items} - set(df["video_id"]))
    if n_missing:
        log.warning("%d of %d videos produced no face crops", n_missing, len(items))
    return df


# --------------------------------------------------------------------------- #
# Group-aware split
# --------------------------------------------------------------------------- #
def split_by_group(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15,
                   seed: int = 42) -> pd.DataFrame:
    """Assign ``split`` in {train, val, test} so that no group spans two splits.

    Groups are shuffled and dealt out separately for groups that are mostly
    real and mostly fake, so each split keeps roughly the dataset's class mix.
    """
    df = df.copy()
    rng = random.Random(seed)
    g = df.groupby("group")["label"].mean()
    assign = {}
    for bucket in (g[g >= 0.5].index.tolist(), g[g < 0.5].index.tolist()):
        bucket = sorted(bucket)
        rng.shuffle(bucket)
        n = len(bucket)
        n_test = round(n * test_frac)
        n_val = round(n * val_frac)
        if n >= 3:  # make sure each split gets something when the bucket allows it
            n_test, n_val = max(1, n_test), max(1, n_val)
        for i, grp in enumerate(bucket):
            assign[grp] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    df["split"] = df["group"].map(assign)
    return df


def summarize(df: pd.DataFrame) -> str:
    lines = []
    for split in ("train", "val", "test"):
        part = df[df["split"] == split] if "split" in df else df
        if part.empty:
            continue
        vids = part.drop_duplicates("video_id")
        lines.append(
            f"{split:>5}: {len(part):6d} faces | videos real={int((vids.label == 0).sum()):4d} "
            f"fake={int((vids.label == 1).sum()):4d} | groups={part.group.nunique()}"
        )
        if "split" not in df:
            break
    return "\n".join(lines)
