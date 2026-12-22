"""Frame sampling and face detection/cropping.

Three detector backends; ``backend="auto"`` tries yunet, then haar:

* ``yunet``  - OpenCV's YuNet CNN face detector (``cv2.FaceDetectorYN``).
               The ~230 KB ONNX model is downloaded once from opencv_zoo.
* ``haar``   - the classical Viola-Jones Haar cascade bundled with
               opencv-python 4.x (``cv2.data.haarcascades``).
* ``center`` - no detection; a centred square crop. Only meant for tests
               and for inputs that are already tightly cropped faces.
"""

from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DEFAULT_MODEL_DIR = Path(os.environ.get("DFD_MODEL_DIR", Path.home() / ".cache" / "deepfake_detector"))


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0

    @property
    def area(self) -> float:
        return self.w * self.h

    def scaled(self, s: float) -> "Box":
        return Box(self.x * s, self.y * s, self.w * s, self.h * s, self.score)


# --------------------------------------------------------------------------- #
# Detectors
# --------------------------------------------------------------------------- #
class FaceDetector:
    """Returns the single most prominent face box in a BGR image (or None)."""

    def __init__(self, backend: str = "auto", score_threshold: float = 0.7,
                 detect_max_side: int = 640, model_dir: str | Path | None = None):
        self.score_threshold = score_threshold
        self.detect_max_side = detect_max_side
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self._yunet = None
        self._haar = None
        self.backend = self._init_backend(backend)
        log.info("Face detector backend: %s", self.backend)

    # -- setup -------------------------------------------------------------- #
    def _init_backend(self, backend: str) -> str:
        # "center" is never chosen automatically: silently centre-cropping a
        # real dataset would train on background instead of faces.
        order = ["yunet", "haar"] if backend == "auto" else [backend]
        errors = []
        for name in order:
            try:
                if name == "yunet":
                    self._yunet = self._load_yunet()
                elif name == "haar":
                    self._haar = self._load_haar()
                elif name != "center":
                    raise ValueError(f"unknown backend '{name}'")
                return name
            except Exception as e:  # noqa: BLE001 - fall through to next backend
                errors.append(f"{name}: {e}")
                log.warning("Face detector '%s' unavailable (%s)", name, e)
        raise RuntimeError("No face detector available: " + "; ".join(errors)
                           + ". Check the internet connection (YuNet downloads once) or install opencv-python 4.x.")

    def _load_yunet(self):
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("cv2.FaceDetectorYN missing (need OpenCV >= 4.5.4)")
        path = self.model_dir / "face_detection_yunet_2023mar.onnx"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            log.info("Downloading YuNet model to %s", path)
            tmp = path.with_suffix(f".{os.getpid()}.part")  # per-process: parallel workers must not share it
            try:
                urllib.request.urlretrieve(YUNET_URL, tmp)
                if tmp.stat().st_size < 100_000:  # an HTML/JSON error page, not a model
                    raise RuntimeError("YuNet download failed")
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
            os.replace(tmp, path)  # atomic; if another process won the race, same bytes
        return cv2.FaceDetectorYN.create(str(path), "", (320, 320), self.score_threshold, 0.3, 5000)

    @staticmethod
    def _load_haar():
        data = getattr(cv2, "data", None)
        xml = Path(getattr(data, "haarcascades", "")) / "haarcascade_frontalface_default.xml"
        if not xml.exists():
            raise RuntimeError("Haar cascade XML not bundled with this OpenCV build")
        cascade = cv2.CascadeClassifier(str(xml))
        if cascade.empty():
            raise RuntimeError("failed to load Haar cascade")
        return cascade

    # -- detection ------------------------------------------------------------ #
    def detect(self, img: np.ndarray) -> Box | None:
        """Largest/most confident face in ``img`` (BGR), in original pixel coords."""
        h, w = img.shape[:2]
        if self.backend == "center":
            side = min(h, w)
            return Box((w - side) / 2, (h - side) / 2, side, side, 1.0)

        scale = min(1.0, self.detect_max_side / max(h, w))
        small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
        sh, sw = small.shape[:2]

        boxes: list[Box] = []
        if self.backend == "yunet":
            self._yunet.setInputSize((sw, sh))
            _, faces = self._yunet.detect(small)
            if faces is not None:
                boxes = [Box(*map(float, f[:4]), float(f[-1])) for f in faces]
        else:  # haar
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            min_side = max(24, int(0.08 * min(sh, sw)))
            rects = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
            boxes = [Box(float(x), float(y), float(bw), float(bh)) for (x, y, bw, bh) in rects]

        if not boxes:
            return None
        # Most prominent face: largest area weighted by confidence.
        best = max(boxes, key=lambda b: b.area * b.score)
        return best.scaled(1.0 / scale)


# --------------------------------------------------------------------------- #
# Cropping
# --------------------------------------------------------------------------- #
def crop_face(img: np.ndarray, box: Box, size: int = 224, margin: float = 1.3) -> np.ndarray:
    """Square crop centred on ``box``, enlarged by ``margin``, padded at borders."""
    cx, cy = box.x + box.w / 2, box.y + box.h / 2
    side = max(box.w, box.h) * margin
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    h, w = img.shape[:2]
    pad = [max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w)]
    crop = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if any(pad):
        crop = cv2.copyMakeBorder(crop, *pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# Video frame sampling
# --------------------------------------------------------------------------- #
def sample_frame_indices(n_total: int, n_samples: int) -> list[int]:
    """``n_samples`` evenly spaced indices in ``[0, n_total)``."""
    if n_total <= 0 or n_samples <= 0:
        return []
    if n_samples >= n_total:
        return list(range(n_total))
    return np.linspace(0, n_total - 1, n_samples).round().astype(int).tolist()


def read_frames(video_path: str | Path, n_frames: int = 16) -> list[tuple[int, np.ndarray]]:
    """Read ``n_frames`` evenly spaced BGR frames from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:  # some containers don't report a count: read everything
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        idx = sample_frame_indices(len(frames), n_frames)
        return [(i, frames[i]) for i in idx]

    wanted = set(sample_frame_indices(total, n_frames))
    last = max(wanted)
    out = []
    for i in range(last + 1):
        if not cap.grab():  # grab() is cheap; only decode the frames we keep
            break
        if i in wanted:
            ok, f = cap.retrieve()
            if ok:
                out.append((i, f))
    cap.release()
    return out


def faces_from_frames(frames: list[tuple[int, np.ndarray]], detector: FaceDetector,
                      size: int = 224, margin: float = 1.3) -> list[tuple[int, np.ndarray]]:
    """Detect + crop one face per frame. If a frame has no detection, re-use the
    previous box (simple temporal smoothing); frames before the first detection
    are dropped."""
    out, last_box = [], None
    for idx, frame in frames:
        box = detector.detect(frame) or last_box
        if box is None:
            continue
        last_box = box
        out.append((idx, crop_face(frame, box, size=size, margin=margin)))
    return out


def faces_from_video(video_path: str | Path, detector: FaceDetector, n_frames: int = 16,
                     size: int = 224, margin: float = 1.3) -> list[tuple[int, np.ndarray]]:
    return faces_from_frames(read_frames(video_path, n_frames), detector, size, margin)


def faces_from_image(image_path_or_array, detector: FaceDetector, size: int = 224,
                     margin: float = 1.3) -> list[tuple[int, np.ndarray]]:
    img = image_path_or_array
    if not isinstance(img, np.ndarray):
        img = cv2.imread(str(image_path_or_array), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Cannot read image: {image_path_or_array}")
    return faces_from_frames([(0, img)], detector, size, margin)
