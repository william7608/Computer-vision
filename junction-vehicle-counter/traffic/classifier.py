"""Vehicle type from a crop: a small CNN run through OpenCV, so no PyTorch at run time."""
import cv2
import numpy as np

CLASSES = ["car", "van", "bus", "truck", "road"]        # "road": headlight glare, shadow, no vehicle
SIZE = 96
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def crop(img, box, margin=0.1):
    """Square crop around a box, so the shape of the vehicle is not distorted."""
    h, w = img.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    r = max(box[2] - box[0], box[3] - box[1]) * (0.5 + margin)
    x0, y0, x1, y1 = (int(round(v)) for v in (cx - r, cy - r, cx + r, cy + r))
    inside = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if inside.size == 0:
        return np.zeros((SIZE, SIZE, 3), np.uint8)
    pad = cv2.copyMakeBorder(inside, max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w), cv2.BORDER_REPLICATE)
    return cv2.resize(pad, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


class VehicleClassifier:
    def __init__(self, path="models/vehicle_type.onnx"):
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def __call__(self, crops):
        """Class probabilities, one row per crop."""
        out = []
        for c in crops:
            x = ((c[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
            self.net.setInput(x)
            z = self.net.forward().ravel()
            z = np.exp(z - z.max())
            out.append(z / z.sum())
        return np.array(out)


def classify_tracks(tracks, img, classifier, every=3, wanted=8):
    """Add votes to tracks seen in this frame. Cropping a few frames is enough."""
    h, w = img.shape[:2]
    for t in tracks:
        x0, y0, x1, y1 = t.box
        whole = x0 > 2 and y0 > 2 and x1 < w - 2 and y1 < h - 2
        if t.hits >= 2 and t.missed == 0 and whole and t.hits % every == 0:
            t.votes.append(classifier([crop(img, t.box)])[0])
            del t.votes[:-wanted]           # the newest views: closer, sharper


def label(track):
    """Vehicle type from the averaged votes, or None if the vehicle was never seen whole."""
    return CLASSES[int(np.mean(track.votes, axis=0)[:4].argmax())] if track.votes else None


def is_vehicle(track):
    """False when the votes say that this moving blob is light or shadow on the road."""
    return not track.votes or np.mean(track.votes, axis=0)[4] < 0.5
