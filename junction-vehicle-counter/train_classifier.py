"""Train the vehicle-type CNN on UA-DETRAC crops and export it to ONNX.

    python train_classifier.py --data data

A fifth class, "road", teaches it to reject headlight glare and shadows.
Cameras used for the counting test are left out completely.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from dataset import annotations, ignore_mask
from traffic.classifier import CLASSES, MEAN, SIZE, STD, crop

KIND = {"car": 0, "van": 1, "bus": 2, "others": 3}          # DETRAC "others" is mostly trucks
TEST_CAMERAS = ("MVI_4071", "MVI_4085", "MVI_4096", "MVI_4106", "MVI_4107", "MVI_6354", "MVI_6355",
                "MVI_3977", "MVI_3978", "MVI_3985")
VAL_CAMERAS = ("MVI_4020", "MVI_4014", "MVI_4015", "MVI_3976", "MVI_4074", "MVI_2003", "MVI_3980", "MVI_6352")


def road_boxes(rows, ign, w, h, rng):
    """Boxes without a vehicle: half of them right beside or in front of one, where
    headlight beams and shadows fall."""
    if not rows:
        return
    cars = np.array([r[2:] for r in rows] + [(x, y, x + bw, y + bh) for x, y, bw, bh in ign], float)
    made = 0
    for k in range(30):
        x0, y0, x1, y1 = rows[rng.integers(len(rows))][2:]
        bw, bh = (x1 - x0) * rng.uniform(0.5, 1.5), (y1 - y0) * rng.uniform(0.5, 1.8)
        if k % 2:
            cx, cy = (x0 + x1) / 2 + rng.uniform(-1, 1) * (x1 - x0), (y0 + y1) / 2 + rng.uniform(-0.3, 1.8) * (y1 - y0)
        else:
            cx, cy = rng.uniform(0.05, 0.95) * w, rng.uniform(0.15, 0.95) * h
        b = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
        inter = np.clip(np.minimum(cars[:, 2:], b[2:]) - np.maximum(cars[:, :2], b[:2]), 0, None).prod(1)
        if b.min() < 2 or b[2] > w - 2 or b[3] > h - 2 or min(bw, bh) < 15 or inter.sum() > 0.12 * bw * bh:
            continue
        yield b
        made += 1
        if made == 4:
            return


def collect(root, rng):
    """Crops from every 40th frame, shifted and scaled like real blob boxes."""
    X, y, cam = [], [], []
    for d in sorted((Path(root) / "images").iterdir()):
        if d.name.startswith(TEST_CAMERAS):
            continue
        ann, ign = annotations(root, d.name)
        for f in sorted(d.glob("*.jpg")):
            no = int(f.stem[-5:])
            if (no - 1) % 40:
                continue
            img = cv2.imread(str(f))
            h, w = img.shape[:2]
            for _, kind, x0, y0, x1, y1 in ann.get(no, []):
                bw, bh = x1 - x0, y1 - y0
                if kind not in KIND or min(bw, bh) < 22 or x0 < 3 or y0 < 3 or x1 > w - 3 or y1 > h - 3:
                    continue
                for _ in range(1 if kind == "car" else 2):
                    dx, dy = rng.normal(0, 0.06, 2) * (bw, bh)
                    s = rng.uniform(0.88, 1.15)
                    cx, cy = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
                    X.append(crop(img, (cx - bw * s / 2, cy - bh * s / 2, cx + bw * s / 2, cy + bh * s / 2)))
                    y.append(KIND[kind])
                    cam.append(d.name)
            for b in road_boxes(ann.get(no, []), ign, w, h, rng):
                X.append(crop(img, b))
                y.append(4)
                cam.append(d.name)
    return np.array(X), np.array(y), np.array(cam)


def tensor(X, device):
    x = torch.as_tensor(np.ascontiguousarray(X[..., ::-1])).to(device).permute(0, 3, 1, 2).float() / 255
    m, s = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x - m) / s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    cache = Path(args.data) / "crops.npz"
    if cache.exists():
        X, y, cam = (np.load(cache)[k] for k in ("X", "y", "cam"))
    else:
        X, y, cam = collect(args.data, rng)
        np.savez(cache, X=X, y=y, cam=cam)
    val = np.array([c.startswith(VAL_CAMERAS) for c in cam])
    tr = np.where(~val)[0]
    print(f"train {np.bincount(y[tr])}, validation {np.bincount(y[val])} (car, van, bus, truck, road)")

    net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(576, len(CLASSES)))
    net = net.to(device)
    p = 1 / np.sqrt(np.bincount(y[tr]))[y[tr]]              # rarer classes drawn more often
    p /= p.sum()
    steps = args.epochs * len(tr) // 128
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    net.train()
    for k in range(steps):
        i = rng.choice(tr, 128, p=p)
        x = tensor(X[i], device)
        if rng.random() < 0.5:
            x = x.flip(3)
        x = x * torch.empty(len(x), 1, 1, 1, device=device).uniform_(0.6, 1.4)
        x = x + torch.empty(len(x), 1, 1, 1, device=device).uniform_(-0.5, 0.5)
        loss = loss_fn(net(x), torch.as_tensor(y[i], device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if k % 200 == 0:
            print(f"step {k}/{steps}  loss {loss.item():.3f}", flush=True)
    net.eval()
    with torch.no_grad():
        pred = np.concatenate([net(tensor(X[val][i:i + 256], device)).argmax(1).cpu().numpy() for i in range(0, val.sum(), 256)])
    print(classification_report(y[val], pred, target_names=CLASSES, digits=3))
    print(confusion_matrix(y[val], pred))
    Path("models").mkdir(exist_ok=True)
    torch.onnx.export(net.cpu(), torch.zeros(1, 3, SIZE, SIZE), "models/vehicle_type.onnx", opset_version=13,
                      input_names=["image"], output_names=["scores"], dynamo=False)


if __name__ == "__main__":
    main()
