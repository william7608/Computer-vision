"""DenseNet-121 with one output: the probability of pneumonia."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121

SIZE = 224


def build(pretrained=True):
    net = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1024, 1))
    return net


def prepare(gray):
    """Pad to a square (cropping could remove part of a lung), resize, stretch contrast."""
    h, w = gray.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    img = cv2.copyMakeBorder(gray, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT)
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(img[img > 0], (1, 99)) if (img > 0).any() else (0, 255)
    return np.clip((img.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)


def to_tensor(X, device="cpu"):
    """uint8 N x H x W -> normalised N x 3 x H x W."""
    x = torch.as_tensor(np.ascontiguousarray(X)).to(device).float()[:, None] / 255
    return normalise(x)


def normalise(x):
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x.expand(-1, 3, -1, -1) - mean) / std


def save(net, path, **info):
    """Half precision: 14 MB instead of 28."""
    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, path)
    Path(path).with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def load(path, device="cpu"):
    """Returns (network, decision threshold)."""
    net = build(False)
    state = torch.load(path, map_location=device, weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    info = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    return net.to(device).eval(), info["threshold"]


@torch.no_grad()
def predict(net, X, device="cpu", bs=128):
    """Probability of pneumonia for prepared images (N x H x W uint8)."""
    net.eval()
    with torch.autocast(device, enabled=device == "cuda"):
        return torch.cat([torch.sigmoid(net(to_tensor(X[i:i + bs], device)).float())[:, 0].cpu()
                          for i in range(0, len(X), bs)]).numpy()


def occlusion_map(net, img, patch=40, stride=12, device="cpu"):
    """Cover one square at a time and record how far the pneumonia score (logit) falls.
    High values mark the areas the decision depends on."""
    ys = range(0, SIZE - patch + 1, stride)
    boxes = [(y, x) for y in ys for x in ys]
    batch = np.repeat(img[None], len(boxes) + 1, 0)
    for k, (y, x) in enumerate(boxes):
        batch[k + 1, y:y + patch, x:x + patch] = int(img.mean())
    with torch.no_grad():
        s = torch.cat([net(to_tensor(batch[i:i + 64], device))[:, 0] for i in range(0, len(batch), 64)]).cpu().numpy()
    heat, count = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    for k, (y, x) in enumerate(boxes):
        heat[y:y + patch, x:x + patch] += s[0] - s[k + 1]
        count[y:y + patch, x:x + patch] += 1
    heat = np.maximum(heat / np.maximum(count, 1), 0)
    return cv2.GaussianBlur(heat / (heat.max() + 1e-9), (0, 0), 6)
