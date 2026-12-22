"""MobileNetV2 with a new 10-class head, plus Grad-CAM."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .data import CLASSES

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
SIZE = 224


def build(pretrained=True):
    net = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None)
    net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(net.last_channel, len(CLASSES)))
    return net


def load(path, device="cpu"):
    net = build(pretrained=False)
    state = torch.load(path, map_location=device, weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return net.to(device).eval()


def save(net, path):
    """Half precision keeps the file under 5 MB; accuracy does not change."""
    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, path)


def resize(bgr, size=SIZE):
    """Centre square crop, then resize. Returns RGB uint8."""
    h, w = bgr.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return cv2.resize(bgr[y:y + s, x:x + s], (size, size), interpolation=cv2.INTER_AREA)[..., ::-1]


def to_tensor(rgb_batch, device="cpu"):
    """uint8 N x H x W x 3 -> normalised float N x 3 x H x W."""
    x = torch.as_tensor(np.ascontiguousarray(rgb_batch)).to(device).permute(0, 3, 1, 2).float() / 255
    return (x - MEAN.to(device)) / STD.to(device)


def predict(net, rgb, device="cpu"):
    with torch.no_grad():
        return net(to_tensor(rgb[None], device)).softmax(1)[0].cpu().numpy()


def grad_cam(net, rgb, target=None, device="cpu"):
    """Which regions of the last feature map raise the score of the chosen class."""
    x = to_tensor(rgb[None], device)
    with torch.enable_grad():
        feats = net.features(x).detach().requires_grad_(True)
        score = net.classifier(feats.mean((2, 3)))[0]
        k = int(score.argmax()) if target is None else target
        grad, = torch.autograd.grad(score[k], feats)
    cam = F.relu((grad.mean((2, 3), keepdim=True) * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    return cam / (cam.max() + 1e-9), k


def heat_overlay(rgb, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (0.55 * rgb + 0.45 * heat).astype(np.uint8)
