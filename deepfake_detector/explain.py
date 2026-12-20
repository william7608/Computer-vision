"""Where does the model see manipulation? Grad-CAM and occlusion maps.

* Grad-CAM (Selvaraju et al., 2017): weight the last conv feature maps by the
  gradient of the "fake" logit, sum, ReLU. Fast, one backward pass.
* Occlusion (Zeiler & Fergus, 2014; the course's Week 12 technique): slide a
  grey patch over the face and record how much the fake probability drops.
  Slower but model-agnostic, so it double-checks Grad-CAM.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image

from .dataset import build_transforms
from .model import gradcam_layer


def _to_input(crop_bgr: np.ndarray, size: int, device) -> torch.Tensor:
    tf = build_transforms(size, train=False)
    return tf(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)


def grad_cam(model, crop_bgr: np.ndarray, size: int = 224) -> tuple[np.ndarray, float]:
    """Heat-map in [0, 1] at ``size``x``size`` and the fake probability."""
    device = next(model.parameters()).device
    model.eval()
    acts, grads = {}, {}

    def fwd_hook(_, __, out):
        acts["a"] = out
        out.register_hook(lambda g: grads.__setitem__("g", g))

    h = gradcam_layer(model).register_forward_hook(fwd_hook)
    try:
        x = _to_input(crop_bgr, size, device).requires_grad_(True)
        with torch.enable_grad():
            logit = model(x).squeeze()
            model.zero_grad(set_to_none=True)
            logit.backward()
    finally:
        h.remove()
    a, g = acts["a"][0].detach(), grads["g"][0].detach()      # C,H,W
    cam = torch.relu((g.mean(dim=(1, 2))[:, None, None] * a).sum(0))
    cam = cam.cpu().numpy()
    cam = cv2.resize(cam, (size, size), interpolation=cv2.INTER_CUBIC)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, float(torch.sigmoid(logit.detach()).item())


@torch.no_grad()
def occlusion_map(model, crop_bgr: np.ndarray, size: int = 224, patch: int = 32,
                  stride: int = 16, batch: int = 64) -> tuple[np.ndarray, float]:
    """Drop in fake probability when each region is hidden (>0 = region looked fake)."""
    device = next(model.parameters()).device
    model.eval()
    x = _to_input(crop_bgr, size, device)
    base = torch.sigmoid(model(x).squeeze()).item()
    coords = [(y, xx) for y in range(0, size - patch + 1, stride) for xx in range(0, size - patch + 1, stride)]
    drops = []
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        xb = x.repeat(len(chunk), 1, 1, 1)
        for k, (y, xx) in enumerate(chunk):
            xb[k, :, y:y + patch, xx:xx + patch] = 0.0  # 0 == ImageNet mean after normalisation
        drops.append(base - torch.sigmoid(model(xb).squeeze(1)).cpu().numpy())
    drops = np.concatenate(drops)
    heat = np.zeros((size, size), np.float32)
    cnt = np.zeros((size, size), np.float32)
    for (y, xx), d in zip(coords, drops):
        heat[y:y + patch, xx:xx + patch] += d
        cnt[y:y + patch, xx:xx + patch] += 1
    heat /= np.maximum(cnt, 1)
    heat = np.clip(heat, 0, None)
    heat = heat / (heat.max() + 1e-8)
    return heat, base


def overlay(crop_bgr: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Heat-map blended over the crop (BGR, uint8)."""
    h, w = crop_bgr.shape[:2]
    heat = cv2.resize(heat, (w, h))
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(crop_bgr, 1 - alpha, color, alpha, 0)


def explanation_panel(model, crop_bgr: np.ndarray, size: int = 224, occlusion: bool = True) -> np.ndarray:
    """[face | Grad-CAM | occlusion] side by side, with the probability printed."""
    crop = cv2.resize(crop_bgr, (size, size))
    cam, p = grad_cam(model, crop, size)
    tiles = [crop, overlay(crop, cam)]
    if occlusion:
        occ, _ = occlusion_map(model, crop, size)
        tiles.append(overlay(crop, occ))
    panel = np.concatenate(tiles, axis=1)
    cv2.putText(panel, f"P(fake)={p:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, f"P(fake)={p:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return panel
