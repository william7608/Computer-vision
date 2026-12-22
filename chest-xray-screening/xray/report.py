"""One X-ray in, score and explanation out."""
import cv2
import numpy as np

from .model import occlusion_map, predict, prepare


def report(net, threshold, gray, device="cpu"):
    """Returns (probability, flagged, prepared image, RGB overlay of the occlusion map)."""
    img = prepare(gray)
    p = float(predict(net, img[None], device)[0])
    return p, p >= threshold, img, overlay(img, occlusion_map(net, img, device=device))


def overlay(img, heat):
    """Colour only where covering the image changed the score."""
    rgb = np.repeat(img[..., None], 3, 2).astype(np.float32)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    a = 0.6 * np.clip(heat * 1.5, 0, 1)[..., None]
    return np.uint8(rgb * (1 - a) + color * a)
