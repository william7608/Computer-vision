"""The stages in order. `run` returns every intermediate image so a user interface
can step through them."""
from dataclasses import dataclass

import cv2
import numpy as np

from . import color
from .demosaic import METHODS, masks

STAGES = [
    ("Sensor mosaic", "What the sensor records: one brightness value per pixel, each behind a red, green or blue "
                      "filter. The filters are tinted here so the pattern is visible."),
    ("Black level", "A sensor reports a small value even in the dark. Subtract it and scale the range to 0-1."),
    ("Demosaic", "Two of the three colours are missing at every pixel. Estimate them from the neighbours. "
                 "The green cast is normal: green filters let more light through."),
    ("White balance", "Scale red and blue so that gray objects come out gray under the light of the scene."),
    ("Colour matrix", "The filters do not match what our eyes see. A 3x3 matrix, measured for this camera, "
                      "converts its colours to sRGB."),
    ("Exposure + gamma", "Sensors count light linearly, eyes do not. Brighten to middle gray, roll off the "
                         "highlights and apply the display curve."),
    ("Denoise + sharpen", "Smooth colour noise, then add a little local contrast to the edges."),
]


@dataclass
class Settings:
    demosaic: str = "malvar"
    white_balance: str = "as shot"
    gamma: float = 2.2
    exposure: float = 0.0        # stops on top of the automatic exposure
    denoise: float = 0.5         # 0..1
    sharpen: float = 0.5         # 0..1
    brighten: bool = False       # show stages 1-5 brighter; the data itself is not changed


def run(raw, s=Settings()):
    """Return (list of RGB uint8 images, info dict)."""
    show = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    out, info = [], {}
    boost = 1.0
    m = masks(raw.mosaic.shape, raw.pattern)
    if s.brighten:
        boost = float(np.clip(0.8 * raw.white / max(np.percentile(raw.mosaic, 98), 1), 1, 8))
    out.append(show((raw.mosaic / raw.white * boost)[..., None] * (0.25 + 0.75 * m)))

    black = np.empty_like(raw.mosaic)
    for i in range(4):
        black[i // 2::2, i % 2::2] = raw.black[i]
    lin = np.clip((raw.mosaic - black) / (raw.white - black), 0, 1).astype(np.float32)
    out.append(show(boost * lin[..., None] * (0.25 + 0.75 * m)))

    rgb = np.clip(METHODS[s.demosaic](lin, raw.pattern), 0, 1)
    out.append(show(boost * rgb))

    g = color.gains(rgb, s.white_balance, raw.as_shot)
    info["gains"] = g
    # Divide by the smallest gain so a saturated pixel stays white in all channels
    rgb = np.clip(rgb * np.float32(g), 0, float(g.min()))
    rgb /= float(g.min())
    out.append(show(boost * rgb))

    rgb = color.apply_ccm(rgb, raw.ccm)
    out.append(show(boost * rgb))

    e = color.auto_exposure(rgb) * 2 ** s.exposure
    info["exposure"] = e
    rgb = color.encode(color.shoulder(rgb * e), s.gamma).astype(np.float32)
    out.append(show(rgb))

    out.append(show(finish(rgb, s.denoise, s.sharpen)))
    return out, info


def finish(rgb, denoise, sharpen):
    """Work in YCrCb: colour can be smoothed strongly, brightness only lightly."""
    ycc = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    if denoise > 0:
        for c in (1, 2):
            ycc[..., c] = cv2.bilateralFilter(ycc[..., c], 7, 0.15 * denoise, 3)
        ycc[..., 0] = cv2.bilateralFilter(ycc[..., 0], 5, 0.05 * denoise, 1.5)
    if sharpen > 0:
        y = ycc[..., 0]
        ycc[..., 0] = y + sharpen * 1.2 * (y - cv2.GaussianBlur(y, (0, 0), 1.2))
    return cv2.cvtColor(np.clip(ycc, 0, 1), cv2.COLOR_YCrCb2RGB)
