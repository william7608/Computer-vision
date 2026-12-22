"""Density regression: an image goes in, people per 8 x 8 pixel cell come out."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import VGG16_BN_Weights, vgg16_bn

STRIDE = 8
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class DensityNet(nn.Module):
    """The first ten convolutions of VGG-16, pretrained on ImageNet, then dilated
    convolutions that widen the view without losing resolution (as in CSRNet, but narrower)."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.front = vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None).features[:33]
        layers, c = [], 512
        for out, dil in ((256, 2), (128, 2), (128, 3), (64, 2)):
            layers += [nn.Conv2d(c, out, 3, padding=dil, dilation=dil, bias=False), nn.BatchNorm2d(out), nn.ReLU(True)]
            c = out
        self.back = nn.Sequential(*layers, nn.Conv2d(c, 1, 1))

    def forward(self, x):
        return F.softplus(self.back(self.front(x)) - 3)


def splat(pts, h, w, blur=1.0):
    """Head positions -> density on the h x w cell grid. The sum equals the number of heads."""
    d = np.zeros((h, w), np.float32)
    if len(pts):
        x, y = pts[:, 0] / STRIDE - 0.5, pts[:, 1] / STRIDE - 0.5
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        for dx in (0, 1):
            for dy in (0, 1):
                wgt = (1 - abs(x - x0 - dx)) * (1 - abs(y - y0 - dy))
                np.add.at(d, (np.clip(y0 + dy, 0, h - 1), np.clip(x0 + dx, 0, w - 1)), wgt)
    return cv2.GaussianBlur(d, (0, 0), blur, borderType=cv2.BORDER_REFLECT) if blur else d


def to_tensor(bgr, device="cpu"):
    """Pads to a multiple of 8 on the right and bottom."""
    h, w = bgr.shape[:2]
    img = cv2.copyMakeBorder(bgr, 0, -h % STRIDE, 0, -w % STRIDE, cv2.BORDER_REPLICATE)
    x = torch.as_tensor(np.ascontiguousarray(img[..., ::-1])).to(device).permute(2, 0, 1)[None].float().contiguous() / 255
    return normalise(x)


def normalise(x):
    m, s = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x - m) / s


@torch.no_grad()
def density(net, bgr, device="cpu"):
    """People per 8 x 8 cell. The sum is the estimated count."""
    with torch.autocast(device, enabled=device == "cuda"):
        return net(to_tensor(bgr, device))[0, 0].float().cpu().numpy()


def save(net, path):
    """Half precision: 17 MB instead of 34."""
    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, path)


def load(path, device="cpu"):
    net = DensityNet(False)
    state = torch.load(path, map_location=device, weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return net.to(device).eval()
