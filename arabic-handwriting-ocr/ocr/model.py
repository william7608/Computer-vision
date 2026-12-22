"""MobileNetV2 fine-tuned on letters."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .alphabet import LETTERS


def build(pretrained=True):
    net = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None)
    net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(net.last_channel, len(LETTERS)))
    return net


def to_input(x):
    """N x 1 x 32 x 32 in 0..1 -> N x 3 x 96 x 96, the smallest size the backbone works well at."""
    x = F.interpolate(x, size=96, mode="bilinear", align_corners=False)
    return (x.expand(-1, 3, -1, -1) - 0.45) / 0.225


def save(net, path):
    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, path)


def load(path, device="cpu"):
    net = build(False)
    state = torch.load(path, map_location=device, weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return net.to(device).eval()


@torch.no_grad()
def predict(net, X, device="cpu", bs=512):
    """Class probabilities for uint8 letters N x 32 x 32."""
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        x = torch.as_tensor(np.ascontiguousarray(X[i:i + bs])).to(device).float()[:, None] / 255
        out.append(net(to_input(x)).softmax(1).cpu())
    return torch.cat(out).numpy()
