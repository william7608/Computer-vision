"""Transfer-learning classifier: ImageNet backbone + new 1-logit head.

Two-stage training, as in the course's Week 12 recipe:
  1. freeze the backbone, train only the new head;
  2. (optional) unfreeze the last ``n`` backbone blocks and fine-tune with a
     smaller learning rate.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models

ARCHS = {
    # name: (torchvision constructor, name of its weights enum)
    "efficientnet_b0": (models.efficientnet_b0, "EfficientNet_B0_Weights"),
    "mobilenet_v2": (models.mobilenet_v2, "MobileNet_V2_Weights"),
    "resnet18": (models.resnet18, "ResNet18_Weights"),
    "resnet50": (models.resnet50, "ResNet50_Weights"),
}


def build_model(arch: str = "efficientnet_b0", pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {list(ARCHS)}")
    ctor, wname = ARCHS[arch]
    weights = getattr(models, wname).DEFAULT if pretrained else None
    m = ctor(weights=weights)
    if arch.startswith("resnet"):
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, 1))
    else:  # efficientnet / mobilenet: classifier = [Dropout, Linear]
        in_f = m.classifier[-1].in_features
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 1))
    m.arch = arch  # remembered for checkpoints / Grad-CAM
    return m


def backbone_blocks(m: nn.Module) -> list[nn.Module]:
    """Backbone stages in input->output order (used for partial unfreezing)."""
    if m.arch.startswith("resnet"):
        return [nn.Sequential(m.conv1, m.bn1), m.layer1, m.layer2, m.layer3, m.layer4]
    return list(m.features)


def head(m: nn.Module) -> nn.Module:
    return m.fc if m.arch.startswith("resnet") else m.classifier


def gradcam_layer(m: nn.Module) -> nn.Module:
    """Last convolutional stage - the usual Grad-CAM target."""
    return backbone_blocks(m)[-1]


def set_trainable(m: nn.Module, unfreeze_last: int = 0) -> None:
    """Freeze everything except the head and the last ``unfreeze_last`` blocks.

    Frozen BatchNorm layers are also put in eval mode by ``freeze_bn_eval`` so
    their running statistics stay at the ImageNet values.
    """
    for p in m.parameters():
        p.requires_grad = False
    for p in head(m).parameters():
        p.requires_grad = True
    if unfreeze_last > 0:
        for blk in backbone_blocks(m)[-unfreeze_last:]:
            for p in blk.parameters():
                p.requires_grad = True


def freeze_bn_eval(m: nn.Module) -> None:
    """Call after ``model.train()``: BN layers whose params are frozen -> eval."""
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in mod.parameters(recurse=False)):
                mod.eval()


def count_params(m: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return trainable, total


def save_checkpoint(m: nn.Module, path: str | Path, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": m.arch, "state_dict": m.state_dict(), **meta}, path)


def load_checkpoint(path: str | Path, device="cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ckpt["arch"], pretrained=False)
    m.load_state_dict(ckpt["state_dict"])
    m.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return m, meta
