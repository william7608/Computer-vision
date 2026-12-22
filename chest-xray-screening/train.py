"""Train in two steps: (1) frozen ImageNet backbone with a new head, (2) fine-tuning.

    python train.py --data data          about 5 minutes on a laptop GPU
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from xray.data import load_split, split_by_patient
from xray.model import build, normalise, predict, save, to_tensor


def augment(x, rng):
    """Small rotations, zoom, shifts and exposure changes. No flips: the heart is on one side."""
    n, d = len(x), x.device
    r = lambda a, b: a + (b - a) * torch.rand(n, device=d, generator=rng)
    ang, zoom = r(-0.2, 0.2), r(0.8, 1.1)
    c, s = torch.cos(ang) * zoom, torch.sin(ang) * zoom
    theta = torch.stack([torch.stack([c, -s, r(-.1, .1)], 1), torch.stack([s, c, r(-.1, .1)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    v = lambda a, b: r(a, b).view(-1, 1, 1, 1)
    x = x.clamp(1e-4, 1) ** v(0.7, 1.4)                         # X-ray exposure acts like gamma
    x = (x - 0.5) * v(0.75, 1.25) + 0.5 + v(-0.08, 0.08)
    soft = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, 1)
    x = torch.where(v(0, 1) < 0.3, soft, x)                     # scanners differ in sharpness
    return (x + 0.02 * torch.randn(x.shape, device=d, generator=rng)).clamp(0, 1)


def fit_head(X, y, Xv, yv, device):
    """Backbone fixed: extract the 1024 features once and train only the new layer."""
    net = build().to(device).eval()

    @torch.no_grad()
    def feats(A):
        return torch.cat([F.relu(net.features(to_tensor(A[i:i + 128], device))).mean((2, 3)) for i in range(0, len(A), 128)])
    f, fv, t = feats(X), feats(Xv), torch.tensor(y, device=device).float()
    pos_weight = torch.tensor((y == 0).sum() / (y == 1).sum(), device=device).float()
    opt = torch.optim.AdamW(net.classifier.parameters(), 1e-3, weight_decay=1e-2)
    for _ in range(40):
        net.classifier.train()
        for b in torch.randperm(len(f), device=device).split(128):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(net.classifier(f[b])[:, 0], t[b], pos_weight=pos_weight).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        print(f"frozen: validation AUC {roc_auc_score(yv, net.classifier(fv)[:, 0].cpu()):.4f}")
    return net


def finetune(net, X, y, Xv, yv, device, epochs, lr=2e-4, bs=32):
    net = copy.deepcopy(net)
    pos_weight = torch.tensor((y == 0).sum() / (y == 1).sum(), device=device).float()
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05)
    steps = epochs * (len(X) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.2)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    gen, order, best = torch.Generator(device).manual_seed(0), np.random.default_rng(0), (0, None)
    for ep in range(epochs):
        net.train()
        t0, perm = time.time(), order.permutation(len(X))
        for k in range(len(X) // bs):
            b = np.sort(perm[k * bs:(k + 1) * bs])
            x = normalise(augment(torch.as_tensor(X[b]).to(device).float()[:, None] / 255, gen))
            target = torch.tensor(y[b], device=device).float() * 0.94 + 0.03        # label smoothing
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], target, pos_weight=pos_weight)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        auc = roc_auc_score(yv, predict(net, Xv, device))
        print(f"epoch {ep + 1:2d}  loss {loss.item():.3f}  validation AUC {auc:.4f}  {time.time() - t0:.0f} s", flush=True)
        if auc >= best[0]:
            best = (auc, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[1])
    return net


def pick_threshold(p, y, sensitivity=0.98):
    """Highest threshold that still catches this share of the validation pneumonias.
    Screening should miss few patients, so sensitivity is fixed first."""
    return float(np.quantile(p[y == 1], 1 - sensitivity))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    X, y, names = load_split(args.data, "train")
    tr, va = split_by_patient(y, names)
    Xt, yt, nt = load_split(args.data, "test")
    print(f"train {len(tr)}, validation {len(va)}, test {len(yt)}")
    Path("models").mkdir(exist_ok=True)
    out = {"y": yt, "names": nt, "train_names": names}
    frozen = fit_head(X[tr], y[tr], X[va], y[va], device)
    tuned = finetune(frozen, X[tr], y[tr], X[va], y[va], device, args.epochs)
    for name, net in (("frozen", frozen), ("finetuned", tuned)):
        pv = predict(net, X[va], device)
        out[f"{name}_p"], out[f"{name}_t"] = predict(net, Xt, device), pick_threshold(pv, y[va])
        print(f"{name}: threshold {out[f'{name}_t']:.3f}, validation AUC {roc_auc_score(y[va], pv):.4f}")
    save(tuned, "models/densenet121.pt", threshold=out["finetuned_t"], validation_sensitivity=0.98)
    np.savez_compressed(Path(args.data) / "predictions.npz", **out)


if __name__ == "__main__":
    main()
