"""Train the letter classifiers.

    python train.py --data data          about 5 minutes on a laptop GPU

baseline: HOG + kNN on AHCD
ahcd:     MobileNetV2 (ImageNet) fine-tuned on AHCD only
joint:    the same network fine-tuned on AHCD and Hijja together
"""
import argparse
import copy
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsClassifier

from ocr.data import ahcd, hijja
from ocr.model import build, predict, save, to_input


def hog(X):
    d = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
    return np.stack([np.sqrt(d.compute(a).ravel()) for a in X])


def augment(x, rng):
    """Rotation, shear, scale, shift and stroke thickness. Never flipped: mirrored letters do not exist."""
    n, d = len(x), x.device
    r = lambda a, b: a + (b - a) * torch.rand(n, device=d, generator=rng)
    ang, sx, sy, sh = r(-.22, .22), r(.85, 1.2), r(.85, 1.2), r(-.2, .2)
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([c * sx, -s * sy + sh, r(-.1, .1)], 1), torch.stack([s * sx, c * sy, r(-.1, .1)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    u = r(0, 1).view(-1, 1, 1, 1)
    thick = F.max_pool2d(x, 3, 1, 1)
    x = torch.where(u < 0.2, 0.5 * x + 0.5 * thick, x)
    x = torch.where(u > 0.85, F.avg_pool2d(x, 3, 1, 1), x)
    return (x * r(.7, 1.2).view(-1, 1, 1, 1)).clamp(0, 1)


def fit(X, y, device, epochs, lr=1e-3, bs=256, seed=0):
    torch.manual_seed(seed)
    net = build().to(device)
    order = np.random.default_rng(seed).permutation(len(y))
    va, tr = order[:len(y) // 10], order[len(y) // 10:]
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.02)
    steps = epochs * (len(tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr * 2, total_steps=steps, pct_start=0.2)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    Xg, Y = torch.as_tensor(X).to(device), torch.as_tensor(y).to(device).long()
    gen, best, t = torch.Generator(device).manual_seed(seed), (0, None), time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.as_tensor(tr, device=device)[torch.randperm(len(tr), device=device)]
        for k in range(len(tr) // bs):
            b = perm[k * bs:(k + 1) * bs]
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                x = to_input(augment(Xg[b].float()[:, None] / 255, gen))
                loss = F.cross_entropy(net(x), Y[b], label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        acc = (predict(net, X[va], device).argmax(1) == y[va]).mean()
        if acc >= best[0]:
            best = (acc, copy.deepcopy(net.state_dict()))
        if (ep + 1) % 5 == 0:
            print(f"epoch {ep + 1}: loss {loss.item():.3f}, validation {acc:.2%}, {time.time() - t:.0f} s", flush=True)
    net.load_state_dict(best[1])
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (X, y, _), (Xt, yt, _) = ahcd(args.data, "Train"), ahcd(args.data, "Test")
    Xh, yh, Xht, yht = hijja(args.data)
    print(f"AHCD {len(y)}/{len(yt)}, Hijja {len(yh)}/{len(yht)} letters (train/test)")
    out = {"y_ahcd": yt, "y_hijja": yht}
    knn = KNeighborsClassifier(5, weights="distance").fit(hog(X), y)
    out["baseline_ahcd"], out["baseline_hijja"] = knn.predict_proba(hog(Xt)), knn.predict_proba(hog(Xht))
    Path("models").mkdir(exist_ok=True)
    for name, A, b in (("ahcd", X, y), ("joint", np.concatenate([X, Xh]), np.concatenate([y, yh]))):
        net = fit(A, b, device, args.epochs)
        out[f"{name}_ahcd"], out[f"{name}_hijja"] = predict(net, Xt, device), predict(net, Xht, device)
        save(net, f"models/{name}.pt")
    for name in ("baseline", "ahcd", "joint"):
        print(f"{name:9s} AHCD {(out[name + '_ahcd'].argmax(1) == yt).mean():.2%}   Hijja {(out[name + '_hijja'].argmax(1) == yht).mean():.2%}")
    np.savez_compressed(Path(args.data) / "predictions.npz", **out)


if __name__ == "__main__":
    main()
