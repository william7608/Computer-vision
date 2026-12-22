"""Train the three models and save their test predictions.

    python train.py --data data          about 10 minutes on a laptop GPU

1. classical: HSV histogram + LBP, kNN (k chosen on validation leaves)
2. frozen:    MobileNetV2 features stay fixed, only the new head is trained
3. finetuned: the whole network continues from (2) with strong augmentation
4. field:     like (3), plus PlantDoc's training photos from real fields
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

from leaf.classical import describe
from leaf.data import CLASSES, plantdoc, plantvillage
from leaf.model import MEAN, STD, build, resize, save, to_tensor


def read(items, cache):
    """All images as one uint8 array (RGB, 224 x 224), cached on disk."""
    if not cache.exists():
        np.save(cache, np.stack([resize(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)) for p, _ in items]))
    return np.load(cache), np.array([l for _, l in items])


def augment(x, rng):
    """Per-image random rotation, zoom, shift, flip, colour and blur, on the GPU."""
    n, d = len(x), x.device
    r = lambda a, b: a + (b - a) * torch.rand(n, device=d, generator=rng)
    ang, zoom = r(-np.pi, np.pi), r(0.55, 1.1)
    flip = torch.where(r(0, 1) < 0.5, -1.0, 1.0)
    c, s = torch.cos(ang) * zoom, torch.sin(ang) * zoom
    theta = torch.stack([torch.stack([c * flip, -s, r(-.2, .2)], 1), torch.stack([s * flip, c, r(-.2, .2)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    v = lambda a, b: r(a, b).view(-1, 1, 1, 1)
    x = x * v(0.6, 1.4)                                                      # brightness
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * v(0.6, 1.4) + m                                            # contrast
    g = x.mean(1, keepdim=True)
    x = (x - g) * v(0.6, 1.4) + g                                            # saturation
    x = x * (1 + 0.12 * (2 * torch.rand(n, 3, 1, 1, device=d, generator=rng) - 1))     # colour of the light
    soft = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), 5, 1)
    return torch.where(v(0, 1) < 0.25, soft, x).clamp(0, 1)


@torch.no_grad()
def predict(net, X, device, bs=256):
    net.eval()
    with torch.autocast(device, enabled=device == "cuda"):
        return torch.cat([net(to_tensor(X[i:i + bs], device)).float().softmax(1).cpu() for i in range(0, len(X), bs)]).numpy()


def class_weights(y, device):
    """Yellow leaf curl has 14 times more photos than mosaic virus."""
    n = np.bincount(y, minlength=len(CLASSES))
    w = np.sqrt(n.max() / np.maximum(n, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32, device=device)


def train_head(X, y, Xv, yv, device):
    """Frozen backbone: compute the 1280 features once, then fit the head on them."""
    net = build().to(device).eval()

    @torch.no_grad()
    def feats(A):
        return torch.cat([net.features(to_tensor(A[i:i + 256], device)).mean((2, 3)) for i in range(0, len(A), 256)])
    F_, Fv, Y = feats(X), feats(Xv), torch.tensor(y, device=device)
    head = net.classifier
    opt = torch.optim.AdamW(head.parameters(), 2e-3, weight_decay=1e-3)
    w, best = class_weights(y, device), (0, None)
    for ep in range(40):
        head.train()
        for b in torch.randperm(len(F_), device=device).split(256):
            opt.zero_grad()
            F.cross_entropy(head(F_[b]), Y[b], weight=w).backward()
            opt.step()
        head.eval()
        acc = (head(Fv).argmax(1).cpu().numpy() == yv).mean()
        if acc > best[0]:
            best = (acc, copy.deepcopy(head.state_dict()))
    head.load_state_dict(best[1])
    print(f"frozen backbone: best validation accuracy {best[0]:.2%}")
    return net


def finetune(net, X, y, Xv, yv, device, epochs=12, lr=1e-3, repeat=None):
    """One-cycle fine-tuning. `repeat` repeats rare but valuable images in each epoch."""
    net = copy.deepcopy(net)
    back = [p for n, p in net.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": back, "lr": lr}, {"params": net.classifier.parameters(), "lr": lr * 3}], weight_decay=0.02)
    idx = np.arange(len(X)) if repeat is None else np.repeat(np.arange(len(X)), repeat)
    bs, steps = 96, epochs * (len(idx) // 96)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr * 3], total_steps=steps, pct_start=0.2)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    gen, order = torch.Generator(device).manual_seed(0), np.random.default_rng(0)
    w, best = class_weights(y, device), (0, None)
    for ep in range(epochs):
        net.train()
        t, perm = time.time(), order.permutation(idx)
        for k in range(len(idx) // bs):
            b = np.sort(perm[k * bs:(k + 1) * bs])
            x = torch.as_tensor(X[b]).to(device).permute(0, 3, 1, 2).float() / 255
            x = (augment(x, gen) - MEAN.to(device)) / STD.to(device)
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                loss = F.cross_entropy(net(x), torch.tensor(y[b], device=device), weight=w, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        acc = (predict(net, Xv, device).argmax(1) == yv).mean()
        print(f"epoch {ep + 1:2d}  loss {loss.item():.3f}  validation {acc:.2%}  {time.time() - t:.0f} s", flush=True)
        if acc >= best[0]:
            best = (acc, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[1])
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    root = Path(args.data)
    lab, field = plantvillage(root), plantdoc(root)
    D = {k: read(v, root / f"lab_{k}.npy") for k, v in lab.items()}
    D.update({f"field_{k}": read(v, root / f"field_{k}.npy") for k, v in field.items()})
    print({k: len(v[1]) for k, v in D.items()})
    (X, y), (Xv, yv) = D["train"], D["val"]
    tests = {"lab": D["test"], "field": D["field_test"], "field_all": (np.concatenate([D["field_train"][0], D["field_test"][0]]),
                                                                      np.concatenate([D["field_train"][1], D["field_test"][1]]))}
    probs = {f"y_{t}": tests[t][1] for t in tests}

    t = time.time()
    desc = lambda A: np.stack([describe(a[..., ::-1]) for a in A])
    G, Gv = desc(X), desc(Xv)
    k = max((1, 3, 5, 9, 15), key=lambda k: (KNeighborsClassifier(k, weights="distance").fit(G, y).predict(Gv) == yv).mean())
    knn = KNeighborsClassifier(k, weights="distance").fit(G, y)
    print(f"kNN: k={k}, validation {(knn.predict(Gv) == yv).mean():.2%}, {time.time() - t:.0f} s")
    for n, (A, _) in tests.items():
        probs[f"classical_{n}"] = knn.predict_proba(desc(A))

    nets = {"frozen": train_head(X, y, Xv, yv, device)}
    nets["finetuned"] = finetune(nets["frozen"], X, y, Xv, yv, device, args.epochs)
    Xf, yf = D["field_train"]
    nets["field"] = finetune(nets["frozen"], np.concatenate([X, Xf]), np.concatenate([y, yf]), Xv, yv, device, args.epochs,
                             repeat=np.r_[np.ones(len(X), int), np.full(len(Xf), 4)])
    Path("models").mkdir(exist_ok=True)
    for name, net in nets.items():
        for n, (A, _) in tests.items():
            probs[f"{name}_{n}"] = predict(net, A, device)
        if name != "frozen":
            save(net, f"models/{name}.pt")
    np.savez_compressed(root / "predictions.npz", **probs)
    for k in ("classical", "frozen", "finetuned", "field"):
        print(k, {n: f"{(probs[f'{k}_{n}'].argmax(1) == tests[n][1]).mean():.1%}" for n in tests})


if __name__ == "__main__":
    main()
