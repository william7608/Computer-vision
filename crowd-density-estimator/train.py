"""Train the density network and the classical baseline.

    python train.py --data data          about 40 minutes on an RTX 4070 laptop GPU
"""
import argparse
import copy
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor

from crowd.classical import block_counts, block_features
from crowd.data import shanghai
from crowd.model import STRIDE, DensityNet, density, normalise, save, splat

CROP = 384


def sample(item, rng):
    """Random scale, crop, mirror and light. Scale matters most: heads are 5 to 100 px wide."""
    _, img, pts = item
    s = np.exp(rng.uniform(np.log(0.6), np.log(1.6)))
    s = max(s, (CROP + 1) / min(img.shape[:2]))
    size = int(CROP / s)
    y, x = rng.integers(0, img.shape[0] - size + 1), rng.integers(0, img.shape[1] - size + 1)
    crop = cv2.resize(img[y:y + size, x:x + size], (CROP, CROP), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    p = (pts - (x, y)) * (CROP / size)
    p = p[((p >= 0) & (p < CROP)).all(1)]
    if rng.random() < 0.5:
        crop, p = crop[:, ::-1], np.c_[CROP - 1 - p[:, 0], p[:, 1]]
    crop = crop.astype(np.float32)
    if rng.random() < 0.15:
        crop = np.repeat(crop.mean(2, keepdims=True), 3, 2)
    crop = np.clip(crop * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    return crop[..., ::-1], splat(p, CROP // STRIDE, CROP // STRIDE)


class Crops(torch.utils.data.IterableDataset):
    def __init__(self, items):
        self.items = items

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(torch.initial_seed() % 2 ** 32 if info else 0)
        while True:
            c, d = sample(self.items[rng.integers(len(self.items))], rng)
            yield torch.from_numpy(c.copy()), torch.from_numpy(d)


def loss_fn(pred, true):
    """Density error per cell plus count error in blocks of 4, 12 and 48 cells. The blocks
    forgive a head that is a few pixels off, but not a head that is missing."""
    loss = 20 * F.mse_loss(pred, true, reduction="sum") / len(pred)
    for k in (4, 12, 48):
        loss = loss + (F.avg_pool2d(pred - true, k, k) * k * k).abs().sum() / len(pred)
    return loss


def mae(net, items, device):
    return np.mean([abs(density(net, img, device).sum() - len(p)) for _, img, p in items])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    items = shanghai(args.data, "A", "train") + shanghai(args.data, "B", "train")
    order = np.random.default_rng(0).permutation(len(items))
    val, train = [items[i] for i in order[:70]], [items[i] for i in order[70:]]
    print(f"train {len(train)} photos, validation {len(val)}", flush=True)
    Path("models").mkdir(exist_ok=True)

    X, y = [], []
    for _, img, p in train:
        f, grid = block_features(img)
        X.append(f)
        y.append(block_counts(p, grid))
    base = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.05, random_state=0).fit(np.concatenate(X), np.concatenate(y))
    with open(Path(args.data) / "baseline.pkl", "wb") as f:
        pickle.dump(base, f)
    print(f"baseline: validation MAE {np.mean([abs(base.predict(block_features(i)[0]).sum() - len(p)) for _, i, p in val]):.1f}", flush=True)

    net = DensityNet().to(device)
    opt = torch.optim.AdamW([{"params": net.front.parameters(), "lr": 5e-5}, {"params": net.back.parameters(), "lr": 5e-4}], weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [5e-5, 5e-4], total_steps=args.steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    batches = iter(torch.utils.data.DataLoader(Crops(train), 12, num_workers=args.workers, pin_memory=True))
    best, t = (np.inf, None), time.time()
    for k in range(1, args.steps + 1):
        net.train()
        x, d = next(batches)
        x = normalise(x.to(device, non_blocking=True).permute(0, 3, 1, 2).float().contiguous() / 255)     # contiguous: 3.5 x faster
        d = d.to(device, non_blocking=True)[:, None]
        with torch.autocast(device, enabled=device == "cuda"):
            p = net(x)
        loss = loss_fn(p.float(), d)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 50)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if k % 400 == 0:
            net.eval()
            m = mae(net, val, device)
            print(f"step {k}  loss {loss.item():.1f}  validation MAE {m:.1f}  {time.time() - t:.0f} s", flush=True)
            if m < best[0]:
                best = (m, copy.deepcopy(net.state_dict()))
                save(net, "models/density.pt")
    print(f"best validation MAE {best[0]:.1f}")


if __name__ == "__main__":
    main()
