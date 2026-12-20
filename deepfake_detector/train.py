"""Two-stage transfer-learning training loop.

Stage 1: frozen backbone, train the new head (fast, robust on small data).
Stage 2: unfreeze the last N backbone blocks, fine-tune at a lower LR.

Model selection uses the **validation video-level AUC** (mean fake
probability per video), because the deliverable is a per-video verdict and
frame-level numbers flatter a model that is right on easy frames only. Ties
are broken by video balanced accuracy, then frame AUC.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import FaceCrops, balanced_sampler, build_transforms
from .inference import predict_manifest
from .metrics import best_threshold, full_report
from .model import build_model, count_params, freeze_bn_eval, save_checkpoint, set_trainable
from .utils import get_device, save_json, set_seed

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    arch: str = "efficientnet_b0"
    pretrained: bool = True
    size: int = 224
    batch_size: int = 64
    epochs_head: int = 3
    epochs_finetune: int = 5
    unfreeze_last: int = 3
    lr_head: float = 1e-3
    lr_finetune: float = 1e-4
    weight_decay: float = 1e-4
    samples_per_epoch: int | None = None   # cap per epoch (e.g. 20000 on big data)
    patience: int = 3
    workers: int = 2
    amp: bool = True
    seed: int = 42


def _loader(df, root, cfg: TrainConfig, train: bool):
    ds = FaceCrops(df, root, build_transforms(cfg.size, train=train))
    if train:
        sampler = balanced_sampler(df)
        if cfg.samples_per_epoch:
            sampler.num_samples = min(cfg.samples_per_epoch, len(df))
        return DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.workers,
                          pin_memory=torch.cuda.is_available(), drop_last=len(ds) > cfg.batch_size)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers)


def train(manifest: str | Path, out_dir: str | Path, cfg: TrainConfig | None = None, device=None) -> Path:
    cfg = cfg or TrainConfig()
    set_seed(cfg.seed)
    manifest = Path(manifest)
    root = manifest.parent
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or get_device()
    df = pd.read_csv(manifest)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if tr.empty or va.empty:
        raise ValueError("manifest needs non-empty train and val splits (run `split` first)")
    log.info("train %d faces / %d videos, val %d faces / %d videos, device=%s",
             len(tr), tr.video_id.nunique(), len(va), va.video_id.nunique(), device)

    model = build_model(cfg.arch, pretrained=cfg.pretrained).to(device)
    train_dl = _loader(tr, root, cfg, train=True)
    loss_fn = nn.BCEWithLogitsLoss()
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_path, bad_epochs = [], out_dir / "best.pt", 0
    best_score, best_auc = (-2.0,), float("nan")
    stages = [("head", cfg.epochs_head, 0, cfg.lr_head),
              ("finetune", cfg.epochs_finetune, cfg.unfreeze_last, cfg.lr_finetune)]
    epoch = 0
    for stage, n_epochs, unfreeze, lr in stages:
        if n_epochs <= 0:
            continue
        set_trainable(model, unfreeze)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs * len(train_dl))
        n_tr, n_all = count_params(model)
        log.info("stage=%s: training %.2fM / %.2fM params, lr=%g", stage, n_tr / 1e6, n_all / 1e6, lr)
        bad_epochs = 0  # patience restarts with each stage
        for _ in range(n_epochs):
            epoch += 1
            t0 = time.time()
            model.train()
            freeze_bn_eval(model)
            running, seen = 0.0, 0
            for x, y, _ in train_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=use_amp):
                    loss = loss_fn(model(x).squeeze(1), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                running += loss.item() * len(x)
                seen += len(x)

            probs = predict_manifest(model, va, root, cfg.size, cfg.batch_size, cfg.workers, device)
            rep = full_report(va.assign(prob=probs))
            val_auc = rep["video_mean_prob"]["roc_auc"]
            row = {
                "epoch": epoch, "stage": stage, "train_loss": round(running / max(seen, 1), 4),
                "val_frame_auc": rep["frame"]["roc_auc"], "val_video_auc": val_auc,
                "val_video_bal_acc": rep["video_majority_vote"]["balanced_accuracy"],
                "sec": round(time.time() - t0, 1),
            }
            history.append(row)
            log.info("epoch %d | %s", epoch, row)
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
            # Rank by video AUC; ties (common once AUC saturates) go to the epoch
            # whose 0.5 threshold also works (balanced accuracy), then frame AUC.
            score = tuple(-1.0 if v != v else v for v in (  # NaN -> -1
                val_auc, row["val_video_bal_acc"], row["val_frame_auc"]))
            if score > best_score:
                best_score, best_auc, bad_epochs = score, val_auc, 0
                thr = best_threshold(va["label"].to_numpy(), probs)   # tuned on val, reused at test time
                save_checkpoint(model, best_path, config=asdict(cfg), epoch=epoch, val=rep, threshold=thr)
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    log.info("early stop in stage %s (no val improvement for %d epochs)", stage, bad_epochs)
                    break

    save_json({"config": asdict(cfg), "best_val_video_auc": best_auc, "history": history},
              out_dir / "train_summary.json")
    return best_path
