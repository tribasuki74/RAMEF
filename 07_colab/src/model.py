"""ConvNeXt-Tiny detector: dataset, training, evaluation, and inference.

The detector is trained per seed (5 seeds) with ImageNet initialization,
224x224 input, binary BCE and AdamW. The highest validation ROC-AUC checkpoint
is retained. This is the only module that touches network weights.
"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms as T
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from sklearn.metrics import roc_auc_score

from . import config
from .data import read_manifest, asset_path


class ManipulationDataset(Dataset):
    """Serve (image, label, sample_id) for a given split."""

    def __init__(self, rows: list[dict], data_dir: Path, split: str, train: bool = False):
        self.rows = [r for r in rows if r.get("split") == split]
        self.data_dir = data_dir
        mean, std = config.IMAGENET_MEAN, config.IMAGENET_STD
        if train:
            self.tf = T.Compose([
                T.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0)),
                T.RandomHorizontalFlip(0.5),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        p = asset_path(self.data_dir, r["image_path"])
        with Image.open(p) as im:
            x = self.tf(im.convert("RGB"))
        return x, int(r["class_label"]), r["sample_id"]


class _TwoLogit(nn.Module):
    """Wrap a single-output logit into a 2-class form for pytorch-grad-cam."""

    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x):
        z = self.m(x).flatten()
        return torch.stack([torch.zeros_like(z), z], dim=1)


def build_model(device: torch.device) -> nn.Module:
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    return model.to(device)


def two_logit_wrapper(model: nn.Module) -> nn.Module:
    return _TwoLogit(model)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = False):
    model.eval()
    ys, ps, loss, count = [], [], 0.0, 0
    for x, y, _ in loader:
        x = x.to(device)
        y = y.float().to(device)
        with torch.amp.autocast(device.type, enabled=amp):
            z = model(x).flatten()
            loss += nn.functional.binary_cross_entropy_with_logits(z, y, reduction="sum").item()
        count += len(y)
        ys.extend(y.cpu().tolist())
        ps.extend(torch.sigmoid(z).cpu().tolist())
    return loss / count, roc_auc_score(ys, ps)


@torch.no_grad()
def infer(model: nn.Module, x: torch.Tensor, amp: bool = False) -> np.ndarray:
    with torch.amp.autocast(x.device.type, enabled=amp):
        z = model(x).flatten()
    return torch.sigmoid(z).detach().cpu().numpy()


def train_one_seed(rows: list[dict], data_dir: Path, device: torch.device, seed: int,
                   out_dir: Path, epochs: int = config.MAX_EPOCHS, amp: bool = False,
                   workers: int = config.NUM_WORKERS) -> dict:
    """Train for one seed and return the run record (checkpoint path, AUC, epochs)."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    run = f"RUN_{seed}"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run}.pt"

    model = build_model(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    loaders = {
        s: DataLoader(ManipulationDataset(rows, data_dir, s, train=(s == "train")),
                      batch_size=config.BATCH_SIZE, shuffle=(s == "train"), num_workers=workers,
                      pin_memory=(device.type == "cuda"),
                      persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(seed))
        for s in ("train", "validation", "test")
    }

    best, stale, chosen = -1.0, 0, 0
    epoch_log = []
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        loss_sum, n = 0.0, 0
        for x, y, _ in loaders["train"]:
            x = x.to(device)
            y = y.float().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp):
                loss = nn.functional.binary_cross_entropy_with_logits(model(x).flatten(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(y)
            n += len(y)
        vl, auc = evaluate(model, loaders["validation"], device, amp=amp)
        if auc > best:
            best, chosen, stale = auc, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            stale += 1
        epoch_log.append({"epoch": epoch, "train_loss": loss_sum / n, "validation_loss": vl,
                          "validation_auc": auc, "elapsed_s": time.perf_counter() - start})
        sch.step()
        if stale >= config.EARLY_STOP_PATIENCE:
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    return {"run_id": run, "seed": seed, "checkpoint_path": str(ckpt_path),
            "selected_epoch": chosen, "best_validation_auc": best,
            "epoch_log": epoch_log, "model": model}
