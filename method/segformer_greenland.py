"""Train SegFormer-style binary glacier segmentation on Greenland NetCDF patches.

The expected dataset format matches the earlier U-Net experiment:
each ``.nc`` file contains ``band_data`` with shape ``(C, H, W)`` and a binary
target mask variable, by default ``mask_combined_binary`` with shape ``(H, W)``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm


@dataclass
class TrainConfig:
    data_dir: str
    resume_from: str | None = None
    init_from: str | None = None
    output_dir: str = "runs/segformer_greenland"
    image_var: str = "band_data"
    mask_var: str = "mask_combined_binary"
    in_channels: int = 6
    image_size: int = 256
    batch_size: int = 8
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-4
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    num_workers: int = 0
    threshold: float = 0.5
    dice_loss_weight: float = 1.0
    bce_loss_weight: float = 1.0
    grad_clip_norm: float = 1.0
    amp: bool = False
    normalization: str = "none"
    decoder_dim: int = 256
    embed_dims: tuple[int, int, int, int] = (32, 64, 160, 256)
    depths: tuple[int, int, int, int] = (2, 2, 2, 2)
    num_heads: tuple[int, int, int, int] = (1, 2, 5, 8)
    sr_ratios: tuple[int, int, int, int] = (8, 4, 2, 1)
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    sample_plots: int = 5


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class NetCDFSegDataset(Dataset):
    """NetCDF dataset for binary segmentation patches."""

    def __init__(
        self,
        files: list[str | Path],
        image_var: str = "band_data",
        mask_var: str = "mask_combined_binary",
        normalization: str = "none",
    ) -> None:
        self.files = [Path(file) for file in files]
        self.image_var = image_var
        self.mask_var = mask_var
        self.normalization = normalization

        if not self.files:
            raise FileNotFoundError("The supplied file list is empty.")

        if normalization not in {
            "none",
            "per_patch_standard",
            "per_patch_robust",
        }:
            raise ValueError(
                "normalization must be one of: "
                "none, per_patch_standard, per_patch_robust"
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        import xarray as xr

        path = self.files[idx]

        with xr.open_dataset(path) as ds:
            image = ds[self.image_var].values.astype(np.float32)
            mask = ds[self.mask_var].values.astype(np.float32)

        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        mask = np.nan_to_num(
            mask,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        mask = (mask > 0.5).astype(np.float32)

        if self.normalization == "per_patch_standard":
            mean = image.mean(axis=(1, 2), keepdims=True)
            std = image.std(axis=(1, 2), keepdims=True)
            image = (image - mean) / (std + 1e-6)

        elif self.normalization == "per_patch_robust":
            median = np.median(
                image,
                axis=(1, 2),
                keepdims=True,
            )
            q25 = np.percentile(
                image,
                25,
                axis=(1, 2),
                keepdims=True,
            )
            q75 = np.percentile(
                image,
                75,
                axis=(1, 2),
                keepdims=True,
            )
            image = (image - median) / (q75 - q25 + 1e-6)

        return (
            torch.from_numpy(image),
            torch.from_numpy(mask[None, ...]),
        )


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep_prob) * random_tensor.floor()


class OverlapPatchEmbed(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        kernel_size: int,
        stride: int,
        padding: int,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        height, width = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, height, width


class MixFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop_rate: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop_rate)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = self.fc1(x)
        batch, _, channels = x.shape
        x = x.transpose(1, 2).reshape(batch, channels, height, width)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class EfficientSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        attn_drop_rate: float,
        proj_drop_rate: float,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop_rate)
        self.sr_ratio = sr_ratio

        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        else:
            self.sr = None
            self.norm = None

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, tokens, channels = x.shape
        q = self.q(x).reshape(batch, tokens, self.num_heads, channels // self.num_heads)
        q = q.permute(0, 2, 1, 3)

        if self.sr is not None and self.norm is not None:
            x_reduced = x.transpose(1, 2).reshape(batch, channels, height, width)
            x_reduced = self.sr(x_reduced).reshape(batch, channels, -1).transpose(1, 2)
            x_reduced = self.norm(x_reduced)
        else:
            x_reduced = x

        kv = self.kv(x_reduced).reshape(batch, -1, 2, self.num_heads, channels // self.num_heads)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))

        x = (attn @ v).transpose(1, 2).reshape(batch, tokens, channels)
        x = self.proj(x)
        return self.proj_drop(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        drop_rate: float,
        attn_drop_rate: float,
        drop_path: float,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim, num_heads, sr_ratio, attn_drop_rate, drop_rate)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MixFFN(dim, int(dim * mlp_ratio), drop_rate)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), height, width))
        x = x + self.drop_path(self.mlp(self.norm2(x), height, width))
        return x


class SegFormer(nn.Module):
    """SegFormer-style encoder-decoder adapted for multi-band binary segmentation."""

    def __init__(
        self,
        in_channels: int = 6,
        num_classes: int = 1,
        embed_dims: Iterable[int] = (32, 64, 160, 256),
        depths: Iterable[int] = (2, 2, 2, 2),
        num_heads: Iterable[int] = (1, 2, 5, 8),
        sr_ratios: Iterable[int] = (8, 4, 2, 1),
        decoder_dim: int = 256,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        embed_dims = tuple(embed_dims)
        depths = tuple(depths)
        num_heads = tuple(num_heads)
        sr_ratios = tuple(sr_ratios)

        self.patch_embeds = nn.ModuleList(
            [
                OverlapPatchEmbed(in_channels, embed_dims[0], 7, 4, 3),
                OverlapPatchEmbed(embed_dims[0], embed_dims[1], 3, 2, 1),
                OverlapPatchEmbed(embed_dims[1], embed_dims[2], 3, 2, 1),
                OverlapPatchEmbed(embed_dims[2], embed_dims[3], 3, 2, 1),
            ]
        )

        total_blocks = sum(depths)
        drop_path_values = torch.linspace(0, drop_path_rate, total_blocks).tolist()
        cursor = 0
        self.blocks = nn.ModuleList()
        self.norms = nn.ModuleList()
        for stage_idx in range(4):
            stage_blocks = []
            for _ in range(depths[stage_idx]):
                stage_blocks.append(
                    TransformerBlock(
                        dim=embed_dims[stage_idx],
                        num_heads=num_heads[stage_idx],
                        sr_ratio=sr_ratios[stage_idx],
                        drop_rate=drop_rate,
                        attn_drop_rate=attn_drop_rate,
                        drop_path=drop_path_values[cursor],
                    )
                )
                cursor += 1
            self.blocks.append(nn.ModuleList(stage_blocks))
            self.norms.append(nn.LayerNorm(embed_dims[stage_idx]))

        self.linear_layers = nn.ModuleList([nn.Linear(dim, decoder_dim) for dim in embed_dims])
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * 4, decoder_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(drop_rate),
        )
        self.classifier = nn.Conv2d(decoder_dim, num_classes, kernel_size=1)

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        for patch_embed, blocks, norm in zip(self.patch_embeds, self.blocks, self.norms):
            x, height, width = patch_embed(x)
            for block in blocks:
                x = block(x, height, width)
            x = norm(x)
            batch, _, channels = x.shape
            x = x.transpose(1, 2).reshape(batch, channels, height, width)
            features.append(x)
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        features = self.forward_features(x)
        target_size = features[0].shape[-2:]
        decoded = []
        for feature, linear in zip(features, self.linear_layers):
            batch, channels, height, width = feature.shape
            feature = feature.flatten(2).transpose(1, 2)
            feature = linear(feature)
            feature = feature.transpose(1, 2).reshape(batch, -1, height, width)
            feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            decoded.append(feature)
        logits = self.classifier(self.fuse(torch.cat(decoded, dim=1)))
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, masks)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * masks).sum(dim=dims)
        denominator = probs.sum(dim=dims) + masks.sum(dim=dims)
        dice = (2.0 * intersection + 1e-7) / (denominator + 1e-7)
        dice_loss = 1.0 - dice.mean()
        return self.bce_weight * bce + self.dice_weight * dice_loss


@dataclass
class MetricAccumulator:
    loss: float = 0.0
    samples: int = 0
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    tn: float = 0.0

    def update(self, loss: float, logits: torch.Tensor, masks: torch.Tensor, threshold: float) -> None:
        batch_size = masks.shape[0]
        preds = (torch.sigmoid(logits) > threshold).float()
        masks = masks.float()

        self.loss += loss * batch_size
        self.samples += batch_size
        self.tp += (preds * masks).sum().item()
        self.fp += (preds * (1.0 - masks)).sum().item()
        self.fn += ((1.0 - preds) * masks).sum().item()
        self.tn += ((1.0 - preds) * (1.0 - masks)).sum().item()

    def compute(self) -> dict[str, float]:
        eps = 1e-7
        dice = (2.0 * self.tp + eps) / (2.0 * self.tp + self.fp + self.fn + eps)
        iou = (self.tp + eps) / (self.tp + self.fp + self.fn + eps)
        precision = (self.tp + eps) / (self.tp + self.fp + eps)
        recall = (self.tp + eps) / (self.tp + self.fn + eps)
        specificity = (self.tn + eps) / (self.tn + self.fp + eps)
        accuracy = (self.tp + self.tn + eps) / (self.tp + self.tn + self.fp + self.fn + eps)
        return {
            "loss": self.loss / max(self.samples, 1),
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "accuracy": accuracy,
        }


def split_indices(
    dataset_size: int,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[int]]:
    """Return reproducible random dataset indices for each split.

    This compatibility helper is retained for callers that hold a single flat
    dataset. New training runs use :func:`split_files_by_folder` to split each
    seasonal folder independently.
    """
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive.")
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be non-negative and sum to less than 1.")

    indices = list(range(dataset_size))
    rng = random.Random(seed)
    rng.shuffle(indices)
    test_size = int(dataset_size * test_ratio)
    val_size = int(dataset_size * val_ratio)
    train_size = dataset_size - val_size - test_size

    return {
        "train": indices[:train_size],
        "val": indices[train_size : train_size + val_size],
        "test": indices[train_size + val_size :],
    }


def get_grouped_netcdf_files(
    root_dir: str | Path,
) -> list[tuple[str, list[Path]]]:
    root_dir = Path(root_dir)

    groups = []

    for year in ["2015", "2020"]:
        for season in ["summer", "winter"]:
            folder = root_dir / year / season
            group_name = f"{year}/{season}"

            if not folder.exists():
                print(f"WARNING: folder not found: {folder}")
                continue

            files = sorted(folder.glob("*.nc"))
            groups.append((group_name, files))

            print(f"{group_name}: {len(files)} files")

    if not groups:
        raise FileNotFoundError(
            f"No valid year/season folders found under {root_dir}"
        )

    return groups


def split_counts(
    n: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[int, int, int]:
    ratios = np.array(
        [train_ratio, val_ratio, test_ratio],
        dtype=float,
    )

    if not np.isclose(ratios.sum(), 1.0):
        raise ValueError(
            f"Ratios must sum to 1. Current sum: {ratios.sum():.4f}"
        )

    raw_counts = ratios * n
    counts = np.floor(raw_counts).astype(int)

    remaining = n - counts.sum()
    decimal_parts = raw_counts - counts

    order = np.argsort(decimal_parts)[::-1]

    for idx in order[:remaining]:
        counts[idx] += 1

    # Give each subset at least one file when possible.
    if n >= 3:
        for split_idx in [1, 2]:
            if counts[split_idx] == 0:
                donor_idx = int(np.argmax(counts))

                if counts[donor_idx] > 1:
                    counts[donor_idx] -= 1
                    counts[split_idx] += 1

        if counts[0] == 0:
            donor_idx = int(np.argmax(counts[1:])) + 1

            if counts[donor_idx] > 1:
                counts[donor_idx] -= 1
                counts[0] += 1

    return (
        int(counts[0]),
        int(counts[1]),
        int(counts[2]),
    )


def split_files_by_folder(
    groups: list[tuple[str, list[Path]]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[Path]]:
    rng = random.Random(seed)

    train_files = []
    val_files = []
    test_files = []

    print("\n========== Split per folder ==========")

    for group_name, group_files in groups:
        files = list(group_files)
        rng.shuffle(files)

        n = len(files)

        if n == 0:
            print(f"{group_name}: no files")
            continue

        n_train, n_val, n_test = split_counts(
            n=n,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

        group_train = files[:n_train]

        group_val = files[
            n_train:
            n_train + n_val
        ]

        group_test = files[
            n_train + n_val:
            n_train + n_val + n_test
        ]

        train_files.extend(group_train)
        val_files.extend(group_val)
        test_files.extend(group_test)

        print(
            f"{group_name}: "
            f"train={len(group_train)}, "
            f"val={len(group_val)}, "
            f"test={len(group_test)}"
        )

    print("\n========== Total split ==========")
    print(f"Train files: {len(train_files)}")
    print(f"Val files  : {len(val_files)}")
    print(f"Test files : {len(test_files)}")

    return {
        "train": train_files,
        "val": val_files,
        "test": test_files,
    }


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    grad_clip_norm: float = 0.0,
    desc: str = "Eval",
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    accumulator = MetricAccumulator()

    for images, masks in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=scaler is not None):
                logits = model(images)
                loss = criterion(logits, masks)

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip_norm > 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()

        accumulator.update(loss.item(), logits.detach(), masks.detach(), threshold)

    return accumulator.compute()


def save_prediction_examples(
    model: nn.Module,
    dataset: NetCDFSegDataset,
    indices: list[int],
    output_dir: Path,
    device: torch.device,
    threshold: float,
    count: int,
    seed: int,
) -> None:
    if count <= 0 or not indices:
        return

    matplotlib_cache = output_dir.parent / ".matplotlib_cache"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    os.environ.setdefault("MPLBACKEND", "Agg")

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    selected = rng.sample(indices, min(count, len(indices)))
    model.eval()

    for index in selected:
        image, mask = dataset[index]
        with torch.no_grad():
            logits = model(image.unsqueeze(0).to(device))
            prob = torch.sigmoid(logits).squeeze().cpu().numpy()
        pred = (prob > threshold).astype(np.float32)
        image_np = image.numpy()
        mask_np = mask.squeeze(0).numpy()

        rgb = np.stack([image_np[0], image_np[1], image_np[2]], axis=-1)
        low, high = np.percentile(rgb, [2, 98])
        rgb = np.clip((rgb - low) / (high - low + 1e-8), 0, 1)

        intersection = (pred * mask_np).sum()
        dice = (2.0 * intersection + 1e-7) / (pred.sum() + mask_np.sum() + 1e-7)

        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        axes[0].imshow(rgb)
        axes[0].set_title("RGB bands 0/1/2")
        axes[1].imshow(mask_np, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Ground truth")
        axes[2].imshow(prob, cmap="viridis", vmin=0, vmax=1)
        axes[2].set_title("Probability")
        axes[3].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[3].set_title(f"Prediction Dice={dice:.4f}")
        for axis in axes:
            axis.axis("off")
        fig.suptitle(dataset.files[index].name, fontsize=10)
        fig.tight_layout()
        fig.savefig(output_dir / f"{Path(dataset.files[index]).stem}_prediction.png", dpi=180)
        plt.close(fig)


def write_metrics_row(path: Path, row: dict[str, float | int | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def build_model(config: TrainConfig) -> SegFormer:
    return SegFormer(
        in_channels=config.in_channels,
        num_classes=1,
        embed_dims=config.embed_dims,
        depths=config.depths,
        num_heads=config.num_heads,
        sr_ratios=config.sr_ratios,
        decoder_dim=config.decoder_dim,
        drop_rate=config.drop_rate,
        attn_drop_rate=config.attn_drop_rate,
    )


def save_training_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.cuda.amp.GradScaler,
    config: TrainConfig,
    best_val_dice: float,
    val_metrics: dict[str, float] | None = None,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_dice": best_val_dice,
            "config": asdict(config),
            "val_metrics": val_metrics,
        },
        path,
    )


def train(config: TrainConfig) -> dict[str, float]:
    if config.resume_from and config.init_from:
        raise ValueError("Use either resume_from or init_from, not both.")

    seed_everything(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w") as handle:
        json.dump(asdict(config), handle, indent=2)

    groups = get_grouped_netcdf_files(config.data_dir)

    split_files = split_files_by_folder(
        groups=groups,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        seed=config.seed,
    )

    train_dataset = NetCDFSegDataset(
        files=split_files["train"],
        image_var=config.image_var,
        mask_var=config.mask_var,
        normalization=config.normalization,
    )

    val_dataset = NetCDFSegDataset(
        files=split_files["val"],
        image_var=config.image_var,
        mask_var=config.mask_var,
        normalization=config.normalization,
    )

    test_dataset = NetCDFSegDataset(
        files=split_files["test"],
        image_var=config.image_var,
        mask_var=config.mask_var,
        normalization=config.normalization,
    )

    root_path = Path(config.data_dir)

    with (output_dir / "splits.json").open("w") as handle:
        json.dump(
            {
                split_name: [
                    str(path.relative_to(root_path))
                    for path in files
                ]
                for split_name, files in split_files.items()
            },
            handle,
            indent=2,
        )

    train_loader = make_loader(
        dataset=train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )

    val_loader = make_loader(
        dataset=val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    test_loader = make_loader(
        dataset=test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    criterion = DiceBCELoss(config.bce_loss_weight, config.dice_loss_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=config.amp and device.type == "cuda")
    scaler_or_none = scaler if scaler.is_enabled() else None

    best_val_dice = -math.inf
    best_path = output_dir / "best_segformer_greenland.pt"
    last_path = output_dir / "last_segformer_greenland.pt"
    metrics_path = output_dir / "metrics.csv"
    start_epoch = 1

    if config.resume_from:
        checkpoint_path = Path(config.resume_from)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        checkpoint_epoch = int(checkpoint["epoch"])
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler_state_dict = checkpoint.get("scheduler_state_dict")
        if scheduler_state_dict is not None:
            scheduler.load_state_dict(scheduler_state_dict)
        else:
            scheduler.last_epoch = checkpoint_epoch
            scheduler._step_count = checkpoint_epoch + 1
            scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
        scaler_state_dict = checkpoint.get("scaler_state_dict")
        if scaler_state_dict is not None:
            scaler.load_state_dict(scaler_state_dict)
        best_val_dice = checkpoint.get(
            "best_val_dice",
            checkpoint.get("val_metrics", {}).get("dice", best_val_dice),
        )
        start_epoch = checkpoint_epoch + 1
        print(f"Resuming from checkpoint: {checkpoint_path}")
        print(f"Restarting at epoch {start_epoch}/{config.epochs}")

    elif config.init_from:
        checkpoint_path = Path(config.init_from)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Initializing model weights from checkpoint: {checkpoint_path}")
        print(
            "Starting a fresh fine-tuning run with a new optimizer and "
            "learning-rate schedule."
        )

    print(f"Using device: {device}")
    print(
        f"Samples: train={len(train_dataset)}, "
        f"val={len(val_dataset)}, "
        f"test={len(test_dataset)}"
    )

    for epoch in range(start_epoch, config.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            config.threshold,
            optimizer=optimizer,
            scaler=scaler_or_none,
            grad_clip_norm=config.grad_clip_norm,
            desc=f"Train {epoch}/{config.epochs}",
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            config.threshold,
            desc=f"Val {epoch}/{config.epochs}",
        )
        scheduler.step()

        row = {"epoch": epoch, "lr": scheduler.get_last_lr()[0]}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        write_metrics_row(metrics_path, row)

        save_training_checkpoint(
            last_path,
            epoch,
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            best_val_dice,
            val_metrics,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train loss={train_metrics['loss']:.4f} dice={train_metrics['dice']:.4f} "
            f"| val loss={val_metrics['loss']:.4f} dice={val_metrics['dice']:.4f} "
            f"iou={val_metrics['iou']:.4f}"
        )

        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            save_training_checkpoint(
                best_path,
                epoch,
                model,
                optimizer,
                scheduler,
                scaler,
                config,
                best_val_dice,
                val_metrics,
            )
            print(f"Saved new best checkpoint: {best_path}")

    save_training_checkpoint(
        last_path,
        config.epochs,
        model,
        optimizer,
        scheduler,
        scaler,
        config,
        best_val_dice,
    )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = run_epoch(
        model,
        test_loader,
        criterion,
        device,
        config.threshold,
        desc="Test",
    )
    test_row: dict[str, float | int | str] = {"epoch": "best_test", "lr": 0.0}
    empty_metrics = {
        "loss": "",
        "dice": "",
        "iou": "",
        "precision": "",
        "recall": "",
        "specificity": "",
        "accuracy": "",
    }
    test_row.update({f"train_{key}": value for key, value in empty_metrics.items()})
    test_row.update({f"val_{key}": value for key, value in empty_metrics.items()})
    test_row.update({f"test_{key}": value for key, value in test_metrics.items()})
    write_metrics_row(metrics_path, test_row)
    with (output_dir / "test_metrics.json").open("w") as handle:
        json.dump(test_metrics, handle, indent=2)

    save_prediction_examples(
        model=model,
        dataset=test_dataset,
        indices=list(range(len(test_dataset))),
        output_dir=output_dir / "prediction_examples",
        device=device,
        threshold=config.threshold,
        count=config.sample_plots,
        seed=config.seed,
    )

    print("Test metrics:")
    for key, value in test_metrics.items():
        print(f"  {key}: {value:.4f}")
    return test_metrics


def parse_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Folder containing Greenland .nc patches.")
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument(
        "--resume-from",
        default=TrainConfig.resume_from,
        help="Resume model, optimizer, and scheduler state from a checkpoint.",
    )
    checkpoint_group.add_argument(
        "--init-from",
        default=TrainConfig.init_from,
        help=(
            "Load model weights only, then start a fresh fine-tuning run with "
            "a new optimizer and scheduler."
        ),
    )
    parser.add_argument("--output-dir", default=TrainConfig.output_dir)
    parser.add_argument("--image-var", default=TrainConfig.image_var)
    parser.add_argument("--mask-var", default=TrainConfig.mask_var)
    parser.add_argument("--in-channels", type=int, default=TrainConfig.in_channels)
    parser.add_argument("--image-size", type=int, default=TrainConfig.image_size)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    parser.add_argument("--val-ratio", type=float, default=TrainConfig.val_ratio)
    parser.add_argument("--test-ratio", type=float, default=TrainConfig.test_ratio)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--threshold", type=float, default=TrainConfig.threshold)
    parser.add_argument("--dice-loss-weight", type=float, default=TrainConfig.dice_loss_weight)
    parser.add_argument("--bce-loss-weight", type=float, default=TrainConfig.bce_loss_weight)
    parser.add_argument("--grad-clip-norm", type=float, default=TrainConfig.grad_clip_norm)
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision.")
    parser.add_argument(
        "--normalization",
        choices=["none", "per_patch_standard", "per_patch_robust"],
        default=TrainConfig.normalization,
    )
    parser.add_argument("--decoder-dim", type=int, default=TrainConfig.decoder_dim)
    parser.add_argument("--embed-dims", type=parse_tuple, default=TrainConfig.embed_dims)
    parser.add_argument("--depths", type=parse_tuple, default=TrainConfig.depths)
    parser.add_argument("--num-heads", type=parse_tuple, default=TrainConfig.num_heads)
    parser.add_argument("--sr-ratios", type=parse_tuple, default=TrainConfig.sr_ratios)
    parser.add_argument("--drop-rate", type=float, default=TrainConfig.drop_rate)
    parser.add_argument("--attn-drop-rate", type=float, default=TrainConfig.attn_drop_rate)
    parser.add_argument("--sample-plots", type=int, default=TrainConfig.sample_plots)
    parser.add_argument("--train-ratio", type=float, default=TrainConfig.train_ratio)

    args = parser.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    train(parse_args())
