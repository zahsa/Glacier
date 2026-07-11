"""Create paper-ready tables and figures from a SegFormer training run."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import numpy as np


def read_metrics(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(value: str) -> float | None:
    if value in {"", None}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def configure_matplotlib(output_dir: Path):
    cache_dir = output_dir / ".matplotlib_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    os.environ.setdefault("MPLBACKEND", "Agg")

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def plot_metric_curves(metrics: list[dict[str, str]], output_dir: Path) -> None:
    plt = configure_matplotlib(output_dir)
    epoch_rows = [row for row in metrics if str(row.get("epoch", "")).isdigit()]
    if not epoch_rows:
        return

    epochs = [int(row["epoch"]) for row in epoch_rows]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, metric in zip(axes, ["loss", "dice", "iou"]):
        for split in ["train", "val"]:
            values = [as_float(row.get(f"{split}_{metric}", "")) for row in epoch_rows]
            axis.plot(epochs, values, marker="o", label=split.capitalize())
        axis.set_title(metric.upper() if metric != "loss" else "Loss")
        axis.set_xlabel("Epoch")
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "figure_training_curves.png", dpi=240)
    plt.close(figure)


def plot_test_metrics(test_metrics: dict[str, float], output_dir: Path) -> None:
    plt = configure_matplotlib(output_dir)
    metrics = ["dice", "iou", "precision", "recall", "specificity", "accuracy"]
    values = [test_metrics[name] for name in metrics]
    labels = ["Dice", "IoU", "Precision", "Recall", "Specificity", "Accuracy"]

    figure, axis = plt.subplots(figsize=(9, 4.5))
    bars = axis.bar(labels, values, color="#3b82f6")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Held-Out Test Metrics")
    axis.grid(True, axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)
    figure.tight_layout()
    figure.savefig(output_dir / "figure_test_metrics.png", dpi=240)
    plt.close(figure)


def summarize_splits(splits: dict[str, list[str]]) -> list[dict[str, object]]:
    return [{"split": split, "files": len(files)} for split, files in splits.items()]


def compute_class_balance(config: dict[str, object], splits: dict[str, list[str]]) -> list[dict[str, object]]:
    import xarray as xr

    data_dir = Path(str(config["data_dir"]))
    mask_var = str(config.get("mask_var", "mask_combined_binary"))
    rows = []
    for split, files in splits.items():
        positive = 0
        total = 0
        for filename in files:
            with xr.open_dataset(data_dir / filename) as dataset:
                mask = dataset[mask_var].values
            mask = np.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0)
            binary = mask > 0.5
            positive += int(binary.sum())
            total += int(binary.size)
        rows.append(
            {
                "split": split,
                "files": len(files),
                "positive_pixels": positive,
                "total_pixels": total,
                "positive_fraction": positive / total if total else 0.0,
                "background_fraction": 1.0 - (positive / total if total else 0.0),
            }
        )
    return rows


def plot_class_balance(rows: list[dict[str, object]], output_dir: Path) -> None:
    plt = configure_matplotlib(output_dir)
    labels = [str(row["split"]).capitalize() for row in rows]
    positives = [float(row["positive_fraction"]) for row in rows]
    background = [float(row["background_fraction"]) for row in rows]

    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.bar(labels, positives, label="Mask positive", color="#10b981")
    axis.bar(labels, background, bottom=positives, label="Background", color="#d1d5db")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Pixel Fraction")
    axis.set_title("Class Balance by Split")
    axis.legend()
    axis.grid(True, axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "figure_class_balance.png", dpi=240)
    plt.close(figure)


def copy_prediction_examples(run_dir: Path, output_dir: Path) -> None:
    source = run_dir / "prediction_examples"
    destination = output_dir / "qualitative_examples"
    if not source.exists():
        return
    destination.mkdir(parents=True, exist_ok=True)
    for image in source.glob("*.png"):
        shutil.copy2(image, destination / image.name)


def write_markdown_summary(
    output_dir: Path,
    run_dir: Path,
    config: dict[str, object],
    split_rows: list[dict[str, object]],
    balance_rows: list[dict[str, object]],
    test_metrics: dict[str, float],
) -> None:
    split_table = "\n".join(f"| {row['split']} | {row['files']} |" for row in split_rows)
    balance_table = "\n".join(
        f"| {row['split']} | {row['files']} | {float(row['positive_fraction']):.4f} | {float(row['background_fraction']):.4f} |"
        for row in balance_rows
    )
    metric_table = "\n".join(f"| {key} | {value:.4f} |" for key, value in test_metrics.items())

    text = f"""# SegFormer Run Summary

Run directory: `{run_dir}`

## Experiment Configuration

- Data directory: `{config.get("data_dir")}`
- Image variable: `{config.get("image_var")}`
- Mask variable: `{config.get("mask_var")}`
- Input channels: `{config.get("in_channels")}`
- Epochs: `{config.get("epochs")}`
- Batch size: `{config.get("batch_size")}`
- Learning rate: `{config.get("lr")}`
- Threshold: `{config.get("threshold")}`
- Normalization: `{config.get("normalization")}`

## Dataset Split

| Split | Files |
|---|---:|
{split_table}

## Pixel Class Balance

| Split | Files | Positive Fraction | Background Fraction |
|---|---:|---:|---:|
{balance_table}

## Held-Out Test Metrics

| Metric | Value |
|---|---:|
{metric_table}

## Figures

- `figure_training_curves.png`: training/validation loss, Dice, and IoU curves.
- `figure_test_metrics.png`: held-out test metric bar chart.
- `figure_class_balance.png`: mask-positive/background pixel balance.
- `qualitative_examples/`: RGB, ground-truth, probability, and prediction panels.

## Interpretation Note

If this summary comes from the 10-file smoke test, use it only to verify the code path and figure-generation workflow. It is not a publishable model evaluation because the model saw only a tiny subset and trained for one epoch.
"""
    (output_dir / "paper_results_summary.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Training run directory containing metrics.csv and config.json.")
    parser.add_argument("--output-dir", required=True, help="Directory where paper artifacts will be written.")
    parser.add_argument("--skip-class-balance", action="store_true", help="Skip scanning masks for class-balance tables.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((run_dir / "config.json").read_text())
    splits = json.loads((run_dir / "splits.json").read_text())
    metrics = read_metrics(run_dir / "metrics.csv")
    test_metrics = json.loads((run_dir / "test_metrics.json").read_text())

    split_rows = summarize_splits(splits)
    balance_rows = [] if args.skip_class_balance else compute_class_balance(config, splits)

    write_csv(output_dir / "table_dataset_splits.csv", split_rows)
    write_csv(output_dir / "table_test_metrics.csv", [{"metric": key, "value": value} for key, value in test_metrics.items()])
    if balance_rows:
        write_csv(output_dir / "table_class_balance.csv", balance_rows)
        plot_class_balance(balance_rows, output_dir)

    plot_metric_curves(metrics, output_dir)
    plot_test_metrics(test_metrics, output_dir)
    copy_prediction_examples(run_dir, output_dir)
    write_markdown_summary(output_dir, run_dir, config, split_rows, balance_rows, test_metrics)
    print(f"Wrote paper artifacts to {output_dir}")


if __name__ == "__main__":
    main()
