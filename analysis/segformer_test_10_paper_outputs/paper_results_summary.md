# SegFormer Run Summary

Run directory: `runs/segformer_greenland_test_10_with_plots`

## Experiment Configuration

- Data directory: `/Users/rajjayvir/Desktop/data/Greenland_data/2015/summer_test_10`
- Image variable: `band_data`
- Mask variable: `mask_combined_binary`
- Input channels: `6`
- Epochs: `1`
- Batch size: `2`
- Learning rate: `0.0001`
- Threshold: `0.5`
- Normalization: `none`

## Dataset Split

| Split | Files |
|---|---:|
| train | 8 |
| val | 1 |
| test | 1 |

## Pixel Class Balance

| Split | Files | Positive Fraction | Background Fraction |
|---|---:|---:|---:|
| train | 8 | 0.1756 | 0.8244 |
| val | 1 | 0.2729 | 0.7271 |
| test | 1 | 0.2208 | 0.7792 |

## Held-Out Test Metrics

| Metric | Value |
|---|---:|
| loss | 1.3222 |
| dice | 0.0046 |
| iou | 0.0023 |
| precision | 0.9706 |
| recall | 0.0023 |
| specificity | 1.0000 |
| accuracy | 0.7797 |

## Figures

- `figure_training_curves.png`: training/validation loss, Dice, and IoU curves.
- `figure_test_metrics.png`: held-out test metric bar chart.
- `figure_class_balance.png`: mask-positive/background pixel balance.
- `qualitative_examples/`: RGB, ground-truth, probability, and prediction panels.

## Interpretation Note

If this summary comes from the 10-file smoke test, use it only to verify the code path and figure-generation workflow. It is not a publishable model evaluation because the model saw only a tiny subset and trained for one epoch.
