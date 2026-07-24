# SegFormer Full-Run Summary

Four SegFormer models were trained to segment glacier ice from six-channel
Landsat-derived patches, one for each year/season combination.

## Experiment

- Years and seasons: summer 2015, winter 2015, summer 2020, winter 2020
- Architecture: SegFormer-style encoder/decoder with four transformer stages
- Encoder dimensions: 32, 64, 160, 256
- Decoder dimension: 256
- Patch size: 256 x 256
- Epochs: 50 per run
- Batch size: 8
- Optimizer: AdamW
- Learning rate: 1e-4
- Schedule: cosine
- Loss: equally weighted binary cross-entropy and Dice
- Split: seeded 70% train, 15% validation, 15% test
- Hardware: NVIDIA L40S with 48 GB VRAM

## Dataset-count note

The source report displays 21,115 total patches in its header. It separately
reports combined split counts of 17,783 training, 3,166 validation, and 3,166
test patches, which sum to 24,115. The four original `splits.json` files should
be treated as authoritative when this discrepancy is resolved.

## Results

See `test_metrics.csv` for the extracted metric data,
`test_dice_iou_by_run.svg` and `validation_dice_by_epoch.svg` for the charts,
and the four `prediction_*.jpg` files for representative test predictions.
