# SegFormer Greenland Glacier Segmentation

This branch implements a reproducible SegFormer-style binary segmentation pipeline for Greenland NetCDF patches. It includes training/evaluation code, tests, a research-output generator, and completed 50-epoch experiments for summer and winter imagery from 2015 and 2020.

## Full training results

Four SegFormer models were trained to segment glacier ice from six-channel Landsat-derived patches, one per year/season combination. The extracted report data, charts, and representative predictions are stored in `analysis/segformer_full_results/`; this README has no dependency on an external report.

### Held-out test results

| Run | Test patches | Dice | IoU | Precision | Recall | Specificity | Accuracy | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Summer 2015 | 439 | 0.896 | 0.811 | 0.893 | 0.899 | 0.970 | 0.954 | 0.390 |
| Winter 2015 | 605 | 0.882 | 0.788 | 0.876 | 0.887 | 0.973 | 0.958 | 0.512 |
| Summer 2020 | 1,624 | 0.819 | 0.693 | 0.794 | 0.846 | 0.972 | 0.958 | 0.500 |
| Winter 2020 | 498 | **0.973** | **0.948** | **0.969** | **0.978** | 0.942 | **0.965** | **0.184** |

Winter 2020 produced the strongest segmentation result, with a Dice score of 0.973 and IoU of 0.948. Summer 2020 was the most challenging run, with a Dice score of 0.819 and IoU of 0.693.

The machine-readable version of this table is available at [`analysis/segformer_full_results/test_metrics.csv`](analysis/segformer_full_results/test_metrics.csv).

### Test Dice and IoU

![Test-set Dice and IoU for all four runs](analysis/segformer_full_results/test_dice_iou_by_run.svg)

### Training convergence

The validation curves show that winter 2020 starts high and remains the strongest run. Summer 2020 plateaus near 0.82 despite using the largest and most varied seasonal dataset.

![Validation Dice across 50 epochs](analysis/segformer_full_results/validation_dice_by_epoch.svg)

### Representative test predictions

Each panel shows the six-channel input rendered as an RGB composite, the ground-truth mask, predicted glacier probability, and the thresholded binary prediction.

#### Summer 2015

![Summer 2015 RGB, ground truth, probability, and prediction](analysis/segformer_full_results/prediction_summer_2015.jpg)

#### Winter 2015

![Winter 2015 RGB, ground truth, probability, and prediction](analysis/segformer_full_results/prediction_winter_2015.jpg)

#### Summer 2020

![Summer 2020 RGB, ground truth, probability, and prediction](analysis/segformer_full_results/prediction_summer_2020.jpg)

#### Winter 2020

![Winter 2020 RGB, ground truth, probability, and prediction](analysis/segformer_full_results/prediction_winter_2020.jpg)

### Dataset split

All four runs used a seeded 70%/15%/15% train/validation/test split. The extracted report shows:

| Split | Combined patches |
|---|---:|
| Training | 17,783 |
| Validation | 3,166 |
| Test | 3,166 |

The report header displays 21,115 total patches, while the combined split counts sum to 24,115. This discrepancy is retained here for transparency and should be resolved against the four original `splits.json` files.

### Training configuration

| Setting | Value |
|---|---|
| Architecture | SegFormer-style, four transformer stages |
| Encoder dimensions | 32, 64, 160, 256 |
| Decoder dimension | 256 |
| Input | Six Landsat-derived channels |
| Patch size | 256 × 256 |
| Epochs | 50 per run |
| Batch size | 8 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Schedule | Cosine |
| Loss | BCE + Dice, equal weighting |
| Hardware | NVIDIA L40S, 48 GB |

## Committed smoke-test figures

The repository currently contains figures from the earlier 10-image, one-epoch smoke test. They validate the code and artifact-generation workflow but are separate from the full results above.

![Qualitative smoke-test prediction](analysis/segformer_test_10_paper_outputs/qualitative_examples/greenland_30m_indices_2015-0000000000-0000006656_patch_1001_xc_1088_yc_1984_prediction.png)

![Smoke-test training and validation curves](analysis/segformer_test_10_paper_outputs/figure_training_curves.png)

![Smoke-test held-out metrics](analysis/segformer_test_10_paper_outputs/figure_test_metrics.png)

![Smoke-test dataset class balance](analysis/segformer_test_10_paper_outputs/figure_class_balance.png)

## Expected data

Each `.nc` file must contain:

- `band_data`: six-channel image tensor shaped `(6, H, W)`;
- `mask_combined_binary`: binary target mask shaped `(H, W)`.

Variable names can be changed with command-line options. Files are split reproducibly into train/validation/test subsets using a configurable random seed.

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python method/segformer_greenland.py \
  --data-dir /absolute/path/to/Greenland_data/summer_2015 \
  --output-dir runs/segformer_greenland_summer_2015 \
  --epochs 50 \
  --batch-size 8 \
  --lr 1e-4
```

Repeat the command with the corresponding data and output directories for winter 2015, summer 2020, and winter 2020. Useful options include `--normalization per_patch_standard`, `--normalization per_patch_robust`, `--amp` for CUDA mixed precision, architecture sizing arguments, and custom `--image-var` / `--mask-var` names. Run `python method/segformer_greenland.py --help` for all options.

## Training outputs

- `config.json` — full experiment configuration.
- `splits.json` — exact train/validation/test filenames.
- `metrics.csv` — epoch-level train/validation and final test metrics.
- `best_segformer_greenland.pt` and `last_segformer_greenland.pt` — checkpoints.
- `test_metrics.json` — held-out Dice, IoU, precision, recall, specificity, and accuracy.
- `prediction_examples/` — RGB, target, probability, and prediction panels.

## Create paper artifacts

```bash
python analysis/create_segformer_research_outputs.py \
  --run-dir runs/segformer_greenland \
  --output-dir analysis/segformer_paper_outputs
```

This produces CSV tables, training curves, test-metric and class-balance figures, qualitative examples, and a Markdown run summary.

## Test

```bash
pytest -q
```

## Implementation notes

The model uses four hierarchical overlap-patch embedding stages, spatial-reduction self-attention, Mix-FFN blocks, and an MLP decoder. Training combines BCE-with-logits and soft Dice loss. The best checkpoint is selected by validation Dice, and the final report evaluates the held-out test subset only after training.
