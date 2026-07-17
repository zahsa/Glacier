# SegFormer Greenland Glacier Segmentation

This branch implements a reproducible SegFormer-style binary segmentation pipeline for Greenland NetCDF patches. It includes training/evaluation code, tests, a research-output generator, and results from a 10-image smoke test.

## Example outputs

![Qualitative SegFormer prediction](analysis/segformer_test_10_paper_outputs/qualitative_examples/greenland_30m_indices_2015-0000000000-0000006656_patch_1001_xc_1088_yc_1984_prediction.png)

![Training and validation curves](analysis/segformer_test_10_paper_outputs/figure_training_curves.png)

![Held-out test metrics](analysis/segformer_test_10_paper_outputs/figure_test_metrics.png)

![Dataset class balance](analysis/segformer_test_10_paper_outputs/figure_class_balance.png)

These figures come from a tiny one-epoch smoke test. They verify the pipeline and visualization workflow, but they are not a publishable model evaluation.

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
  --data-dir /absolute/path/to/Greenland_data/summer \
  --output-dir runs/segformer_greenland \
  --epochs 50 \
  --batch-size 8 \
  --lr 1e-4
```

Useful options include `--normalization per_patch_standard`, `--normalization per_patch_robust`, `--amp` for CUDA mixed precision, architecture sizing arguments, and custom `--image-var` / `--mask-var` names. Run `python method/segformer_greenland.py --help` for all options.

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
