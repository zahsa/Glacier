# Glacier detection and tracking 

This project utilizes satellite image data to detect glaciers and track changes in their size and volume over time. By applying image processing and remote sensing techniques, it quantifies glacier retreat and melting patterns, providing valuable insights into the impacts of climate change. 



# Guideline for students:
1- Always commit your changes to feature branches named after the specific task you are working on:

  feature/method
  
  feature/test-method-external-data
  
  feature/apply-method-to-our-data
  
  You can create more sub-branches in feature if needed.
  
2- Once a task is completed, create a Pull Request (PR) to merge your branch into the develop branch.


## SegFormer Greenland segmentation

This branch adds a SegFormer-style binary segmentation pipeline for Greenland NetCDF patches. It is designed to mirror the earlier U-Net experiment while adding reproducibility artifacts that are useful for research comparisons.

Expected NetCDF variables:

- `band_data`: six-channel image tensor with shape `(6, H, W)`
- `mask_combined_binary`: binary glacier/snow mask with shape `(H, W)`

Install dependencies:

```bash
pip install -r requirements.txt
```

Run training:

```bash
python method/segformer_greenland.py \
  --data-dir /absolute/path/to/your/Greenland_data/summer \
  --output-dir runs/segformer_greenland \
  --epochs 50 \
  --batch-size 8 \
  --lr 1e-4
```

The `--data-dir` value must be the real directory containing `.nc` files. To find candidate folders on your machine, run:

```bash
find /Users/rajjayvir -name "*.nc" -print
```

Useful options:

- `--normalization per_patch_standard` or `--normalization per_patch_robust` for per-patch band normalization.
- `--amp` to use mixed precision on CUDA.
- `--embed-dims`, `--depths`, `--num-heads`, and `--decoder-dim` to scale the SegFormer model.
- `--image-var` and `--mask-var` if a NetCDF dataset uses different variable names.

Training outputs:

- `config.json`: full experiment configuration
- `splits.json`: exact train/validation/test filenames
- `metrics.csv`: epoch-level train/validation metrics plus final test metrics
- `best_segformer_greenland.pt`: checkpoint selected by best validation Dice
- `last_segformer_greenland.pt`: final epoch checkpoint
- `test_metrics.json`: final held-out test metrics
- `prediction_examples/`: saved qualitative prediction figures

Generate paper-ready tables and figures from a completed run:

```bash
python analysis/create_segformer_research_outputs.py \
  --run-dir runs/segformer_greenland \
  --output-dir analysis/segformer_paper_outputs
```
