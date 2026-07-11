# Transformer-Based Binary Segmentation of Greenland Snow and Glacier Patches Using SegFormer

## Abstract

Accurate mapping of snow and glacier surfaces from satellite imagery is important for monitoring cryospheric change, quantifying melt patterns, and supporting climate-impact analysis. This study investigates a SegFormer-style transformer architecture for binary segmentation of Greenland remote-sensing patches stored as multi-band NetCDF files. The proposed pipeline uses six-channel image patches as input and predicts a binary mask representing snow/glacier surface presence. The method extends an earlier U-Net baseline workflow by replacing convolution-only encoding with a hierarchical transformer encoder and lightweight multi-scale decoder. The implemented research pipeline provides reproducible data splits, Dice-BCE optimization, held-out test evaluation, checkpointing, metric logging, class-balance analysis, and qualitative prediction figures. A 10-file local smoke test confirmed that the data-loading, training, evaluation, and visualization workflow executes correctly. Full scientific conclusions should be drawn only after training on the complete Greenland dataset on the server.

## 1. Introduction

Greenland snow and glacier monitoring is a central problem in remote sensing because changes in ice and snow extent are linked to sea-level rise, surface albedo feedback, and regional climate dynamics. Traditional spectral-index approaches are useful because they are interpretable and computationally efficient, but they can struggle under mixed pixels, clouds, shadows, seasonal illumination differences, and variable surface conditions. Deep learning segmentation methods can learn spatial and spectral patterns jointly, which makes them attractive for patch-level glacier and snow-mask prediction.

U-Net architectures are commonly used for biomedical and remote-sensing segmentation because their encoder-decoder structure preserves localization through skip connections. However, convolutional encoders are local by design and may require depth to model broader context. SegFormer introduces a hierarchical transformer encoder with efficient self-attention and a lightweight decoder, making it suitable for semantic segmentation tasks where both local texture and wider spatial context matter. This study adapts a SegFormer-style architecture to six-channel Greenland NetCDF patches for binary snow/glacier segmentation.

The goals of this work are:

1. Build a reproducible SegFormer training pipeline compatible with existing Greenland NetCDF patches.
2. Evaluate the model using segmentation-focused metrics including Dice, IoU, precision, recall, specificity, and accuracy.
3. Generate paper-ready visualizations for quantitative and qualitative analysis.
4. Establish a framework for comparing SegFormer against the earlier U-Net baseline.

## 2. Data

The dataset consists of Greenland summer image patches stored as NetCDF files. Each file is expected to contain:

- `band_data`: six-channel image data with shape `(6, H, W)`.
- `mask_combined_binary`: binary target mask with shape `(H, W)`.

For the local smoke test, 10 files were copied from:

```text
/home/rafat/Greenland_data/2015/summer
```

to:

```text
/Users/rajjayvir/Desktop/data/Greenland_data/2015/summer_test_10
```

The smoke-test split used a fixed random seed of 42:

| Split | Files | Positive Pixel Fraction | Background Pixel Fraction |
|---|---:|---:|---:|
| Train | 8 | 0.1756 | 0.8244 |
| Validation | 1 | 0.2729 | 0.7271 |
| Test | 1 | 0.2208 | 0.7792 |

These values show class imbalance, with background pixels dominating each split. This is important because pixel accuracy can appear high even when the model misses most positive snow/glacier pixels.

## 3. Methods

### 3.1 Preprocessing

Each NetCDF patch is loaded with `xarray`. Invalid values are replaced with zero using `nan_to_num`, and target masks are binarized using a threshold of 0.5. Optional per-patch normalization is available through the training command:

- `none`: preserve original band values.
- `per_patch_standard`: standardize each band using patch-level mean and standard deviation.
- `per_patch_robust`: robust-scale each band using median and interquartile range.

For the smoke test, no normalization was used. For full experiments, `per_patch_standard` or a dataset-level normalization strategy should be tested.

### 3.2 SegFormer Architecture

The implemented model follows the core SegFormer design:

- Overlapping patch embeddings to preserve local continuity.
- Four hierarchical encoder stages.
- Efficient self-attention with spatial reduction.
- Mix-FFN blocks using depthwise convolution.
- A lightweight decoder that projects multi-scale features to a shared dimension, upsamples them, fuses them, and predicts a binary mask.

Unlike standard RGB SegFormer settings, the first patch embedding accepts six input channels, matching the Greenland NetCDF band structure. The output is a single-channel logit map with the same spatial resolution as the input patch.

### 3.3 Loss Function

The model is trained with a combined binary cross-entropy and soft Dice loss:

```text
Loss = BCEWithLogitsLoss + DiceLoss
```

Binary cross-entropy provides stable pixel-wise supervision, while Dice loss directly encourages overlap between the predicted mask and the ground truth. This combination is appropriate for imbalanced segmentation tasks where positive pixels may occupy a minority of each patch.

### 3.4 Evaluation Metrics

The following metrics are computed from thresholded predictions:

- **Dice coefficient**: overlap-focused segmentation score.
- **Intersection over Union (IoU)**: stricter overlap metric.
- **Precision**: fraction of predicted positive pixels that are correct.
- **Recall**: fraction of true positive pixels recovered.
- **Specificity**: fraction of background pixels correctly rejected.
- **Accuracy**: total fraction of correctly classified pixels.

Dice, IoU, and recall should be emphasized for the paper because accuracy can be inflated by the large background class.

## 4. Experimental Setup

The local smoke test used:

| Parameter | Value |
|---|---:|
| Files | 10 |
| Epochs | 1 |
| Batch size | 2 |
| Learning rate | 0.0001 |
| Threshold | 0.5 |
| Input channels | 6 |
| Decoder dimension | 16 |
| Encoder dimensions | 8, 16, 32, 64 |

This small configuration was intentionally used only to verify code correctness on a local machine. The full server experiment should use the larger default model:

```bash
python3 method/segformer_greenland.py \
  --data-dir /home/rafat/Greenland_data/2015/summer \
  --output-dir runs/segformer_greenland_2015_summer \
  --epochs 50 \
  --batch-size 8 \
  --lr 1e-4 \
  --amp
```

## 5. Smoke-Test Results

The smoke test produced the following held-out test metrics:

| Metric | Value |
|---|---:|
| Loss | 1.3222 |
| Dice | 0.0046 |
| IoU | 0.0023 |
| Precision | 0.9706 |
| Recall | 0.0023 |
| Specificity | 1.0000 |
| Accuracy | 0.7797 |

These results should not be interpreted as model performance. The model trained for only one epoch on eight training patches. The very low Dice, IoU, and recall indicate that the model predicted almost all pixels as background. The relatively high accuracy is caused by background dominance in the test patch, not by successful glacier/snow detection. This smoke-test result is useful because it confirms that the full workflow runs, produces metrics, saves checkpoints, and generates visual outputs.

## 6. Visual Analysis

Paper-ready outputs are generated in:

```text
analysis/segformer_test_10_paper_outputs
```

The current figures are:

- `figure_training_curves.png`: training and validation loss, Dice, and IoU over epochs.
- `figure_test_metrics.png`: held-out test metrics as a bar chart.
- `figure_class_balance.png`: positive/background pixel fractions by split.
- `qualitative_examples/`: RGB image, ground truth, probability map, and binary prediction panels.

For the full server experiment, regenerate these artifacts with:

```bash
python3 analysis/create_segformer_research_outputs.py \
  --run-dir runs/segformer_greenland_2015_summer \
  --output-dir analysis/segformer_2015_summer_paper_outputs
```

The qualitative figure from the smoke test shows a mostly black prediction panel, confirming the quantitative recall failure. In the full experiment, this panel should be used to inspect boundary quality, false positives on non-glacier bright surfaces, missed snowfields, and confusion with clouds or exposed rock.

## 7. Discussion

The implemented SegFormer pipeline is appropriate for research-grade experimentation because it records configuration files, fixed train/validation/test splits, checkpoint metadata, CSV metrics, JSON test metrics, class-balance summaries, and qualitative examples. These outputs are necessary for reproducibility and for comparing against the earlier U-Net baseline.

The smoke test reveals a known challenge in glacier segmentation: class imbalance. Even when roughly 18-27% of pixels are positive in the small subset, the model initially collapses toward background predictions. This motivates the use of Dice loss, careful threshold selection, normalization, longer training, and possibly class-balanced sampling.

Future full-data experiments should report:

1. SegFormer versus U-Net test Dice and IoU.
2. Precision-recall tradeoffs across thresholds.
3. Qualitative examples covering easy, difficult, and failure cases.
4. Ablation results for normalization strategy.
5. Runtime and memory comparison between U-Net and SegFormer.

## 8. Limitations

The current local results are based on only 10 files and one epoch, so they cannot support scientific claims about segmentation accuracy. Full evaluation must be performed on the complete dataset with a sufficiently large held-out test set. Additional care is also needed to avoid spatial leakage: neighboring patches from the same geographic region may be highly correlated, so future splits should ideally be spatially grouped when metadata supports it.

## 9. Conclusion

This work implements a SegFormer-style transformer pipeline for binary snow/glacier segmentation from six-channel Greenland NetCDF patches. The local smoke test verifies that training, evaluation, checkpointing, and visualization run successfully. The current metrics demonstrate workflow correctness rather than model quality. The next research step is to train on the complete server-hosted dataset, generate the paper artifacts from the full run, and compare the resulting Dice and IoU scores against the existing U-Net baseline.

## References

- Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. Advances in Neural Information Processing Systems.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. Medical Image Computing and Computer-Assisted Intervention.
