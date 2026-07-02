import torch

from method.segformer_greenland import (
    DiceBCELoss,
    MetricAccumulator,
    SegFormer,
    split_indices,
)


def tiny_model() -> SegFormer:
    return SegFormer(
        in_channels=6,
        embed_dims=(8, 16, 32, 64),
        depths=(1, 1, 1, 1),
        num_heads=(1, 2, 4, 8),
        sr_ratios=(4, 2, 1, 1),
        decoder_dim=16,
    )


def test_segformer_forward_preserves_spatial_shape():
    model = tiny_model()
    images = torch.randn(2, 6, 64, 64)

    logits = model(images)

    assert logits.shape == (2, 1, 64, 64)


def test_split_indices_are_reproducible_and_complete():
    first = split_indices(20, val_ratio=0.15, test_ratio=0.15, seed=42)
    second = split_indices(20, val_ratio=0.15, test_ratio=0.15, seed=42)

    assert first == second
    assert len(first["train"]) == 14
    assert len(first["val"]) == 3
    assert len(first["test"]) == 3
    assert sorted(first["train"] + first["val"] + first["test"]) == list(range(20))


def test_metrics_are_one_for_perfect_prediction():
    masks = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    logits = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]])
    metrics = MetricAccumulator()

    metrics.update(0.2, logits, masks, threshold=0.5)
    result = metrics.compute()

    assert result["dice"] > 0.999
    assert result["iou"] > 0.999
    assert result["accuracy"] > 0.999


def test_tiny_model_training_step_updates_parameters():
    model = tiny_model()
    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images = torch.randn(2, 6, 64, 64)
    masks = (torch.rand(2, 1, 64, 64) > 0.5).float()
    before = model.classifier.weight.detach().clone()

    loss = criterion(model(images), masks)
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
    assert not torch.equal(before, model.classifier.weight.detach())
