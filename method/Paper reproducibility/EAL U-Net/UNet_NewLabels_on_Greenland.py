import os
from pathlib import Path

import numpy as np
import xarray as xr
from netCDF4 import Dataset as NetCDFFile

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ============================================================
# Settings
# ============================================================
ROOT_DIR = Path(
    "/Users/rafathossain/Courses/MLDEV Research/data/0410__greenland_2020/winter/patched_tiffs_winter_r_128_s_64"
)

# Must stay a Path object: the code calls .exists() and .name on it
CHECKPOINT_PATH = Path(
    "/Users/rafathossain/Courses/Research Position/training"
    "/Greenland_finetuning_results/checkpoints"
    "/best_finetuned_checkpoint.pth"
)

INPUT_VARIABLE = "band_data"
REFERENCE_LABEL_VARIABLE = "mask_combined_binary"
OUTPUT_LABEL_VARIABLE = "finetuning_phase1"

BATCH_SIZE = 16
NUM_WORKERS = 8

# Extra DataLoader options that are only legal when num_workers > 0
PERSISTENT_WORKERS = True
PREFETCH_FACTOR = 4

# Probability threshold for conversion to a binary label
THRESHOLD = 0.5

# True:
# Replace finetuning_phase1 values when the variable already exists.
#
# False:
# Skip files that already contain finetuning_phase1.
OVERWRITE_EXISTING = True

# Apple Silicon first, then CUDA, then CPU
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("=" * 60)
print("Resolved device :", DEVICE, f"(type={DEVICE.type})")
print("Checkpoint      :", CHECKPOINT_PATH)
print("Data root       :", ROOT_DIR)
print("Batch size      :", BATCH_SIZE)
print("Num workers     :", NUM_WORKERS)
print("=" * 60)


# ============================================================
# Model architecture
# Must match the architecture used during training
# ============================================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=6, out_channels=1):
        super().__init__()

        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(512, 1024)

        self.up4 = nn.ConvTranspose2d(
            1024,
            512,
            kernel_size=2,
            stride=2
        )
        self.dec4 = DoubleConv(1024, 512)

        self.up3 = nn.ConvTranspose2d(
            512,
            256,
            kernel_size=2,
            stride=2
        )
        self.dec3 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(
            256,
            128,
            kernel_size=2,
            stride=2
        )
        self.dec2 = DoubleConv(256, 128)

        self.up1 = nn.ConvTranspose2d(
            128,
            64,
            kernel_size=2,
            stride=2
        )
        self.dec1 = DoubleConv(128, 64)

        self.out = nn.Conv2d(
            64,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.bottleneck(self.pool4(e4))

        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.out(d1)


# ============================================================
# Collect every NetCDF file recursively
# ============================================================
def collect_netcdf_files(root_dir):
    files = sorted(root_dir.rglob("*.nc"))

    print("\nNetCDF files found:", len(files))

    if not files:
        raise FileNotFoundError(
            f"No .nc files were found under:\n{root_dir}"
        )

    return files


# ============================================================
# Inference dataset
# Only band_data is required
# ============================================================
class InferenceDataset(Dataset):
    def __init__(self, files):
        self.files = [Path(path) for path in files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]

        with xr.open_dataset(path) as ds:
            if INPUT_VARIABLE not in ds:
                raise KeyError(
                    f"'{INPUT_VARIABLE}' was not found in:\n{path}"
                )

            image = ds[INPUT_VARIABLE].values.astype(
                np.float32
            )

        # Match the training preprocessing
        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        if image.ndim != 3:
            raise ValueError(
                f"Expected band_data with shape "
                f"(channels, height, width), but found "
                f"{image.shape} in:\n{path}"
            )

        if image.shape[0] != 6:
            raise ValueError(
                f"Expected 6 input bands, but found "
                f"{image.shape[0]} bands in:\n{path}"
            )

        return torch.from_numpy(image), str(path)


# ============================================================
# Checkpoint loader
# Supports raw state_dict and common checkpoint dictionaries
# ============================================================
def load_checkpoint(model, checkpoint_path, device):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}"
        )

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        # Compatibility with older PyTorch versions
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device
        )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            # Your training code saves model.state_dict() directly
            state_dict = checkpoint
    else:
        raise TypeError(
            "The checkpoint does not contain a valid state_dict."
        )

    # Support checkpoints saved through DataParallel
    cleaned_state_dict = {}

    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]

        cleaned_state_dict[key] = value

    model.load_state_dict(
        cleaned_state_dict,
        strict=True
    )

    print("\nCheckpoint loaded successfully.")


# ============================================================
# Write prediction into the original NetCDF file
# ============================================================
def write_prediction_to_netcdf(
    nc_path,
    prediction,
    threshold,
    checkpoint_name
):
    prediction = np.asarray(
        prediction,
        dtype=np.int8
    )

    with NetCDFFile(nc_path, mode="a") as nc:

        if REFERENCE_LABEL_VARIABLE not in nc.variables:
            raise KeyError(
                f"'{REFERENCE_LABEL_VARIABLE}' was not found "
                f"in:\n{nc_path}"
            )

        reference_variable = nc.variables[
            REFERENCE_LABEL_VARIABLE
        ]

        reference_dimensions = (
            reference_variable.dimensions
        )
        reference_shape = reference_variable.shape

        if prediction.shape != reference_shape:
            raise ValueError(
                f"Prediction shape {prediction.shape} does not "
                f"match {REFERENCE_LABEL_VARIABLE} shape "
                f"{reference_shape} in:\n{nc_path}"
            )

        if OUTPUT_LABEL_VARIABLE in nc.variables:
            if not OVERWRITE_EXISTING:
                return "skipped"

            output_variable = nc.variables[
                OUTPUT_LABEL_VARIABLE
            ]

            if output_variable.dimensions != reference_dimensions:
                raise ValueError(
                    f"Existing '{OUTPUT_LABEL_VARIABLE}' has "
                    f"dimensions {output_variable.dimensions}, "
                    f"but '{REFERENCE_LABEL_VARIABLE}' has "
                    f"dimensions {reference_dimensions} in:\n"
                    f"{nc_path}"
                )

            if output_variable.shape != reference_shape:
                raise ValueError(
                    f"Existing '{OUTPUT_LABEL_VARIABLE}' has "
                    f"shape {output_variable.shape}, but expected "
                    f"{reference_shape} in:\n{nc_path}"
                )

        else:
            # Compression is supported for NetCDF4 files
            if nc.data_model in [
                "NETCDF4",
                "NETCDF4_CLASSIC"
            ]:
                output_variable = nc.createVariable(
                    OUTPUT_LABEL_VARIABLE,
                    np.int8,
                    reference_dimensions,
                    zlib=True,
                    complevel=4,
                    shuffle=True
                )
            else:
                output_variable = nc.createVariable(
                    OUTPUT_LABEL_VARIABLE,
                    np.int8,
                    reference_dimensions
                )

            output_variable.long_name = (
                "Phase 1 fine-tuning binary pseudo-label"
            )
            output_variable.description = (
                "Binary segmentation prediction generated "
                "from the trained U-Net checkpoint"
            )

            output_variable.flag_values = np.array(
                [0, 1],
                dtype=np.int8
            )
            output_variable.flag_meanings = (
                "background foreground"
            )

        output_variable[:] = prediction

        output_variable.probability_threshold = float(
            threshold
        )
        output_variable.source_checkpoint = checkpoint_name

        nc.sync()

    return "saved"


# ============================================================
# Main inference
# ============================================================
def main():
    files = collect_netcdf_files(ROOT_DIR)

    dataset = InferenceDataset(files)

    # persistent_workers and prefetch_factor are only valid
    # when worker processes are actually spawned
    worker_options = {}

    if NUM_WORKERS > 0:
        worker_options["persistent_workers"] = PERSISTENT_WORKERS
        worker_options["prefetch_factor"] = PREFETCH_FACTOR

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        # pin_memory is a CUDA concept and is not valid on MPS
        pin_memory=False,
        **worker_options
    )

    model = UNet(
        in_channels=6,
        out_channels=1
    ).to(DEVICE)

    load_checkpoint(
        model,
        CHECKPOINT_PATH,
        DEVICE
    )

    model.eval()

    saved_count = 0
    skipped_count = 0
    failed_files = []

    progress_bar = tqdm(
        total=len(dataset),
        desc="Inference and NetCDF update"
    )

    with torch.inference_mode():
        for images, paths in loader:
            images = images.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(images)
            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities >= THRESHOLD
            ).to(torch.int8)

            predictions = (
                predictions
                .squeeze(1)
                .cpu()
                .numpy()
            )

            for path, prediction in zip(
                paths,
                predictions
            ):
                try:
                    status = write_prediction_to_netcdf(
                        nc_path=path,
                        prediction=prediction,
                        threshold=THRESHOLD,
                        checkpoint_name=CHECKPOINT_PATH.name
                    )

                    if status == "saved":
                        saved_count += 1
                    else:
                        skipped_count += 1

                except Exception as error:
                    failed_files.append(
                        (path, str(error))
                    )

                    print(
                        f"\nERROR for file:\n{path}\n"
                        f"{error}\n"
                    )

                progress_bar.update(1)

    progress_bar.close()

    print("\n" + "=" * 60)
    print("Inference completed")
    print("=" * 60)
    print("Total files :", len(files))
    print("Saved       :", saved_count)
    print("Skipped     :", skipped_count)
    print("Failed      :", len(failed_files))

    if failed_files:
        error_log_path = (
            ROOT_DIR /
            "finetuning_phase1_failed_files.txt"
        )

        with open(
            error_log_path,
            mode="w",
            encoding="utf-8"
        ) as file:
            for path, error in failed_files:
                file.write(f"File: {path}\n")
                file.write(f"Error: {error}\n")
                file.write("-" * 80 + "\n")

        print("\nFailure log saved to:")
        print(error_log_path)

    print(
        f"\nEach successful NetCDF file now contains "
        f"the variable:\n{OUTPUT_LABEL_VARIABLE}"
    )


if __name__ == "__main__":
    main()