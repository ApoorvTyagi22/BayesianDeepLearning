"""Data loading and preprocessing for AMD-focused OCT scan classification.

Uses the Kermany et al. OCT2017 dataset (public, ~84k optical coherence
tomography scans; Kaggle: ``paultimothymooney/kermany2018``) mapped to a
3-class AMD staging problem:

    NORMAL -> normal      (healthy retina)
    DRUSEN -> early_amd   (drusen deposits are the hallmark of early AMD)
    CNV    -> late_amd    (choroidal neovascularisation = wet/late AMD)

The DME class (diabetic macular edema) is excluded as it is a diabetic
pathology, not an AMD stage.

Also provides distribution-shift augmentations (rotation + Gaussian noise)
for stress-testing uncertainty estimates, and a synthetic fallback dataset
so the pipeline can be smoke-tested without Kaggle credentials. Results on
the synthetic fallback are for pipeline validation only.
"""

from __future__ import annotations

import os
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import kagglehub

DATA_DIR = "./data"
SYNTH_DIR = os.path.join(DATA_DIR, "synthetic_oct")
CLASSES = ["normal", "early_amd", "late_amd"]
# Kermany folder name -> (our label index)
KERMANY_CLASS_MAP = {"NORMAL": 0, "DRUSEN": 1, "CNV": 2}
IMG_SIZE = 224
SEED = 42


def generate_synthetic_dataset() -> None:
    """Generate a small synthetic OCT-like dataset for smoke tests.

    Creates grayscale images with simple geometric patterns that loosely
    mimic structural characteristics of each class. This exists ONLY so the
    pipeline runs end-to-end without Kaggle credentials; models trained on
    it are not meaningful.
    """
    print("WARNING: generating SYNTHETIC fallback data (smoke-test only).")
    for split in ["train", "test"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(SYNTH_DIR, split, cls), exist_ok=True)
            num_imgs = 100 if split == "train" else 20
            for i in range(num_imgs):
                img_data = (np.random.rand(IMG_SIZE, IMG_SIZE) * 100 + 50).astype(
                    np.uint8
                )
                if cls == "early_amd":
                    for _ in range(5):
                        cx, cy = np.random.randint(10, IMG_SIZE - 10, size=2)
                        img_data[cx : cx + 5, cy : cy + 5] = 200
                elif cls == "late_amd":
                    cx, cy = np.random.randint(20, IMG_SIZE - 20, size=2)
                    img_data[cx : cx + 20, cy : cy + 20] = 30
                img = Image.fromarray(img_data, mode="L").convert("RGB")
                img.save(os.path.join(SYNTH_DIR, split, cls, f"synth_{i}.png"))
    print(f"Synthetic dataset created at {SYNTH_DIR}")


def _find_oct_root(download_path: str) -> str | None:
    """Locate the OCT2017 directory containing train/ and test/ splits.

    The Kaggle archive layout varies between versions (some contain an
    ``OCT2017 `` directory with a trailing space), so search for a directory
    that has both ``train/NORMAL`` and ``test/NORMAL``.

    Args:
        download_path: Root path returned by kagglehub.

    Returns:
        Path to the split root, or ``None`` if not found.
    """
    for root, dirs, _ in os.walk(download_path):
        if "train" in dirs and "test" in dirs:
            if os.path.isdir(os.path.join(root, "train", "NORMAL")):
                return root
    return None


def download_oct_dataset() -> str | None:
    """Download the Kermany OCT2017 dataset from Kaggle.

    Requires Kaggle credentials (``~/.kaggle/kaggle.json`` or the
    ``KAGGLE_USERNAME``/``KAGGLE_KEY`` env vars). Falls back to ``None`` if
    unavailable, in which case callers should use the synthetic dataset.

    Returns:
        Path to the OCT2017 split root, or ``None`` on failure.
    """
    try:
        print("Downloading Kermany OCT2017 dataset from Kaggle (~10.8 GB)...")
        path = kagglehub.dataset_download("paultimothymooney/kermany2018")
        root = _find_oct_root(path)
        if root is None:
            print(f"Downloaded to {path} but could not locate train/test splits.")
            return None
        print(f"OCT2017 dataset ready at: {root}")
        return root
    except Exception as e:
        print(f"Kaggle download failed or requires authentication: {e}")
        return None


class OCTDataset(Dataset):
    """OCT scans from the Kermany dataset mapped to 3 AMD classes.

    Args:
        split_dir: Path to a ``train`` or ``test`` split directory containing
            NORMAL/DRUSEN/CNV/DME class folders.
        transform: Torchvision transform applied to each image.
        max_per_class: Optional cap on images per class (deterministic,
            seeded). Capping both bounds training time and roughly balances
            the classes (CNV alone has ~37k training scans).
    """

    def __init__(
        self,
        split_dir: str,
        transform=None,
        max_per_class: int | None = None,
    ):
        self.transform = transform
        self.samples: list[tuple[str, int]] = []
        rng = random.Random(SEED)
        for folder, label in KERMANY_CLASS_MAP.items():
            class_dir = os.path.join(split_dir, folder)
            if not os.path.isdir(class_dir):
                continue
            files = sorted(
                f
                for f in os.listdir(class_dir)
                if f.lower().endswith((".jpeg", ".jpg", ".png"))
            )
            if max_per_class is not None and len(files) > max_per_class:
                files = rng.sample(files, max_per_class)
            self.samples.extend(
                (os.path.join(class_dir, f), label) for f in files
            )
        rng.shuffle(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class AddGaussianNoise:
    """Torchvision-compatible transform that adds Gaussian noise to a tensor.

    Args:
        mean: Mean of the additive noise distribution.
        std: Standard deviation of the additive noise distribution.
    """

    def __init__(self, mean: float = 0.0, std: float = 1.0):
        self.mean = mean
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply additive Gaussian noise to the input tensor."""
        return tensor + torch.randn(tensor.size()) * self.std + self.mean

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(mean={self.mean}, std={self.std})"


def _build_transforms() -> tuple:
    """Return (train, eval, shifted) transform pipelines."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    shifted_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomRotation(90),
            transforms.ToTensor(),
            AddGaussianNoise(0.0, 0.5),
            normalize,
        ]
    )
    return train_transform, eval_transform, shifted_transform


def _resolve_split_dirs() -> tuple[str, str]:
    """Return (train_dir, test_dir), preferring real data over synthetic."""
    root = download_oct_dataset()
    if root is not None:
        return os.path.join(root, "train"), os.path.join(root, "test")
    if not (
        os.path.isdir(os.path.join(SYNTH_DIR, "train"))
        and os.path.isdir(os.path.join(SYNTH_DIR, "test"))
    ):
        generate_synthetic_dataset()
    return os.path.join(SYNTH_DIR, "train"), os.path.join(SYNTH_DIR, "test")


def get_dataloaders(
    batch_size: int = 32,
    max_train_per_class: int | None = 4000,
    max_test_per_class: int | None = None,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Construct DataLoaders for training, testing, and shifted evaluation.

    The shifted loader applies heavy augmentation (rotation + Gaussian noise)
    to the test split to simulate domain shift and stress-test uncertainty.

    Args:
        batch_size: Number of samples per mini-batch.
        max_train_per_class: Per-class cap on training images (None = all).
            The default of 4000/class keeps a full run tractable on a laptop
            GPU while remaining ~150x larger than the old synthetic set.
        max_test_per_class: Per-class cap on test images (None = all).
        num_workers: DataLoader worker processes.

    Returns:
        Tuple of ``(train_loader, test_loader, shifted_loader)``.
    """
    train_dir, test_dir = _resolve_split_dirs()
    train_transform, eval_transform, shifted_transform = _build_transforms()

    train_dataset = OCTDataset(
        train_dir, transform=train_transform, max_per_class=max_train_per_class
    )
    test_dataset = OCTDataset(
        test_dir, transform=eval_transform, max_per_class=max_test_per_class
    )
    shifted_dataset = OCTDataset(
        test_dir, transform=shifted_transform, max_per_class=max_test_per_class
    )

    print(
        f"Dataset sizes - train: {len(train_dataset)}, "
        f"test: {len(test_dataset)}, shifted: {len(shifted_dataset)}"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    shifted_loader = DataLoader(
        shifted_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, test_loader, shifted_loader


def get_train_val_loaders(
    batch_size: int = 32,
    max_train_per_class: int | None = 4000,
    val_fraction: float = 0.1,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """Split the training data into train/validation loaders.

    Used during training for model selection so the test split stays
    untouched until final evaluation.

    Args:
        batch_size: Number of samples per mini-batch.
        max_train_per_class: Per-class cap on training images (None = all).
        val_fraction: Fraction of training samples held out for validation.
        num_workers: DataLoader worker processes.

    Returns:
        Tuple of ``(train_loader, val_loader)``.
    """
    train_dir, _ = _resolve_split_dirs()
    train_transform, eval_transform, _ = _build_transforms()

    full_train = OCTDataset(
        train_dir, transform=train_transform, max_per_class=max_train_per_class
    )
    # Same files/labels, eval-time transform for the validation view.
    full_val = OCTDataset(
        train_dir, transform=eval_transform, max_per_class=max_train_per_class
    )
    full_val.samples = full_train.samples  # identical ordering

    n_val = int(len(full_train) * val_fraction)
    indices = list(range(len(full_train)))
    random.Random(SEED).shuffle(indices)
    val_idx, train_idx = indices[:n_val], indices[n_val:]

    train_loader = DataLoader(
        torch.utils.data.Subset(full_train, train_idx),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(full_val, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader


if __name__ == "__main__":
    train_loader, test_loader, shifted_loader = get_dataloaders(batch_size=16)
    for x, y in train_loader:
        print(f"Train Batch shape: {x.shape}, Labels: {y[:8].tolist()}")
        break
    for x, y in shifted_loader:
        print(f"Shifted (Noisy/Rotated) Batch shape: {x.shape}")
        break
