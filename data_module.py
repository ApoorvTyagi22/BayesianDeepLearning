"""Data loading and preprocessing for AMD retinal image classification.

Provides dataset acquisition (via Kaggle or synthetic fallback), image
transforms including domain-shift augmentations, and DataLoader construction
for training, in-distribution testing, and distribution-shifted evaluation.
"""

import os

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import kagglehub

DATA_DIR = "./data"
AMDP_DIR = os.path.join(DATA_DIR, "amdp_dataset")
CLASSES = ["normal", "early_amd", "late_amd"]
IMG_SIZE = 224


def generate_synthetic_amdp() -> None:
    """Generate a synthetic AMD-like dataset for development and testing.

    Creates grayscale images with simple geometric patterns that mimic
    structural characteristics of each disease stage. The late_amd class
    is intentionally undersampled to reflect real-world class imbalance.
    """
    print("Generating synthetic AMDP dataset as fallback...")
    for split in ["train", "test"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(AMDP_DIR, split, cls), exist_ok=True)
            num_imgs = 100 if split == "train" else 20
            if cls == "late_amd":
                num_imgs = int(num_imgs * 0.6)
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
                img.save(os.path.join(AMDP_DIR, split, cls, f"synth_{i}.png"))
    print(f"Synthetic dataset created at {AMDP_DIR}")


def download_amdp_dataset() -> str:
    """Acquire the AMDP retinal imaging dataset.

    Attempts to download the dataset from Kaggle. If authentication fails
    or the download is unavailable, falls back to generating a synthetic
    dataset for development purposes.

    Returns:
        Path to the root directory containing train/test splits.
    """
    if os.path.exists(AMDP_DIR) and len(os.listdir(AMDP_DIR)) > 0:
        print("Dataset directory already exists.")
        return AMDP_DIR
    try:
        print("Attempting Kaggle download of Moorfields AMDP Dataset...")
        path = kagglehub.dataset_download("dummy/amdp-dataset-moorfields")
        print("Path to dataset files:", path)
        return path
    except Exception as e:
        print(f"Kaggle download failed or requires authentication: {e}")
        generate_synthetic_amdp()
        return AMDP_DIR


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


def get_dataloaders(
    batch_size: int = 32,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Construct DataLoaders for training, testing, and shifted evaluation.

    The shifted loader applies heavy augmentation (rotation + Gaussian noise)
    to simulate domain shift and stress-test uncertainty estimates.

    Args:
        batch_size: Number of samples per mini-batch.

    Returns:
        Tuple of ``(train_loader, test_loader, shifted_loader)``.
    """
    download_amdp_dataset()

    base_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    shifted_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomRotation(90),
            transforms.ToTensor(),
            AddGaussianNoise(0.0, 0.5),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_dir = os.path.join(AMDP_DIR, "train")
    test_dir = os.path.join(AMDP_DIR, "test")

    train_dataset = ImageFolder(train_dir, transform=base_transform)
    test_dataset = ImageFolder(test_dir, transform=base_transform)
    shifted_dataset = ImageFolder(test_dir, transform=shifted_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    shifted_loader = DataLoader(shifted_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, shifted_loader


if __name__ == "__main__":
    train_loader, test_loader, shifted_loader = get_dataloaders(batch_size=16)
    for x, y in train_loader:
        print(f"Train Batch shape: {x.shape}, Labels: {y.shape}")
        break
    for x, y in shifted_loader:
        print(f"Shifted (Noisy/Rotated) Batch shape: {x.shape}")
        break