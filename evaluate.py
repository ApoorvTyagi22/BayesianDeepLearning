"""Comprehensive evaluation pipeline for the Bayesian Vision Transformer.

Runs MC Dropout inference across in-distribution, domain-shifted, and
out-of-distribution datasets, then generates classification metrics,
calibration diagnostics, uncertainty decomposition plots, and OOD
detection AUROC scores.
"""

from __future__ import annotations

import os

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from data_module import get_dataloaders, IMG_SIZE, CLASSES
from model import BayesianViT
from inference import mc_dropout_inference


def get_cifar10_ood_loader(batch_size: int = 16) -> DataLoader:
    """Create a DataLoader of CIFAR-10 samples as out-of-distribution data.

    Args:
        batch_size: Number of samples per batch.

    Returns:
        DataLoader containing 100 CIFAR-10 test images resized to match
        the model input resolution.
    """
    transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )
    subset = torch.utils.data.Subset(dataset, range(100))
    return DataLoader(subset, batch_size=batch_size, shuffle=False)


def compute_ece(
    confidences: np.ndarray,
    accuracies_bin: np.ndarray,
    counts: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute the Expected Calibration Error (ECE).

    Args:
        confidences: Mean confidence per bin.
        accuracies_bin: Mean accuracy per bin.
        counts: Number of samples in each bin.
        n_bins: Number of calibration bins.

    Returns:
        Scalar ECE value.
    """
    total = counts.sum()
    if total == 0:
        return 0.0
    return float(np.sum(counts * np.abs(accuracies_bin - confidences)) / total)


def evaluate_model(
    model_path: str = "bayesian_vit.pth", device: torch.device | None = None
) -> None:
    """Run the full evaluation pipeline and generate reports.

    Evaluates the model on three datasets (clean test, noisy-shifted test,
    CIFAR-10 OOD), computes classification and calibration metrics, and
    produces diagnostic visualizations saved to the working directory.

    Args:
        model_path: Path to the saved model state dict.
        device: Torch device for inference.
    """
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    print("=" * 60)
    print("  Bayesian ViT — Comprehensive Evaluation")
    print("=" * 60)

    print("\n[1/5] Loading datasets...")
    _, test_loader, shifted_loader = get_dataloaders(batch_size=16)
    cifar10_loader = get_cifar10_ood_loader(batch_size=16)

    print(f"[2/5] Loading model from {model_path}...")
    model = BayesianViT(num_classes=3).to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("  Loaded trained weights.")
    else:
        print(f"  {model_path} not found — using untrained weights.")

    results = []

    def process_loader(loader: DataLoader, dataset_name: str, mc_T: int = 20) -> dict:
        """Run MC Dropout inference on a loader and collect metrics.

        Args:
            loader: DataLoader to evaluate.
            dataset_name: Label for the dataset in reports.
            mc_T: Number of MC forward passes.

        Returns:
            Dictionary containing predictions, uncertainties, and labels.
        """
        print(f"\n[*] Evaluating: {dataset_name}  (T={mc_T} MC passes)...")
        all_labels, all_preds = [], []
        all_probs = []
        all_aleatoric = []
        all_epistemic = []
        all_max_conf = []

        for x, y in loader:
            x = x.to(device)
            mean_pred, aleatoric, epistemic, _ = mc_dropout_inference(
                model, x, T=mc_T
            )
            preds = torch.argmax(mean_pred, dim=1).cpu().numpy()
            probs = mean_pred.cpu().numpy()
            ale_scalar = aleatoric.mean(dim=1).cpu().numpy()
            epi_scalar = epistemic.mean(dim=1).cpu().numpy()
            max_conf = mean_pred.max(dim=1).values.cpu().numpy()

            all_labels.extend(y.cpu().numpy())
            all_preds.extend(preds)
            all_probs.append(probs)
            all_aleatoric.extend(ale_scalar)
            all_epistemic.extend(epi_scalar)
            all_max_conf.extend(max_conf)

        all_probs = np.concatenate(all_probs, axis=0)
        all_aleatoric = np.array(all_aleatoric, dtype=np.float64)
        all_epistemic = np.array(all_epistemic, dtype=np.float64)
        all_max_conf = np.array(all_max_conf, dtype=np.float64)
        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)

        is_ood = "OOD" in dataset_name
        acc = 0.0 if is_ood else accuracy_score(all_labels, all_preds)
        mean_ale = float(np.nanmean(all_aleatoric))
        mean_epi = float(np.nanmean(all_epistemic))
        mean_conf = float(np.nanmean(all_max_conf))

        results.append(
            {
                "Dataset": dataset_name,
                "Accuracy": round(acc, 4),
                "Mean Aleatoric": f"{mean_ale:.2e}",
                "Mean Epistemic": f"{mean_epi:.2e}",
                "Mean Confidence": round(mean_conf, 4),
                "Samples": len(all_labels),
            }
        )
        return {
            "labels": all_labels,
            "preds": all_preds,
            "probs": all_probs,
            "aleatoric": all_aleatoric,
            "epistemic": all_epistemic,
            "max_conf": all_max_conf,
            "is_ood": is_ood,
        }

    print("\n[3/5] Running MC Dropout inference on 3 datasets...")
    test_out = process_loader(test_loader, "Standard Test")
    shift_out = process_loader(shifted_loader, "Shifted (Noisy) Test")
    ood_out = process_loader(cifar10_loader, "CIFAR-10 (OOD)")

    print("\n[4/5] Generating reports and plots...")
    df_results = pd.DataFrame(results)
    df_results.to_csv("uncertainty_report.csv", index=False)
    print("\n" + df_results.to_string(index=False))

    print("\n--- Per-Class Classification Report (Standard Test) ---")
    report = classification_report(
        test_out["labels"], test_out["preds"], target_names=CLASSES, zero_division=0
    )
    print(report)
    with open("classification_report.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(test_out["labels"], test_out["preds"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASSES, yticklabels=CLASSES, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix — Standard Test Set")
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("  confusion_matrix.png saved")

    labels_bar = ["Clean Test", "Noisy Shift", "CIFAR-10 OOD"]
    epi_means = [
        np.nanmean(test_out["epistemic"]),
        np.nanmean(shift_out["epistemic"]),
        np.nanmean(ood_out["epistemic"]),
    ]
    ale_means = [
        np.nanmean(test_out["aleatoric"]),
        np.nanmean(shift_out["aleatoric"]),
        np.nanmean(ood_out["aleatoric"]),
    ]
    x_pos = np.arange(len(labels_bar))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x_pos - width / 2, epi_means, width, label="Epistemic", color="#4C72B0")
    ax.bar(x_pos + width / 2, ale_means, width, label="Aleatoric", color="#DD8452")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_bar)
    ax.set_ylabel("Mean Uncertainty")
    ax.set_title("Uncertainty Decomposition vs. Data Shift")
    ax.legend()
    fig.tight_layout()
    fig.savefig("epistemic_vs_corruption.png", dpi=150)
    plt.close(fig)
    print("  epistemic_vs_corruption.png saved")

    n_bins = 10
    probs = test_out["probs"]
    labels = test_out["labels"]
    max_conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(float)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_confs = np.zeros(n_bins)
    bin_accs = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)

    for b in range(n_bins):
        lo, hi = bin_boundaries[b], bin_boundaries[b + 1]
        mask = (max_conf > lo) & (max_conf <= hi)
        if mask.sum() > 0:
            bin_confs[b] = max_conf[mask].mean()
            bin_accs[b] = correct[mask].mean()
            bin_counts[b] = mask.sum()

    ece = compute_ece(bin_confs, bin_accs, bin_counts, n_bins)
    print(f"\n  Expected Calibration Error (ECE): {ece:.4f}")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.bar(
        bin_confs, bin_accs, width=1.0 / n_bins,
        alpha=0.6, edgecolor="black", label="Model",
    )
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability Diagram  (ECE = {ece:.4f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig("reliability_diagram.png", dpi=150)
    plt.close(fig)
    print("  reliability_diagram.png saved")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, unc_name, idx in zip(axes, ["Epistemic", "Aleatoric"], [0, 1]):
        for out, lbl, color in [
            (test_out, "Clean Test", "#4C72B0"),
            (shift_out, "Noisy Shift", "#DD8452"),
            (ood_out, "CIFAR-10 OOD", "#C44E52"),
        ]:
            key = "epistemic" if idx == 0 else "aleatoric"
            vals = out[key]
            ax.hist(vals, bins=30, alpha=0.5, label=lbl, color=color, density=True)
        ax.set_title(f"{unc_name} Uncertainty Distribution")
        ax.set_xlabel("Uncertainty")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("uncertainty_histograms.png", dpi=150)
    plt.close(fig)
    print("  uncertainty_histograms.png saved")

    id_epi = test_out["epistemic"]
    ood_epi = ood_out["epistemic"]
    ood_labels = np.concatenate([np.zeros(len(id_epi)), np.ones(len(ood_epi))])
    ood_scores = np.concatenate([id_epi, ood_epi])

    if len(np.unique(ood_labels)) == 2 and not np.isnan(ood_scores).all():
        auroc = roc_auc_score(ood_labels, ood_scores)
        print(f"\n  OOD Detection AUROC (epistemic): {auroc:.4f}")
        with open("uncertainty_report.csv", "a") as f:
            f.write(f"\nOOD Detection AUROC (epistemic),{auroc:.4f},,,\n")
            f.write(f"ECE (Standard Test),{ece:.4f},,,\n")
    else:
        print("  Could not compute OOD AUROC (degenerate data).")

    print("\n[5/5] Done! Generated files:")
    output_files = [
        "uncertainty_report.csv",
        "classification_report.txt",
        "confusion_matrix.png",
        "epistemic_vs_corruption.png",
        "reliability_diagram.png",
        "uncertainty_histograms.png",
    ]
    for fname in output_files:
        status = "+" if os.path.exists(fname) else "-"
        print(f"  [{status}] {fname}")
    print("=" * 60)


if __name__ == "__main__":
    evaluate_model()