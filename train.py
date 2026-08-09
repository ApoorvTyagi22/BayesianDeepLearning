"""Training script for the MC-Dropout heteroscedastic ViT.

Fine-tunes the ViT backbone and uncertainty heads on the Kermany OCT2017
dataset (3-class AMD staging) using the heteroscedastic classification loss
of Kendall & Gal (2017). Weight-space regularisation is applied via AdamW
weight decay rather than an explicit L2 term in the loss (adding the L2 of
the pretrained backbone to the loss collapses it - see README).

Per-epoch validation reports per-class recall to catch mode collapse early:
a model predicting a single class for everything shows recall 1.0 / 0.0 / 0.0
long before the loss curve makes that obvious.
"""

from __future__ import annotations

import torch
import torch.optim as optim
from tqdm import tqdm

from data_module import CLASSES, get_train_val_loaders
from model import BayesianViT
from loss import HeteroscedasticClassificationLoss


@torch.no_grad()
def validate(
    model: BayesianViT, val_loader, device: torch.device
) -> tuple[float, list[float]]:
    """Compute validation accuracy and per-class recall.

    Args:
        model: Model under training.
        val_loader: Validation DataLoader.
        device: Torch device.

    Returns:
        Tuple of ``(accuracy, per_class_recall)``.
    """
    model.eval()
    num_classes = len(CLASSES)
    correct = torch.zeros(num_classes)
    total = torch.zeros(num_classes)
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        mu, _ = model(x)
        preds = mu.argmax(dim=1)
        for c in range(num_classes):
            mask = y == c
            total[c] += mask.sum().item()
            correct[c] += (preds[mask] == c).sum().item()
    recalls = [
        (correct[c] / total[c]).item() if total[c] > 0 else float("nan")
        for c in range(num_classes)
    ]
    accuracy = (correct.sum() / total.sum()).item() if total.sum() > 0 else 0.0
    return accuracy, recalls


def train_model(
    epochs: int = 5,
    batch_size: int = 32,
    lr_backbone: float = 3e-5,
    lr_heads: float = 1e-3,
    weight_decay: float = 1e-4,
    max_train_per_class: int | None = 4000,
) -> None:
    """Train the model and save the best weights by validation accuracy.

    Args:
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        lr_backbone: Learning rate for the pretrained ViT backbone
            (small, to fine-tune without destroying pretrained features).
        lr_heads: Learning rate for the freshly initialised mu/logvar heads.
        weight_decay: AdamW weight decay (the KL-to-prior surrogate).
        max_train_per_class: Per-class cap on training images (None = all).
    """
    print("Initializing data loaders...")
    train_loader, val_loader = get_train_val_loaders(
        batch_size=batch_size, max_train_per_class=max_train_per_class
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    model = BayesianViT(num_classes=len(CLASSES), dropout_p=0.2).to(device)
    criterion = HeteroscedasticClassificationLoss(num_samples=10).to(device)
    optimizer = optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": lr_backbone},
            {"params": model.fc_mu.parameters(), "lr": lr_heads},
            {"params": model.fc_logvar.parameters(), "lr": lr_heads},
        ],
        weight_decay=weight_decay,
    )

    best_val_acc = 0.0
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for x, y in progress_bar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred_mu, pred_var = model(x)
            loss = criterion(pred_mu, pred_var, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

        avg_loss = train_loss / len(train_loader)
        val_acc, recalls = validate(model, val_loader, device)
        recall_str = ", ".join(
            f"{cls}: {r:.2f}" for cls, r in zip(CLASSES, recalls)
        )
        print(
            f"Epoch {epoch + 1}: loss {avg_loss:.4f} | "
            f"val acc {val_acc:.4f} | recall [{recall_str}]"
        )
        if min(recalls) == 0.0:
            print(
                "  WARNING: a class has zero recall - possible mode collapse."
            )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "bayesian_vit.pth")
            print(f"  Saved new best weights (val acc {val_acc:.4f}).")

    print(
        f"Training complete. Best val acc: {best_val_acc:.4f}. "
        "Weights saved to bayesian_vit.pth"
    )


if __name__ == "__main__":
    train_model()
