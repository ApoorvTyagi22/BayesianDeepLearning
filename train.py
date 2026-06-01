"""Training script for the Bayesian Vision Transformer.

Trains the model using the ELBO objective (heteroscedastic NLL + KL divergence
proxy) with the Adam optimizer. Saves trained weights upon completion.
"""

import torch
import torch.optim as optim
from tqdm import tqdm

from data_module import get_dataloaders
from model import BayesianViT
from loss import HeteroscedasticClassificationLoss, compute_elbo_loss


def train_model(
    epochs: int = 5, batch_size: int = 16, lr: float = 1e-4
) -> None:
    """Train the Bayesian ViT and save model weights.

    Args:
        epochs: Number of training epochs.
        batch_size: Mini-batch size for the DataLoader.
        lr: Learning rate for Adam optimizer.
    """
    print("Initializing data loaders...")
    train_loader, _, _ = get_dataloaders(batch_size=batch_size)

    num_classes = 3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = BayesianViT(num_classes=num_classes, dropout_p=0.2).to(device)
    criterion = HeteroscedasticClassificationLoss(num_samples=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_nll = 0.0
        train_kl = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for x, y in progress_bar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss, nll, kl = compute_elbo_loss(
                model, x, y, criterion, kl_weight=0.001
            )
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_nll += nll.item()
            train_kl += kl.item()
            progress_bar.set_postfix(
                {"Loss": loss.item(), "NLL": nll.item(), "KL": kl.item()}
            )

        avg_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch + 1} Summary: Avg Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "bayesian_vit.pth")
    print("Training complete. Weights saved to bayesian_vit.pth")


if __name__ == "__main__":
    train_model(epochs=3)