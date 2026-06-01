"""Loss functions for Bayesian heteroscedastic classification.

Implements a Monte Carlo approximation to the expected negative log-likelihood
under learned aleatoric noise, combined with an L2-based KL divergence proxy
for the evidence lower bound (ELBO) objective.
"""

import torch
import torch.nn as nn


class HeteroscedasticClassificationLoss(nn.Module):
    """Monte Carlo approximation of the expected cross-entropy under noise.

    Samples logits from a Gaussian defined by the predicted mean and variance,
    then averages the cross-entropy loss across samples. This formulation
    allows the model to learn input-dependent (heteroscedastic) aleatoric
    uncertainty.

    Args:
        num_samples: Number of Monte Carlo samples for the expectation.
    """

    def __init__(self, num_samples: int = 10):
        super().__init__()
        self.num_samples = num_samples
        self.loss_fn = nn.CrossEntropyLoss(reduction="none")

    def forward(
        self, pred_mu: torch.Tensor, pred_var: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute the expected NLL via the reparameterization trick.

        Args:
            pred_mu: Predicted logit means, shape ``(batch_size, num_classes)``.
            pred_var: Predicted logit variances, shape ``(batch_size, num_classes)``.
            target: Ground-truth class indices, shape ``(batch_size,)``.

        Returns:
            Scalar mean loss over the batch.
        """
        std = torch.sqrt(pred_var + 1e-8)
        batch_size, num_classes = pred_mu.shape
        expected_loss = torch.zeros(batch_size, device=pred_mu.device)
        for _ in range(self.num_samples):
            epsilon = torch.randn(batch_size, num_classes, device=pred_mu.device)
            sampled_logits = pred_mu + std * epsilon
            expected_loss = expected_loss + self.loss_fn(sampled_logits, target)
        return (expected_loss / self.num_samples).mean()


def compute_elbo_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: HeteroscedasticClassificationLoss,
    kl_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the ELBO loss combining NLL and a KL divergence proxy.

    Uses an isotropic Gaussian prior with unit variance, yielding a KL term
    proportional to 0.5 * ||theta||^2 (equivalent to L2 weight decay).

    Args:
        model: The Bayesian ViT model.
        x: Input image batch.
        y: Ground-truth class labels.
        criterion: Heteroscedastic NLL loss module.
        kl_weight: Scaling factor for the KL term (controls regularization).

    Returns:
        Tuple of ``(elbo, nll, kl_div)`` tensors.
    """
    pred_mu, pred_var = model(x)
    nll = criterion(pred_mu, pred_var, y)
    l2_reg = sum(p.pow(2.0).sum() for p in model.parameters())
    kl_div = 0.5 * l2_reg
    elbo = nll + kl_weight * kl_div
    return elbo, nll, kl_div


if __name__ == "__main__":
    criterion = HeteroscedasticClassificationLoss(num_samples=10)
    mu_dummy = torch.randn(32, 3)
    var_dummy = torch.rand(32, 3) * 0.1
    target_dummy = torch.randint(0, 3, (32,))
    loss = criterion(mu_dummy, var_dummy, target_dummy)
    print(f"Computed NLL Loss: {loss.item()}")