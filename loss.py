"""Loss functions for heteroscedastic classification.

Implements a Monte Carlo approximation to the expected cross-entropy under
learned aleatoric (input-dependent) logit noise, following Kendall & Gal
(2017), "What Uncertainties Do We Need in Bayesian Deep Learning for
Computer Vision?".

Weight-space regularisation (the KL-to-prior term of the variational
objective) is handled by AdamW weight decay in the training script rather
than being added to this loss. A previous version of this project summed
the L2 norm of *all* parameters (including the pretrained backbone) into
the loss, which collapsed the backbone toward zero — see README.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class HeteroscedasticClassificationLoss(nn.Module):
    """Monte Carlo approximation of the expected cross-entropy under noise.

    Samples logits from a Gaussian defined by the predicted mean and variance
    (reparameterization trick), then averages the cross-entropy across
    samples. This lets the model learn input-dependent aleatoric uncertainty:
    raising the predicted variance on ambiguous inputs lowers the expected
    loss, so the variance head learns to flag noisy data.

    Args:
        num_samples: Number of Monte Carlo samples for the expectation.
        class_weights: Optional per-class weights (shape ``(num_classes,)``)
            for handling class imbalance.
    """

    def __init__(
        self, num_samples: int = 10, class_weights: torch.Tensor | None = None
    ):
        super().__init__()
        self.num_samples = num_samples
        self.loss_fn = nn.CrossEntropyLoss(reduction="none", weight=class_weights)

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


if __name__ == "__main__":
    criterion = HeteroscedasticClassificationLoss(num_samples=10)
    mu_dummy = torch.randn(32, 3)
    var_dummy = torch.rand(32, 3) * 0.1
    target_dummy = torch.randint(0, 3, (32,))
    loss = criterion(mu_dummy, var_dummy, target_dummy)
    print(f"Computed NLL Loss: {loss.item()}")
