"""MC-Dropout Vision Transformer for uncertainty-aware image classification.

Implements a ViT backbone with a heteroscedastic output head (predicting
per-class logit means and log-variances) and Monte Carlo Dropout for
epistemic uncertainty (Gal & Ghahramani, 2016; Kendall & Gal, 2017).

Dropout training is a practical approximation to variational inference in
a deep Gaussian process: sampling dropout masks at test time draws from an
approximate posterior over network functions, so the variance of predictions
across passes estimates epistemic (model) uncertainty. The learned variance
head captures aleatoric (data) uncertainty.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import timm

# Clamp bounds for the predicted log-variance. Prevents exp() overflow early
# in training when the head is poorly calibrated (unbounded log-variance was
# a source of NaN logits in a previous version of this project).
LOGVAR_MIN = -10.0
LOGVAR_MAX = 6.0


class BayesianViT(nn.Module):
    """Vision Transformer with MC Dropout and a heteroscedastic head.

    Uses a pretrained ViT-Small backbone (patch size 16, input 224x224) as a
    feature extractor, followed by dropout and two linear heads that predict
    per-class logit means and log-variances. The predicted variance captures
    aleatoric uncertainty; epistemic uncertainty is estimated at test time as
    the variance of softmax outputs across stochastic (MC Dropout) passes.

    Args:
        num_classes: Number of target classes.
        dropout_p: Dropout probability applied to backbone features. This is
            the dropout that is re-enabled at inference for MC sampling.
    """

    def __init__(self, num_classes: int = 3, dropout_p: float = 0.2):
        super().__init__()
        self.backbone = timm.create_model("vit_small_patch16_224", pretrained=True)
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Identity()
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc_mu = nn.Linear(in_features, num_classes)
        self.fc_logvar = nn.Linear(in_features, num_classes)

        # Start the variance head near a small constant variance so early
        # training is dominated by the mean head (standard practice for
        # heteroscedastic models).
        nn.init.zeros_(self.fc_logvar.weight)
        nn.init.constant_(self.fc_logvar.bias, -3.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute predictive mean logits and variance.

        Args:
            x: Input image batch of shape ``(batch_size, 3, 224, 224)``.

        Returns:
            Tuple of ``(pred_mu, pred_var)`` where each tensor has shape
            ``(batch_size, num_classes)``. ``pred_mu`` contains logit means
            and ``pred_var`` contains exponentiated (clamped) log-variances.
        """
        features = self.backbone(x)
        features = self.dropout(features)
        pred_mu = self.fc_mu(features)
        pred_logvar = self.fc_logvar(features).clamp(LOGVAR_MIN, LOGVAR_MAX)
        pred_var = torch.exp(pred_logvar)
        return pred_mu, pred_var


if __name__ == "__main__":
    model = BayesianViT(num_classes=3)
    dummy_input = torch.randn(2, 3, 224, 224)
    mu, var = model(dummy_input)
    print(f"Pred Mean shape: {mu.shape}")
    print(f"Pred Var shape: {var.shape}")
    assert torch.isfinite(mu).all() and torch.isfinite(var).all()
    print("Forward pass produces finite outputs.")
