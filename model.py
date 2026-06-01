"""Bayesian Vision Transformer for uncertainty-aware image classification.

This module implements a Vision Transformer (ViT) backbone with Bayesian linear
output heads that produce heteroscedastic predictive distributions. The model
decomposes predictive uncertainty into aleatoric (data-inherent) and epistemic
(model) components via learned mean and variance outputs combined with
Monte Carlo dropout at inference time.
"""

import torch
import torch.nn as nn
import timm
import pyro.distributions as dist
from pyro.nn import PyroModule, PyroSample


class BayesianLinear(PyroModule):
    """Fully connected layer with Bayesian weight priors.

    Wraps a standard linear layer with isotropic Gaussian priors on weights
    and biases, enabling posterior inference through Pyro's stochastic
    variational framework.

    Args:
        in_features: Dimensionality of input features.
        out_features: Dimensionality of output features.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = PyroModule[nn.Linear](in_features, out_features)
        self.linear.weight = PyroSample(
            dist.Normal(0.0, 1.0).expand([out_features, in_features]).to_event(2)
        )
        self.linear.bias = PyroSample(
            dist.Normal(0.0, 1.0).expand([out_features]).to_event(1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the Bayesian linear transformation.

        Args:
            x: Input tensor of shape ``(batch_size, in_features)``.

        Returns:
            Output tensor of shape ``(batch_size, out_features)``.
        """
        return self.linear(x)


class BayesianViT(nn.Module):
    """Bayesian Vision Transformer with heteroscedastic output heads.

    Uses a pretrained ViT-Small backbone (patch size 16, input 224x224) as a
    feature extractor, followed by MC Dropout and two Bayesian linear heads
    that predict per-class logit means and log-variances. The predicted
    variance captures aleatoric uncertainty, while epistemic uncertainty is
    estimated via Monte Carlo dropout at test time.

    Args:
        num_classes: Number of target classes.
        dropout_p: Dropout probability applied to backbone features.
    """

    def __init__(self, num_classes: int = 3, dropout_p: float = 0.2):
        super().__init__()
        self.backbone = timm.create_model("vit_small_patch16_224", pretrained=True)
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Identity()
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc_mu = BayesianLinear(in_features, num_classes)
        self.fc_logvar = BayesianLinear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute predictive mean logits and variance.

        Args:
            x: Input image batch of shape ``(batch_size, 3, 224, 224)``.

        Returns:
            Tuple of ``(pred_mu, pred_var)`` where each tensor has shape
            ``(batch_size, num_classes)``. ``pred_mu`` contains logit means
            and ``pred_var`` contains exponentiated log-variances.
        """
        features = self.backbone(x)
        features = self.dropout(features)
        pred_mu = self.fc_mu(features)
        pred_logvar = self.fc_logvar(features)
        pred_var = torch.exp(pred_logvar)
        return pred_mu, pred_var


if __name__ == "__main__":
    model = BayesianViT(num_classes=3)
    dummy_input = torch.randn(2, 3, 224, 224)
    mu, var = model(dummy_input)
    print(f"Pred Mean shape: {mu.shape}")
    print(f"Pred Var shape: {var.shape}")