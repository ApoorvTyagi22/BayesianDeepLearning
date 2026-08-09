"""Monte Carlo Dropout inference for predictive uncertainty estimation.

Implements MC Dropout (Gal & Ghahramani, 2016) over the Bayesian ViT to
decompose total predictive uncertainty into aleatoric and epistemic
components at test time.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _enable_dropout(model: nn.Module) -> None:
    """Set all Dropout layers to training mode while keeping the rest in eval.

    This allows stochastic forward passes for Monte Carlo sampling without
    affecting batch normalization or other eval-mode behaviors.

    Args:
        model: The neural network module.
    """
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@torch.no_grad()
def mc_dropout_inference(
    model: nn.Module, x: torch.Tensor, T: int = 50
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perform T stochastic forward passes and decompose uncertainty.

    Epistemic uncertainty is estimated as the variance of softmax predictions
    across forward passes. Aleatoric uncertainty is the mean predicted
    variance (learned heteroscedastic noise).

    Args:
        model: Trained BayesianViT model.
        x: Input image batch of shape ``(batch_size, 3, 224, 224)``.
        T: Number of Monte Carlo forward passes.

    Returns:
        Tuple of four tensors, each of shape ``(batch_size, num_classes)``:
            - ``pred_mean``: Mean softmax probabilities.
            - ``aleatoric_uncertainty``: Mean predicted variance across passes.
            - ``epistemic_uncertainty``: Variance of softmax predictions.
            - ``total_uncertainty``: Sum of aleatoric and epistemic components.
    """
    model.eval()
    _enable_dropout(model)

    preds_mu = []
    preds_var = []
    for _ in range(T):
        mu, var = model(x)
        # Fail loudly on non-finite outputs instead of masking them.
        # (A previous version replaced NaNs with 0.0 here, which silently
        # turned a diverged model into uniform predictions with zero
        # epistemic variance.)
        if not torch.isfinite(mu).all() or not torch.isfinite(var).all():
            raise FloatingPointError(
                "Model produced non-finite logits/variances. The model has "
                "diverged or collapsed - inspect training before evaluating."
            )
        var = var.clamp(min=1e-8)
        preds_mu.append(mu.unsqueeze(0))
        preds_var.append(var.unsqueeze(0))

    preds_mu = torch.cat(preds_mu, dim=0)
    preds_var = torch.cat(preds_var, dim=0)

    preds_softmax = torch.softmax(preds_mu, dim=-1)
    pred_mean = preds_softmax.mean(dim=0)
    aleatoric_uncertainty = preds_var.mean(dim=0)
    epistemic_uncertainty = preds_softmax.var(dim=0)
    total_uncertainty = aleatoric_uncertainty + epistemic_uncertainty

    return pred_mean, aleatoric_uncertainty, epistemic_uncertainty, total_uncertainty


if __name__ == "__main__":
    from model import BayesianViT

    model = BayesianViT(num_classes=3)
    dummy_input = torch.randn(2, 3, 224, 224)
    pred_mean, aleatoric, epistemic, total = mc_dropout_inference(
        model, dummy_input, T=10
    )
    print(f"Pred Mean shape: {pred_mean.shape}, values: {pred_mean[0]}")
    print(f"Aleatoric Var shape: {aleatoric.shape}, mean: {aleatoric.mean().item():.6f}")
    print(f"Epistemic Var shape: {epistemic.shape}, mean: {epistemic.mean().item():.6f}")
    print(f"Total Uncertainty shape: {total.shape}")