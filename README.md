# Uncertainty-Aware Medical Diagnostics with an MC-Dropout Vision Transformer

Uncertainty-aware classification of retinal OCT scans for Age-Related Macular
Degeneration (AMD) staging. The model decomposes predictive uncertainty into
**aleatoric** (data noise — e.g. poor scan quality) and **epistemic** (model
ignorance — e.g. out-of-distribution inputs) components, so that uncertain
cases can be routed to a human specialist instead of receiving a confidently
wrong automated diagnosis.

Write-up: [apoorvtyagi.com/projects/bayesian-deep-learning](https://apoorvtyagi.com/projects/bayesian-deep-learning)

## Method

- **Backbone**: `vit_small_patch16_224` (timm, ImageNet-pretrained), fine-tuned.
- **Aleatoric uncertainty**: heteroscedastic head predicting per-class logit
  means and log-variances, trained with the Monte-Carlo expected cross-entropy
  of Kendall & Gal (2017) via the reparameterization trick.
- **Epistemic uncertainty**: MC Dropout (Gal & Ghahramani, 2016) — dropout is
  re-enabled at inference and the variance of softmax outputs across T
  stochastic passes estimates model uncertainty. Dropout training approximates
  variational inference over network weights, which is what earns the
  "Bayesian" in the model name.
- **Evaluation regimes**: clean test set, corrupted test set (rotation +
  Gaussian noise → aleatoric should rise), and CIFAR-10 natural images as OOD
  (epistemic should rise). Metrics: per-class recall, ECE / reliability
  diagram, and OOD-detection AUROC using epistemic uncertainty as the score.

## Data

[Kermany et al. OCT2017](https://www.kaggle.com/datasets/paultimothymooney/kermany2018)
(~84k scans), mapped to a 3-class AMD staging problem:

| Kermany class | This project | Rationale |
|---|---|---|
| NORMAL | `normal` | healthy retina |
| DRUSEN | `early_amd` | drusen deposits are the hallmark of early AMD |
| CNV | `late_amd` | choroidal neovascularisation = wet/late AMD |
| DME | *(excluded)* | diabetic pathology, not an AMD stage |

Requires Kaggle credentials (`~/.kaggle/kaggle.json`). The archive is ~10.8 GB
and is cached under `~/.cache/kagglehub/`. Without credentials the pipeline
falls back to a small synthetic dataset **for smoke-testing only** — results on
synthetic data are not meaningful.

Requires Python 3.9+ (`from __future__ import annotations` is used so the
union type hints work on 3.9).

## Quick start

```bash
pip install -r requirements.txt
python train.py        # fine-tune (defaults: 5 epochs, 4000 imgs/class cap)
python evaluate.py     # full evaluation: metrics, calibration, OOD AUROC
```

Training logs per-class recall each epoch and warns on zero-recall classes
(mode-collapse detection). Best weights by validation accuracy are saved to
`bayesian_vit.pth`.

## Lessons from a failed first version

An earlier version of this project silently trained on synthetic fallback
data (a placeholder Kaggle slug could never resolve) and collapsed to
predicting a single class, while `nan_to_num` in the inference path masked
NaN logits as uniform predictions with exactly zero epistemic variance.
Three fixes worth knowing about:

1. **Regularise in the optimizer, not the loss.** Summing the L2 norm of all
   parameters (including the pretrained backbone) into the loss drives the
   backbone toward zero. AdamW weight decay is the correct surrogate for the
   KL-to-prior term.
2. **Never `nan_to_num` model outputs at inference.** It converts a diverged
   model into a quietly "calibrated-looking" uniform predictor. Fail loudly.
3. **Monitor per-class recall, not just loss/accuracy.** With class
   imbalance, a collapsed model can look plausible on aggregate metrics.
