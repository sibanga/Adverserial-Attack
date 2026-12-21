# Adversarial Attacks on MNIST: FGSM and PGD

A phase-by-phase Jupyter notebook that implements two white-box evasion attacks, **FGSM** (Fast Gradient Sign Method) and **PGD** (Projected Gradient Descent), against a small CNN trained on MNIST. It also evaluates them, studies their parameters, and tests a defense (adversarial training).

The notebook is a rewrite of a tutorial whose FGSM function was left as a `TODO`. It is intended for education and defensive research. Use attacks only on models you own or are authorized to test.

> **Status:** the notebook's code cells were syntax-checked but not executed end to end in the environment where it was written. Run it once top to bottom and check the outputs before relying on any numbers.

## Files

| File | Description |
|---|---|
| `adversarial_attacks_fgsm_pgd.ipynb` | The notebook |
| `README.md` | This file |

## Requirements

- Python 3.9 or newer
- `torch`, `torchvision`, `matplotlib`, `numpy`
- `jupyter` or `jupyterlab` (or use Google Colab)

```bash
pip install torch torchvision matplotlib numpy jupyter
jupyter notebook adversarial_attacks_fgsm_pgd.ipynb
```

MNIST is downloaded automatically to `/files/` on first run (change the path in Phase 2 if that directory is not writable). A GPU is optional; the notebook selects CUDA when available.

## Notebook structure

| Phase | Content |
|---|---|
| 0 | Parameter reference and update rules |
| 1 | Imports, configuration, seeding, device |
| 2 | MNIST loading and visualization |
| 3 | CNN definition, weight initialization, optimizer |
| 4 | Training and testing the clean model |
| 5 | FGSM: `fgsm_perturb` (the original TODO) and `fgsm_attack` |
| 6 | PGD: `pgd_attack` |
| 7 | Visual comparison of original, FGSM and PGD images |
| 8 | Evaluation: robust accuracy and attack success rate across ε |
| 9 | Parameter studies: PGD steps, random start, targeted attack |
| 10 | Defense: PGD adversarial training and re-evaluation |
| 11 | Summary and suggested extensions |

## Attack summary

- **FGSM:** `x_adv = clip(x + ε · sign(∇ₓ J(θ, x, y)))`. One gradient computation.
- **PGD:** start at `x` (optionally plus uniform noise in `[-ε, ε]`); repeat `steps` times: step by `α · sign(gradient)`, project onto the ε-ball around the original `x`, clip to valid pixels.

## Parameters

### Attack parameters

| Parameter | Used by | Meaning | Default in notebook |
|---|---|---|---|
| `epsilon` (ε) | FGSM, PGD | Maximum per-pixel change (L∞ budget), in `[0, 1]` pixel units | 0.25 |
| `alpha` (α) | PGD | Step size per iteration; heuristic `2.5 · ε / steps` | 0.025 |
| `steps` | PGD | Number of iterations | 20 |
| `random_start` | PGD | Start from a random point inside the ε-ball | `True` |
| `targeted` | FGSM, PGD | `True`: labels are target classes and the attack descends the loss toward them | `False` |
| `clip` | FGSM, PGD | Valid pixel range | `(0, 1)` |
| `dLdx` | `fgsm_perturb` | Gradient of the loss with respect to the input | computed |

### Configuration constants (Phase 1)

| Constant | Meaning | Default |
|---|---|---|
| `SEED` | Random seed | 42 |
| `BATCH_TRAIN`, `BATCH_TEST` | Batch sizes | 64, 1000 |
| `LR`, `MOMENTUM` | SGD settings | 0.01, 0.5 |
| `N_EPOCHS` | Epochs for the clean model | 3 |
| `MNIST_MEAN`, `MNIST_STD` | Normalization statistics (applied inside the model) | 0.1307, 0.3081 |
| `EVAL_SAMPLES` | Test images used when evaluating attacks | 2000 |
| `FGSM_EPS`, `PGD_EPS`, `PGD_STEPS`, `PGD_ALPHA`, `PGD_RANDOM_START` | Attack settings used in Phase 7 | see above |
| `EPSILONS` | ε values swept in Phase 8 | 0.0 to 0.30 in steps of 0.05 |
| `RUN_ADV_TRAINING` | Run Phase 10 | `True` |
| `ADV_TRAIN_EPOCHS`, `ADV_TRAIN_EPS`, `ADV_TRAIN_STEPS`, `ADV_TRAIN_ALPHA` | Adversarial-training settings | 3, 0.25, 5, 0.125 |

### Metrics

- **Clean accuracy:** accuracy on unmodified test images.
- **Robust accuracy:** accuracy on attacked images.
- **Attack success rate (ASR):** among images classified correctly before the attack, the fraction misclassified after it.

## Differences from the reference tutorial

- Normalization moved **inside the model**, so ε and clipping are in natural pixel units.
- Adversarial images are **clipped** to the valid pixel range.
- `log_softmax` takes an explicit `dim=1`; `size_average=False` replaced by `reduction='sum'`.
- He initialization also covers convolution layers.
- Attacks are reusable **batch functions**; the original per-example loop is replaced by evaluation helpers.
- Added: PGD, targeted mode, quantitative sweeps, parameter studies, and adversarial training.

## Tips

- **Quick run:** set `RUN_ADV_TRAINING = False`, lower `EVAL_SAMPLES` (for example 500) and `PGD_STEPS` (for example 10). Adversarial training and PGD sweeps are the slowest parts on CPU.
- **Sanity checks:** robust accuracy should fall as ε grows; PGD should be at least as strong as FGSM; the printed maximum perturbation should never exceed ε.
- **Always call `model.eval()`** before attacking, so dropout does not add randomness (the attack functions do this for you).
- **Limits of the defense:** adversarial training protects best against the attack type it was trained with and does not guarantee robustness to others.

## Suggested extensions

1. L2 version of PGD (normalized gradient, L2-ball projection).
2. Transferability: craft examples on one model, test them on another.
3. Other defenses or additional attacks (BIM, Carlini–Wagner) for comparison.
4. Tabular network-flow data with feature constraints (immutable, integer-valued, dependent features).

## References

- I. Goodfellow, J. Shlens, C. Szegedy, "Explaining and harnessing adversarial examples," ICLR 2015 (FGSM).
- A. Kurakin, I. Goodfellow, S. Bengio, "Adversarial examples in the physical world," 2016 (iterative FGSM).
- A. Madry et al., "Towards deep learning models resistant to adversarial attacks," ICLR 2018 (PGD, adversarial training).
- PyTorch FGSM tutorial, https://pytorch.org/tutorials/beginner/fgsm_tutorial.html (basis of the original code).
