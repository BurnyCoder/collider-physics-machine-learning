---
license: mit
tags:
  - collider-physics
  - high-energy-physics
  - jet-tagging
  - lorentz-equivariant
  - pytorch
---

# M4a (ours) · QG with particle ID

**Separate task** in a simulation study by Libor “Burny” Burian, Hypercurious Lab.
[Track 1](https://github.com/BurnyCoder/collider-physics-machine-learning) · [Paper](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/paper.pdf) · [Collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb) · [Interactive results](https://burnycoder.github.io/collider-physics-machine-learning/)

Apply the M2v3 (ours) recipe to a distinct classification task by training new weights with particle identities and charge.

[Pythia light-flavor jets](https://zenodo.org/records/3164691) on a local file split. Gluon = 0, Quark = 1. Inputs include approximate massless four-momenta, coarse particle identities and charge. Equivariance refers to the intended joint action on the retained particles and reference vectors. Finite precision, selection and fixed references limit symmetry. The filtered analysis reoptimizes temperature on the same validation rows. This can slightly change calibrated scores even though no jet was removed. The generator comparison keeps the original Pythia temperatures fixed. R50 and R30 use each sample’s ROC curve. The separate cut-transfer analysis applies unchanged Pythia validation thresholds to both simulations. [Thresholds and pass counts](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/qg-comparison.md). At most 128 particles per jet. [Inputs and split definitions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/datasets.md) · [Model details](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/architecture.md)

## Training and limitations

12 blocks, 8 heads, 32 vector and 96 scalar channels, dropout 0.05. 2,327,860 parameters, 2,311,476 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.15 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 100,000 steps. Validate every 5,000 steps on the first 64,000 validation jets. The highest logged validation AUC selected step 90,000. The last saved step is 100,000. The selected checkpoint scored 0.913598 AUC on full validation. Recorded training time 21205.19 s, highest logged PyTorch peak allocation 2.296 GiB. The allocation counter excludes reserved but unused memory. [Run record](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_m4a_qg_exp_muon_reg_s42.json) · [Training logs and checkpoint identifiers](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

The model separates simulated light quark and gluon jets on the local file split. B5a (prior, paused) stopped before its final test evaluation. Cross-paper differences and a separate training run do not measure transfer or an architectural gain. These exploratory results concern one selected checkpoint. The original study examined test results during development, found repeated inputs across Top splits and failed a shuffled-label control. No confirmed architectural effect, real-detector sensitivity or generalization to other training seeds follows from these numbers. [Independent review](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-review.md)

## Comparison on the same task

[Petitjean et al.](https://arxiv.org/abs/2512.17011) developed L-GATr-slim. Our implementation adds scalar–vector coupling and a rest-frame pair bias in the extended models. B1 (prior) uses the prior backbone. B2 (prior, widened here) widens its scalar channels. The training recipes and fitted weights are local.

The fresh L-GATr-slim baseline uses the same particle identity inputs as M4a (ours). The earlier paused B5a (prior, paused) fit has no test score. [Protocol and release stages](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/qg-comparison.md)

**Bold** marks the better point estimate. Each difference subtracts the right model from the left. Intervals use 2,000 paired class-stratified bootstrap draws per simulation at fixed temperatures. Accuracy differences are percentage points. ECE spread is descriptive. Raw log loss is the primary comparison.

### Pythia test jets

| Metric | M4a (ours) | L-GATr-slim (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | 84.301% | **84.309%** | -0.008 pp | [-0.076 pp, +0.058 pp] | Unresolved |
| AUC ↑ | 0.914528 | **0.914699** | -0.000171 | [-0.000372, +0.000013] | Unresolved |
| NLL ↓ | 0.370976 | **0.370019** | +0.000957 | [+0.000538, +0.001411] | L-GATr-slim (prior) |
| NLL(T) ↓ | 0.370205 | **0.369864** | +0.000341 | [-0.000046, +0.000752] | Unresolved |
| R50 ↑ | 41.88 | **42.00** | -0.12 | [-0.96, +0.71] | Unresolved |
| R30 ↑ | 105.15 | **109.29** | -4.14 | [-7.72, -0.56] | L-GATr-slim (prior) |
| Brier ↓ | 0.114686 | **0.114503** | +0.000182 | [+0.000020, +0.000351] | L-GATr-slim (prior) |
| ECE ↓ | 0.011986 | **0.006288** | +0.005698 | [+0.004773, +0.006229] | Descriptive |
| ECE(T) ↓ | 0.003101 | **0.002675** | +0.000427 | [-0.001022, +0.001501] | Descriptive |

### Herwig test jets with frozen weights

| Metric | M4a (ours) | L-GATr-slim (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **71.376%** | 71.310% | +0.066 pp | [-0.019 pp, +0.145 pp] | Unresolved |
| AUC ↑ | 0.809190 | **0.809370** | -0.000181 | [-0.000499, +0.000122] | Unresolved |
| NLL ↓ | 0.610429 | **0.603566** | +0.006863 | [+0.006260, +0.007466] | L-GATr-slim (prior) |
| NLL(T) ↓ | **0.596302** | 0.596615 | -0.000314 | [-0.000882, +0.000255] | Unresolved |
| R50 ↑ | 12.92 | **12.93** | -0.01 | [-0.18, +0.13] | Unresolved |
| R30 ↑ | 39.11 | **39.79** | -0.68 | [-1.62, +0.16] | Unresolved |
| Brier ↓ | 0.200418 | **0.199314** | +0.001105 | [+0.000897, +0.001321] | L-GATr-slim (prior) |
| ECE ↓ | 0.102902 | **0.098744** | +0.004158 | [+0.003560, +0.005187] | Descriptive |
| ECE(T) ↓ | **0.091409** | 0.092838 | -0.001429 | [-0.002046, -0.000424] | Descriptive |

## Test results

Of 200,000 Pythia test jets, 0 match training inputs. “Exclude train” drops those rows. “Filtered” additionally excludes matches to validation and later test copies, leaving 200,000 jets. Matching uses unordered momenta rounded to 0.0001 GeV. Filtering cannot reverse the original training and checkpoint selection.

| Metric | Full | Full 95% CI | Exclude train | Filtered | Filtered 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.843015 | [0.841535, 0.844605] | 0.843015 | 0.843015 | — |
| AUC | 0.914528 | [0.913312, 0.915744] | 0.914528 | 0.914528 | — |
| NLL | 0.370976 | [0.368205, 0.373683] | 0.370976 | 0.370976 | — |
| NLL(T) | 0.370205 | [0.367623, 0.372725] | 0.370205 | 0.370205 | — |
| R50 | 41.88 | [40.19, 43.80] | 41.88 | 41.88 | — |
| R30 | 105.15 | [98.23, 112.24] | 105.15 | 105.15 | — |
| Brier | 0.114686 | — | 0.114686 | 0.114686 | — |
| ECE | 0.011986 | — | 0.011986 | 0.011986 | — |
| T | 1.078389 | — | 1.078389 | 1.078433 | — |
| ECE(T) | 0.003101 | — | 0.003101 | 0.003096 | — |

The [independent score checks](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/cpu-metrics.md) give half credit for tied signal and background scores and explain the historical M2v2 interval discrepancy.

Accuracy in this table is a fraction. AUC measures ranking. R50 and R30 are inverse background efficiencies at 50% and 30% signal efficiency. Higher values favor these four metrics. Lower negative log likelihood (NLL in nats), Brier loss and binned calibration error (ECE) are better. ECE compares accuracy with predicted-class confidence within bins. Its value depends on the bins and the sample. T is a temperature fitted on validation and refitted on filtered validation for the filtered column. A dash means unavailable. Percentile intervals use 2,000 class-stratified jet resamples with fixed model and temperature. They omit training, selection and calibration uncertainty.

On a random subsample of Pythia gluon jets from the full test panel, reconstructed mass and raw signal probability have estimated distance correlation 0.20520 ± 0.00345 (block jackknife standard error). [Block design](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/standardized-methods-review.md#4-physics-diagnostics) · [Probability clipping and histogram counts](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/score-conventions.md) · [Scores](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_m4a_qg_exp_muon_reg_s42.json) · [Replay](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_score_audit.json) · [Experiment](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/experiments/t1_m4a_qg_exp_muon_reg_s42/experiment.md)

## Archived examples

These are the lowest row indices within each class of the Pythia test sample. Class one denotes quark. The selection balances classes by design. Probabilities are rounded and uncalibrated. The example files show a capped list of particle coordinates and transverse momenta. Reconstructing the model input requires the source dataset. [Archived values](https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42/blob/bb44f756683371bc8a7bd8c8006e7dfe4fba1bd8/example_outputs.json) · [Selection and formatting](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/training/trainer.py)

| Test row | True class | Predicted | Raw P(class 1) | Mass (GeV) | pT (GeV) | Particles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Gluon | Gluon | 0.11155 | 81.79 | 517.52 | 79 |
| 1 | Quark | Quark | 0.75301 | 56.47 | 514.93 | 41 |
| 3 | Gluon | Quark | 0.53989 | 53.85 | 513.99 | 56 |
| 2 | Quark | Quark | 0.97804 | 9.82 | 539.95 | 19 |
| 5 | Gluon | Gluon | 0.03445 | 51.11 | 530.98 | 59 |
| 4 | Quark | Quark | 0.92498 | 26.82 | 507.92 | 37 |
| 7 | Gluon | Gluon | 0.04815 | 59.7 | 515.24 | 80 |
| 6 | Quark | Gluon | 0.05818 | 87.68 | 535.53 | 31 |

## Loading verified weights

The [separate CPU check](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-2026-12-29.md) compares raw validation scores and class decisions for each release. Agreement on a class can coexist with differences in scores. See the [fixed tolerance and sample](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/validation-sample-plan.md).

Follow [setup and dataset preparation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md) in the repository checkout. With the validation cache present, run the following in the project environment. The helper verifies the model digest, loads it on CPU and reports raw probabilities on a validation jet.

```python
from collider_ml.release import validation_example

print(validation_example("M4a"))
```

[Weights and configuration](https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42/tree/bb44f756683371bc8a7bd8c8006e7dfe4fba1bd8) · [Loader](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/release.py) · [Checkpoint evidence](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

Run `t1_m4a_qg_exp_muon_reg_s42` · Weight file SHA-256 `6fb9d05daa83aa96220dbb4f7579cfd83b3cf34a2bd452e515f85286cd61a5b0`
