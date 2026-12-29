---
license: mit
tags:
  - collider-physics
  - high-energy-physics
  - jet-tagging
  - lorentz-equivariant
  - pytorch
---

# C1a (our label control) · Shuffled training labels

**Negative control** in a simulation study by Libor “Burny” Burian, Hypercurious Lab.
[Track 1](https://github.com/BurnyCoder/collider-physics-machine-learning) · [Paper](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/paper.pdf) · [Collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb) · [Interactive results](https://burnycoder.github.io/collider-physics-machine-learning/)

Permute the training targets while keeping validation and test labels intact. Chance associations can remain. Training permutation seed 1337. Do not use this control for tagging.

[Top Tagging Reference Dataset](https://zenodo.org/records/2603256). QCD = 0, hadronic top = 1. Inputs derive from constituent four-momenta. Equivariance refers to the intended joint action on the retained particles and reference vectors. Finite precision, selection and fixed references limit symmetry. At most 128 particles per jet. [Inputs and split definitions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/datasets.md) · [Model details](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/architecture.md)

## Training and limitations

12 blocks, 8 heads, 32 vector and 96 scalar channels, dropout 0. 2,327,284 parameters, 2,310,900 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.01 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 200 updates, cosine schedule planned for 2,000 steps. Validate every 1,000 steps on the first 32,000 validation jets. The highest logged validation AUC selected step 2,000. The last saved step is 2,000. The selected checkpoint scored 0.573368 AUC on full validation. Recorded training time 473.80 s, highest logged PyTorch peak allocation 2.229 GiB. The allocation counter excludes reserved but unused memory. [Run record](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_c1a_top_shuffled_s42.json) · [Training logs and checkpoint identifiers](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

Failed the registered AUC band. Tiny variation in nearly constant probabilities can carry ranking information. Validation-based selection can favor a positive sign. The data do not identify a unique cause or establish freedom from leakage. These exploratory results concern one selected checkpoint. The original study examined test results during development, found repeated inputs across Top splits and failed a shuffled-label control. No confirmed architectural effect, real-detector sensitivity or generalization to other training seeds follows from these numbers. [Independent review](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-review.md)

## Comparison on the same task

[Petitjean et al.](https://arxiv.org/abs/2512.17011) developed L-GATr-slim. Our implementation adds scalar–vector coupling and a rest-frame pair bias in the extended models. B1 (prior) uses the prior backbone. B2 (prior, widened here) widens its scalar channels. The training recipes and fitted weights are local.

C1a (our label control) uses our extended architecture with smooth pair floors, no dropout and shuffled training labels. C1b (our input control) permutes the inputs of M2v2 (ours, earlier) at test time. Neither is an efficacy baseline. The original control criterion concerns the AUC band. [Protocol](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/preregistration.md) · [Control investigation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/validation-controls.md)

| Top test | AUC | In [0.49, 0.51]? | Raw log loss | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| C1a (our label control) | 0.574311 | No | 0.692786 | 54.350% |
| C1b (our input control) | 0.498575 | Yes | 3.192615 | 49.889% |
| M2v2 (ours, earlier) | 0.986742 | — | 0.146988 | 94.197% |

## Test results

Of 404,000 Top test jets, 4,727 match training inputs. “Exclude train” drops those rows. “Filtered” additionally excludes matches to validation and later test copies, leaving 396,909 jets. Matching uses unordered momenta rounded to 0.0001 GeV. Filtering cannot reverse the original training and checkpoint selection.

| Metric | Full | Full 95% CI | Exclude train | Filtered | Filtered 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.543500 | [0.542416, 0.544660] | 0.543543 | 0.543470 | — |
| AUC | 0.574311 | [0.572659, 0.576131] | 0.574352 | 0.574308 | — |
| NLL | 0.692786 | [0.692776, 0.692794] | 0.692785 | 0.692786 | — |
| NLL(T) | 0.687486 | [0.687195, 0.687731] | 0.687476 | 0.687488 | — |
| R50 | 2.48 | [2.47, 2.50] | 2.49 | 2.49 | — |
| R30 | 4.54 | [4.48, 4.59] | 4.53 | 4.53 | — |
| Brier | 0.249819 | — | 0.249819 | 0.249819 | — |
| ECE | 0.042179 | — | 0.042222 | 0.042148 | — |
| T | 0.032590 | — | 0.032590 | 0.032450 | — |
| ECE(T) | 0.004837 | — | 0.004872 | 0.004684 | — |

The [independent score checks](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/cpu-metrics.md) give half credit for tied signal and background scores and explain the historical M2v2 interval discrepancy.

Accuracy in this table is a fraction. AUC measures ranking. R50 and R30 are inverse background efficiencies at 50% and 30% signal efficiency. Higher values favor these four metrics. Lower negative log likelihood (NLL in nats), Brier loss and binned calibration error (ECE) are better. ECE compares accuracy with predicted-class confidence within bins. Its value depends on the bins and the sample. T is a temperature fitted on validation and refitted on filtered validation for the filtered column. A dash means unavailable. Percentile intervals use 500 class-stratified jet resamples with fixed model and temperature. They omit training, selection and calibration uncertainty.

On a random subsample of QCD jets from the full test panel, reconstructed mass and raw signal probability have estimated distance correlation 0.07574 ± 0.00252 (block jackknife standard error). [Block design](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/standardized-methods-review.md#4-physics-diagnostics) · [Probability clipping and histogram counts](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/score-conventions.md) · [Scores](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_c1a_top_shuffled_s42.json) · [Replay](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_score_audit.json) · [Experiment](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/experiments/t1_c1a_top_shuffled_s42/experiment.md)

## Archived examples

These are the lowest row indices within each class of the Top test sample. Class one denotes hadronic top. The selection balances classes by design. Probabilities are rounded and uncalibrated. The example files show a capped list of particle coordinates and transverse momenta. Reconstructing the model input requires the source dataset. [Archived values](https://huggingface.co/BurnyCoder/collider-ml-t1-c1a-top-shuffled-s42/blob/c583a60c0ce4c74ab37a8d12d21ae510fca43e9e/example_outputs.json) · [Selection and formatting](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/training/trainer.py)

| Test row | True class | Predicted | Raw P(class 1) | Mass (GeV) | pT (GeV) | Particles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | Top | 0.50220 | 73.59 | 604.31 | 17 |
| 30 | Top | Top | 0.50493 | 165.97 | 551.76 | 38 |
| 1 | QCD | Top | 0.50139 | 113.15 | 564.02 | 61 |
| 31 | Top | Top | 0.50103 | 179.94 | 636.02 | 45 |
| 2 | QCD | QCD | 0.50000 | 71.6 | 646.01 | 45 |
| 32 | Top | Top | 0.50033 | 175.64 | 646.02 | 51 |
| 3 | QCD | Top | 0.50070 | 150.7 | 577.56 | 74 |
| 33 | Top | Top | 0.50235 | 170.22 | 566.76 | 41 |

## Loading verified weights

The [separate CPU check](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-2026-12-29.md) compares raw validation scores and class decisions for each release. Agreement on a class can coexist with differences in scores. See the [fixed tolerance and sample](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/validation-sample-plan.md).

Follow [setup and dataset preparation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md) in the repository checkout. With the validation cache present, run the following in the project environment. The helper verifies the model digest, loads it on CPU and reports raw probabilities on a validation jet.

```python
from collider_ml.release import validation_example

print(validation_example("C1a"))
```

[Weights and configuration](https://huggingface.co/BurnyCoder/collider-ml-t1-c1a-top-shuffled-s42/tree/c583a60c0ce4c74ab37a8d12d21ae510fca43e9e) · [Loader](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/release.py) · [Checkpoint evidence](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

Run `t1_c1a_top_shuffled_s42` · Weight file SHA-256 `c8572576861cbc679d148297c70c341589fe1c65d67f29c90fa10b101d2564aa`
