---
license: mit
tags:
  - collider-physics
  - high-energy-physics
  - jet-tagging
  - lorentz-equivariant
  - pytorch
---

# M2v2 (ours, earlier) · Coupled GLU + hard pair floor

**Earlier** in a simulation study by Libor “Burny” Burian, Hypercurious Lab.
[Track 1](https://github.com/BurnyCoder/collider-physics-machine-learning) · [Paper](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/paper.pdf) · [Collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb) · [Interactive results](https://burnycoder.github.io/collider-physics-machine-learning/)

Train the joint-normalization and global-token variant chosen from short validation screens, using hard floors on pair features.

[Top Tagging Reference Dataset](https://zenodo.org/records/2603256). QCD = 0, hadronic top = 1. Inputs derive from constituent four-momenta. Equivariance refers to the intended joint action on the retained particles and reference vectors. Finite precision, selection and fixed references limit symmetry. At most 128 particles per jet. [Inputs and split definitions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/datasets.md) · [Model details](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/architecture.md)

## Training and limitations

12 blocks, 8 heads, 32 vector and 96 scalar channels, dropout 0. 2,327,284 parameters, 2,310,900 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.01 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 200,000 steps. Validate every 5,000 steps on the first 64,000 validation jets. The highest logged validation AUC selected step 75,000. The last saved step is 100,000. The selected checkpoint scored 0.986262 AUC on full validation. Recorded training time 22015.42 s, highest logged PyTorch peak allocation 2.246 GiB. The allocation counter excludes reserved but unused memory. [Run record](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_m2_c2_top_muon_s42.json) · [Training logs and checkpoint identifiers](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

The final logged validation loss was higher than earlier values. The stored best checkpoint precedes the last saved state. Interpreting this as proof of memorization, or attributing later gains solely to a pair-feature floor, would require new controls. These exploratory results concern one selected checkpoint. The original study examined test results during development, found repeated inputs across Top splits and failed a shuffled-label control. No confirmed architectural effect, real-detector sensitivity or generalization to other training seeds follows from these numbers. [Independent review](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-review.md)

## Comparison on the same task

[Petitjean et al.](https://arxiv.org/abs/2512.17011) developed L-GATr-slim. Our implementation adds scalar–vector coupling and a rest-frame pair bias in the extended models. B1 (prior) uses the prior backbone. B2 (prior, widened here) widens its scalar channels. The training recipes and fitted weights are local.

Full Top test sample. **Bold means the better observed value.** The arrows tell you which way is better. Differences always subtract the right model from the left. Accuracy differences use percentage points (pp). The final column asks whether a pointwise interval excludes zero. The first range uses 2,000 paired bootstrap resamples within each class. For rejection the second line, where available, uses 100,000 draws on the same panel. Both condition on fixed weights and temperatures. An unresolved comparison can still have a better point estimate. The ECE ranges show resampling spread only. Time is elapsed training time.

| Metric | M2v2 (ours, earlier) | B2 (prior, widened here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.197%** | 94.168% | +0.028 pp | [-0.015 pp, +0.071 pp] | Unresolved |
| AUC ↑ | **0.986742** | 0.986720 | +0.000022 | [-0.000064, +0.000104] | Unresolved |
| NLL ↓ | 0.146988 | **0.145948** | +0.001040 | [+0.000526, +0.001552] | B2 (prior, widened here) |
| NLL(T) ↓ | 0.145119 | **0.144969** | +0.000150 | [-0.000291, +0.000589] | Unresolved |
| R50 ↑ | 487.71 | **531.35** | -43.64 | [-86.36, +1.30]<br>100,000 draws [-86.43, +1.39] | Unresolved<br>Unresolved |
| R30 ↑ | 1999.15 | **2294.48** | -295.33 | [-701.59, +56.61]<br>100,000 draws [-700.63, +58.81] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042995** | 0.043110 | -0.000115 | [-0.000270, +0.000042] | Unresolved |
| ECE ↓ | 0.007747 | **0.007426** | +0.000321 | [-0.000052, +0.000791] | Descriptive |
| ECE(T) ↓ | 0.002549 | **0.001386** | +0.001162 | [+0.000118, +0.001985] | Descriptive |
| Time ↓ | 6.115 h | **4.589 h** | +1.527 h | — | Descriptive |

The earlier M2v2 (ours, earlier) and later M2v3 (ours) fits both restarted mid-pass. B1 (prior) and B2 (prior, widened here) ran continuously. Equal training budgets need not give the same distribution of row visits. [Training records](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/training-records.md) · [All paired comparisons](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/direct-comparisons.md) · [Stricter exclusions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/top-source-overlap.md)

## Test results

Of 404,000 Top test jets, 4,727 match training inputs. “Exclude train” drops those rows. “Filtered” additionally excludes matches to validation and later test copies, leaving 396,909 jets. Matching uses unordered momenta rounded to 0.0001 GeV. Filtering cannot reverse the original training and checkpoint selection.

| Metric | Full | Full 95% CI | Exclude train | Filtered | Filtered 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.941965 | [0.941267, 0.942713] | 0.941902 | 0.941891 | [0.941163, 0.942607] |
| AUC | 0.986742 | [0.986473, 0.987016] | 0.986725 | 0.986719 | [0.986453, 0.986984] |
| NLL | 0.146988 | [0.145371, 0.148643] | 0.147087 | 0.147123 | [0.145525, 0.148747] |
| NLL(T) | 0.145119 | [0.143698, 0.146574] | 0.145200 | 0.145238 | [0.143832, 0.146661] |
| R50 | 487.71 | [445.73, 544.24] | 485.49 | 485.05 | [442.82, 539.09] |
| R30 | 1999.15 | [1655.03, 2462.37] | 1975.59 | 1983.84 | [1653.20, 2449.95] |
| Brier | 0.042995 | — | 0.043027 | 0.043039 | — |
| ECE | 0.007747 | — | 0.007849 | 0.007851 | — |
| T | 1.179313 | — | 1.179313 | 1.180609 | — |
| ECE(T) | 0.002549 | — | 0.002484 | 0.002533 | — |

The [independent score checks](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/cpu-metrics.md) give half credit for tied signal and background scores and explain the historical M2v2 interval discrepancy.

Accuracy in this table is a fraction. AUC measures ranking. R50 and R30 are inverse background efficiencies at 50% and 30% signal efficiency. Higher values favor these four metrics. Lower negative log likelihood (NLL in nats), Brier loss and binned calibration error (ECE) are better. ECE compares accuracy with predicted-class confidence within bins. Its value depends on the bins and the sample. T is a temperature fitted on validation and refitted on filtered validation for the filtered column. A dash means unavailable. Percentile intervals use 2,000 class-stratified jet resamples with fixed model and temperature. They omit training, selection and calibration uncertainty.

On a random subsample of QCD jets from the full test panel, reconstructed mass and raw signal probability have estimated distance correlation 0.66923 ± 0.00264 (block jackknife standard error). [Block design](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/standardized-methods-review.md#4-physics-diagnostics) · [Probability clipping and histogram counts](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/score-conventions.md) · [Scores](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_m2_c2_top_muon_s42.json) · [Replay](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_score_audit.json) · [Experiment](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/experiments/t1_m2_c2_top_muon_s42/experiment.md)

## Archived examples

These are the lowest row indices within each class of the Top test sample. Class one denotes hadronic top. The selection balances classes by design. Probabilities are rounded and uncalibrated. The example files show a capped list of particle coordinates and transverse momenta. Reconstructing the model input requires the source dataset. [Archived values](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c2-top-muon-s42/blob/8c0e563245f4757484773d0bf89c790bd84458be/example_outputs.json) · [Selection and formatting](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/training/trainer.py)

| Test row | True class | Predicted | Raw P(class 1) | Mass (GeV) | pT (GeV) | Particles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | QCD | 0.00009 | 73.59 | 604.31 | 17 |
| 30 | Top | Top | 1.00000 | 165.97 | 551.76 | 38 |
| 1 | QCD | QCD | 0.00683 | 113.15 | 564.02 | 61 |
| 31 | Top | Top | 0.99973 | 179.94 | 636.02 | 45 |
| 2 | QCD | QCD | 0.00018 | 71.6 | 646.01 | 45 |
| 32 | Top | Top | 0.99955 | 175.64 | 646.02 | 51 |
| 3 | QCD | QCD | 0.29308 | 150.7 | 577.56 | 74 |
| 33 | Top | Top | 0.99957 | 170.22 | 566.76 | 41 |

## Loading verified weights

The [separate CPU check](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-2026-12-29.md) compares raw validation scores and class decisions for each release. Agreement on a class can coexist with differences in scores. See the [fixed tolerance and sample](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/validation-sample-plan.md).

Follow [setup and dataset preparation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md) in the repository checkout. With the validation cache present, run the following in the project environment. The helper verifies the model digest, loads it on CPU and reports raw probabilities on a validation jet.

```python
from collider_ml.release import validation_example

print(validation_example("M2v2"))
```

[Weights and configuration](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c2-top-muon-s42/tree/8c0e563245f4757484773d0bf89c790bd84458be) · [Loader](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/release.py) · [Checkpoint evidence](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

Run `t1_m2_c2_top_muon_s42` · Weight file SHA-256 `1fe7dc76c02973e30a4e309694576412207f10225904c98b5b3937630a1168e7`
