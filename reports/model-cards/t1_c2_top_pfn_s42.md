---
license: mit
tags:
  - collider-physics
  - high-energy-physics
  - jet-tagging
  - pytorch
---

# C2 (prior, adapted here) · Local PFN

**Baseline** in a simulation study by Libor “Burny” Burian, Hypercurious Lab.
[Track 1](https://github.com/BurnyCoder/collider-physics-machine-learning) · [Paper](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/paper.pdf) · [Collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb) · [Interactive results](https://burnycoder.github.io/collider-physics-machine-learning/)

Provide a fast set-based comparison using a per-particle network, masked sum and jet-level network on detector features.

[Top Tagging Reference Dataset](https://zenodo.org/records/2603256). QCD = 0, hadronic top = 1. Inputs derive from constituent four-momenta. At most 128 particles per jet. [Inputs and split definitions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/datasets.md) · [Model details](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/architecture.md)

## Training and limitations

Per-particle widths [100, 100, 128] and readout widths [100, 100, 100]. 57,130 parameters, 57,130 trainable. FP32 cross-entropy training with seed 42, AdamW at 0.001, decay 0.0001. Microbatch 256 × 1 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 30,000 steps. Validate every 3,000 steps on the first 102,400 validation jets. The highest logged validation AUC selected step 30,000. The last saved step is 30,000. The selected checkpoint scored 0.970768 AUC on full validation. Recorded training time 695.44 s, highest logged PyTorch peak allocation 0.099 GiB. The allocation counter excludes reserved but unused memory. [Run record](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_c2_top_pfn_s42.json) · [Training logs and checkpoint identifiers](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

This local implementation had lower test accuracy and AUC and higher log loss than B1 (prior) and B2 (prior, widened here). Architecture size, data representation, optimizer and update budget all differ. This is neither a lower bound nor an exact reproduction of the published PFN. These exploratory results concern one selected checkpoint. The original study examined test results during development, found repeated inputs across Top splits and failed a shuffled-label control. No confirmed architectural effect, real-detector sensitivity or generalization to other training seeds follows from these numbers. [Independent review](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-review.md)

## Comparison on the same task

[Petitjean et al.](https://arxiv.org/abs/2512.17011) developed L-GATr-slim. Our implementation adds scalar–vector coupling and a rest-frame pair bias in the extended models. B1 (prior) uses the prior backbone. B2 (prior, widened here) widens its scalar channels. The training recipes and fitted weights are local.

The PFN here adapts the particle flow network of [Komiske, Metodiev and Thaler](https://arxiv.org/abs/1810.05165).

Full Top test sample. **Bold means the better observed value.** The arrows tell you which way is better. Differences always subtract the right model from the left. Accuracy differences use percentage points (pp). The final column asks whether a pointwise interval excludes zero. The first range uses 2,000 paired bootstrap resamples within each class. For rejection the second line, where available, uses 100,000 draws on the same panel. Both condition on fixed weights and temperatures. An unresolved comparison can still have a better point estimate. The ECE ranges show resampling spread only. Time is elapsed training time.

| Metric | M2v3 (ours) | C2 (prior, adapted here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.295%** | 91.698% | +2.597 pp | [+2.526 pp, +2.672 pp] | M2v3 (ours) |
| AUC ↑ | **0.987298** | 0.971725 | +0.015573 | [+0.015255, +0.015904] | M2v3 (ours) |
| NLL ↓ | **0.142859** | 0.204104 | -0.061244 | [-0.062341, -0.060123] | M2v3 (ours) |
| NLL(T) ↓ | **0.141886** | 0.204073 | -0.062187 | [-0.063213, -0.061135] | M2v3 (ours) |
| R50 ↑ | **573.62** | 94.80 | +478.82 | [+421.60, +543.73] | M2v3 (ours) |
| R30 ↑ | **2347.84** | 302.72 | +2045.12 | [+1640.82, +2671.96] | M2v3 (ours) |
| Brier ↓ | **0.042175** | 0.061356 | -0.019180 | [-0.019527, -0.018816] | M2v3 (ours) |
| ECE ↓ | 0.007588 | **0.001463** | +0.006125 | [+0.005205, +0.006512] | Descriptive |
| ECE(T) ↓ | 0.001435 | **0.001336** | +0.000099 | [-0.000828, +0.000887] | Descriptive |
| Time ↓ | 6.573 h | **0.193 h** | +6.380 h | — | Descriptive |

The earlier M2v2 (ours, earlier) and later M2v3 (ours) fits both restarted mid-pass. B1 (prior) and B2 (prior, widened here) ran continuously. Equal training budgets need not give the same distribution of row visits. [Training records](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/training-records.md) · [All paired comparisons](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/direct-comparisons.md) · [Stricter exclusions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/top-source-overlap.md)

## Test results

Of 404,000 Top test jets, 4,727 match training inputs. “Exclude train” drops those rows. “Filtered” additionally excludes matches to validation and later test copies, leaving 396,909 jets. Matching uses unordered momenta rounded to 0.0001 GeV. Filtering cannot reverse the original training and checkpoint selection.

| Metric | Full | Full 95% CI | Exclude train | Filtered | Filtered 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.916978 | [0.916126, 0.917819] | 0.916979 | 0.916951 | — |
| AUC | 0.971725 | [0.971265, 0.972182] | 0.971725 | 0.971697 | — |
| NLL | 0.204104 | [0.202506, 0.205789] | 0.204081 | 0.204172 | — |
| NLL(T) | 0.204073 | [0.202504, 0.205724] | 0.204051 | 0.204140 | — |
| R50 | 94.80 | [90.83, 99.12] | 94.61 | 94.51 | — |
| R30 | 302.72 | [280.83, 327.78] | 301.87 | 301.50 | — |
| Brier | 0.061356 | — | 0.061343 | 0.061376 | — |
| ECE | 0.001463 | — | 0.001421 | 0.001437 | — |
| T | 1.029018 | — | 1.029018 | 1.028477 | — |
| ECE(T) | 0.001336 | — | 0.001371 | 0.001306 | — |

The [independent score checks](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/cpu-metrics.md) give half credit for tied signal and background scores and explain the historical M2v2 interval discrepancy.

Accuracy in this table is a fraction. AUC measures ranking. R50 and R30 are inverse background efficiencies at 50% and 30% signal efficiency. Higher values favor these four metrics. Lower negative log likelihood (NLL in nats), Brier loss and binned calibration error (ECE) are better. ECE compares accuracy with predicted-class confidence within bins. Its value depends on the bins and the sample. T is a temperature fitted on validation and refitted on filtered validation for the filtered column. A dash means unavailable. Percentile intervals use 2,000 class-stratified jet resamples with fixed model and temperature. They omit training, selection and calibration uncertainty.

On a random subsample of QCD jets from the full test panel, reconstructed mass and raw signal probability have estimated distance correlation 0.79754 ± 0.00177 (block jackknife standard error). [Block design](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/standardized-methods-review.md#4-physics-diagnostics) · [Probability clipping and histogram counts](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/score-conventions.md) · [Scores](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_c2_top_pfn_s42.json) · [Replay](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_score_audit.json) · [Experiment](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/experiments/t1_c2_top_pfn_s42/experiment.md)

## Archived examples

These are the lowest row indices within each class of the Top test sample. Class one denotes hadronic top. The selection balances classes by design. Probabilities are rounded and uncalibrated. The example files show a capped list of particle coordinates and transverse momenta. Reconstructing the model input requires the source dataset. [Archived values](https://huggingface.co/BurnyCoder/collider-ml-t1-c2-top-pfn-s42/blob/cb707907d1e31e4cc036a5a3d4e39721d23a2ea5/example_outputs.json) · [Selection and formatting](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/training/trainer.py)

| Test row | True class | Predicted | Raw P(class 1) | Mass (GeV) | pT (GeV) | Particles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | QCD | 0.00020 | 73.59 | 604.31 | 17 |
| 30 | Top | Top | 0.99055 | 165.97 | 551.76 | 38 |
| 1 | QCD | QCD | 0.00931 | 113.15 | 564.02 | 61 |
| 31 | Top | Top | 0.98560 | 179.94 | 636.02 | 45 |
| 2 | QCD | QCD | 0.00003 | 71.6 | 646.01 | 45 |
| 32 | Top | Top | 0.99734 | 175.64 | 646.02 | 51 |
| 3 | QCD | QCD | 0.33353 | 150.7 | 577.56 | 74 |
| 33 | Top | Top | 0.99753 | 170.22 | 566.76 | 41 |

## Loading verified weights

The [separate CPU check](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-2026-12-29.md) compares raw validation scores and class decisions for each release. Agreement on a class can coexist with differences in scores. See the [fixed tolerance and sample](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/validation-sample-plan.md).

Follow [setup and dataset preparation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md) in the repository checkout. With the validation cache present, run the following in the project environment. The helper verifies the model digest, loads it on CPU and reports raw probabilities on a validation jet.

```python
from collider_ml.release import validation_example

print(validation_example("C2"))
```

[Weights and configuration](https://huggingface.co/BurnyCoder/collider-ml-t1-c2-top-pfn-s42/tree/cb707907d1e31e4cc036a5a3d4e39721d23a2ea5) · [Loader](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/release.py) · [Checkpoint evidence](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

Run `t1_c2_top_pfn_s42` · Weight file SHA-256 `e2935d2d36517e491489d849f5c24691c1a15003675ec5dff46fffb1068ef85b`
