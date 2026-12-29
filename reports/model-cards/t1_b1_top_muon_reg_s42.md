---
license: mit
tags:
  - collider-physics
  - high-energy-physics
  - jet-tagging
  - lorentz-equivariant
  - pytorch
---

# B1 (prior) · L-GATr-slim

**Baseline** in a simulation study by Libor “Burny” Burian, Hypercurious Lab.
[Track 1](https://github.com/BurnyCoder/collider-physics-machine-learning) · [Paper](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/paper.pdf) · [Collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb) · [Interactive results](https://burnycoder.github.io/collider-physics-machine-learning/)

Test the upstream slim backbone under the same local optimizer and regularization recipe as M2v3 (ours).

[Top Tagging Reference Dataset](https://zenodo.org/records/2603256). QCD = 0, hadronic top = 1. Inputs derive from constituent four-momenta. Equivariance refers to the intended joint action on the retained particles and reference vectors. Finite precision, selection and fixed references limit symmetry. At most 128 particles per jet. [Inputs and split definitions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/datasets.md) · [Model details](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/architecture.md)

## Training and limitations

12 blocks, 8 heads, 32 vector and 96 scalar channels, dropout 0.05. 2,030,626 parameters, 2,014,210 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.15 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 100,000 steps. Validate every 5,000 steps on the first 64,000 validation jets. The highest logged validation AUC selected step 95,000. The last saved step is 100,000. The selected checkpoint scored 0.986315 AUC on full validation. Recorded training time 15932.77 s, highest logged PyTorch peak allocation 1.681 GiB. The allocation counter excludes reserved but unused memory. [Run record](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_b1_top_muon_reg_s42.json) · [Training logs and checkpoint identifiers](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

This is a recipe-matched baseline. It had fewer parameters and less elapsed training time. Its architecture and preprocessing differ from a reproduction of the published paper's complete pipeline. These exploratory results concern one selected checkpoint. The original study examined test results during development, found repeated inputs across Top splits and failed a shuffled-label control. No confirmed architectural effect, real-detector sensitivity or generalization to other training seeds follows from these numbers. [Independent review](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-review.md)

## Comparison on the same task

[Petitjean et al.](https://arxiv.org/abs/2512.17011) developed L-GATr-slim. Our implementation adds scalar–vector coupling and a rest-frame pair bias in the extended models. B1 (prior) uses the prior backbone. B2 (prior, widened here) widens its scalar channels. The training recipes and fitted weights are local.

Full Top test sample. **Bold means the better observed value.** The arrows tell you which way is better. Differences always subtract the right model from the left. Accuracy differences use percentage points (pp). The final column asks whether a pointwise interval excludes zero. The first range uses 2,000 paired bootstrap resamples within each class. For rejection the second line, where available, uses 100,000 draws on the same panel. Both condition on fixed weights and temperatures. An unresolved comparison can still have a better point estimate. The ECE ranges show resampling spread only. Time is elapsed training time.

| Metric | M2v3 (ours) | B1 (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.295%** | 94.177% | +0.118 pp | [+0.079 pp, +0.160 pp] | M2v3 (ours) |
| AUC ↑ | **0.987298** | 0.986817 | +0.000481 | [+0.000409, +0.000553] | M2v3 (ours) |
| NLL ↓ | **0.142859** | 0.145382 | -0.002523 | [-0.002927, -0.002137] | M2v3 (ours) |
| NLL(T) ↓ | **0.141886** | 0.144473 | -0.002587 | [-0.002941, -0.002238] | M2v3 (ours) |
| R50 ↑ | **573.62** | 537.01 | +36.61 | [-10.47, +81.40]<br>100,000 draws [-8.43, +80.47] | Unresolved<br>Unresolved |
| R30 ↑ | **2347.84** | 2148.02 | +199.82 | [-165.47, +665.65]<br>100,000 draws [-172.83, +672.74] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042175** | 0.042977 | -0.000801 | [-0.000929, -0.000669] | M2v3 (ours) |
| ECE ↓ | 0.007588 | **0.007067** | +0.000521 | [+0.000109, +0.000891] | Descriptive |
| ECE(T) ↓ | 0.001435 | **0.001165** | +0.000269 | [-0.000389, +0.000864] | Descriptive |
| Time ↓ | 6.573 h | **4.426 h** | +2.147 h | — | Descriptive |

The earlier M2v2 (ours, earlier) and later M2v3 (ours) fits both restarted mid-pass. B1 (prior) and B2 (prior, widened here) ran continuously. Equal training budgets need not give the same distribution of row visits. [Training records](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/training-records.md) · [All paired comparisons](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/direct-comparisons.md) · [Stricter exclusions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/top-source-overlap.md)

## Test results

Of 404,000 Top test jets, 4,727 match training inputs. “Exclude train” drops those rows. “Filtered” additionally excludes matches to validation and later test copies, leaving 396,909 jets. Matching uses unordered momenta rounded to 0.0001 GeV. Filtering cannot reverse the original training and checkpoint selection.

| Metric | Full | Full 95% CI | Exclude train | Filtered | Filtered 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.941770 | [0.941052, 0.942495] | 0.941714 | 0.941722 | [0.940984, 0.942460] |
| AUC | 0.986817 | [0.986545, 0.987083] | 0.986823 | 0.986818 | [0.986564, 0.987072] |
| NLL | 0.145382 | [0.143792, 0.146942] | 0.145357 | 0.145385 | [0.143899, 0.146915] |
| NLL(T) | 0.144473 | [0.143044, 0.145884] | 0.144448 | 0.144476 | [0.143107, 0.145875] |
| R50 | 537.01 | [488.90, 597.42] | 537.83 | 537.63 | [485.05, 595.79] |
| R30 | 2148.02 | [1755.77, 2656.76] | 2168.86 | 2180.04 | [1787.24, 2717.59] |
| Brier | 0.042977 | — | 0.042980 | 0.042987 | — |
| ECE | 0.007067 | — | 0.007137 | 0.007123 | — |
| T | 1.120279 | — | 1.120279 | 1.120643 | — |
| ECE(T) | 0.001165 | — | 0.001233 | 0.001227 | — |

The [independent score checks](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/cpu-metrics.md) give half credit for tied signal and background scores and explain the historical M2v2 interval discrepancy.

Accuracy in this table is a fraction. AUC measures ranking. R50 and R30 are inverse background efficiencies at 50% and 30% signal efficiency. Higher values favor these four metrics. Lower negative log likelihood (NLL in nats), Brier loss and binned calibration error (ECE) are better. ECE compares accuracy with predicted-class confidence within bins. Its value depends on the bins and the sample. T is a temperature fitted on validation and refitted on filtered validation for the filtered column. A dash means unavailable. Percentile intervals use 2,000 class-stratified jet resamples with fixed model and temperature. They omit training, selection and calibration uncertainty.

On a random subsample of QCD jets from the full test panel, reconstructed mass and raw signal probability have estimated distance correlation 0.67226 ± 0.00250 (block jackknife standard error). [Block design](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/standardized-methods-review.md#4-physics-diagnostics) · [Probability clipping and histogram counts](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/score-conventions.md) · [Scores](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_b1_top_muon_reg_s42.json) · [Replay](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_score_audit.json) · [Experiment](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/experiments/t1_b1_top_muon_reg_s42/experiment.md)

## Archived examples

These are the lowest row indices within each class of the Top test sample. Class one denotes hadronic top. The selection balances classes by design. Probabilities are rounded and uncalibrated. The example files show a capped list of particle coordinates and transverse momenta. Reconstructing the model input requires the source dataset. [Archived values](https://huggingface.co/BurnyCoder/collider-ml-t1-b1-top-muon-reg-s42/blob/308bff6176b1acc65cdbfee279e0fc8e586afe42/example_outputs.json) · [Selection and formatting](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/training/trainer.py)

| Test row | True class | Predicted | Raw P(class 1) | Mass (GeV) | pT (GeV) | Particles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | QCD | 0.00006 | 73.59 | 604.31 | 17 |
| 30 | Top | Top | 0.99988 | 165.97 | 551.76 | 38 |
| 1 | QCD | QCD | 0.00682 | 113.15 | 564.02 | 61 |
| 31 | Top | Top | 0.99865 | 179.94 | 636.02 | 45 |
| 2 | QCD | QCD | 0.00019 | 71.6 | 646.01 | 45 |
| 32 | Top | Top | 0.99876 | 175.64 | 646.02 | 51 |
| 3 | QCD | QCD | 0.32149 | 150.7 | 577.56 | 74 |
| 33 | Top | Top | 0.98286 | 170.22 | 566.76 | 41 |

## Loading verified weights

The [separate CPU check](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-2026-12-29.md) compares raw validation scores and class decisions for each release. Agreement on a class can coexist with differences in scores. See the [fixed tolerance and sample](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/validation-sample-plan.md).

Follow [setup and dataset preparation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md) in the repository checkout. With the validation cache present, run the following in the project environment. The helper verifies the model digest, loads it on CPU and reports raw probabilities on a validation jet.

```python
from collider_ml.release import validation_example

print(validation_example("B1"))
```

[Weights and configuration](https://huggingface.co/BurnyCoder/collider-ml-t1-b1-top-muon-reg-s42/tree/308bff6176b1acc65cdbfee279e0fc8e586afe42) · [Loader](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/release.py) · [Checkpoint evidence](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

Run `t1_b1_top_muon_reg_s42` · Weight file SHA-256 `70266e0f96193b3cdab387edcb643a7d1dad1cb537a5211219901fa0442231de`
