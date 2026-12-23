---
license: mit
tags:
  - collider-physics
  - high-energy-physics
  - jet-tagging
  - lorentz-equivariant
  - pytorch
---

# M2v3 · Coupled GLU + smooth pair bias

**Main** in a simulation study by Libor “Burny” Burian, Hypercurious Lab.
[Track 1](https://github.com/BurnyCoder/collider-physics-machine-learning) · [Paper](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/paper.pdf) · [Collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb) · [Interactive results](https://burnycoder.github.io/collider-physics-machine-learning/)

Compare a joint vector–scalar GLU and smooth rest-frame pair bias with two regularized slim baselines.

[Top Tagging Reference Dataset](https://zenodo.org/records/2603256). QCD = 0, hadronic top = 1. Inputs derive from constituent four-momenta. Equivariance refers to the intended joint action on the retained particles and reference vectors. Finite precision, selection and fixed references limit symmetry. At most 128 particles per jet. [Inputs and split definitions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/datasets.md) · [Model details](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/architecture.md)

## Training and limitations

12 blocks, 8 heads, 32 vector and 96 scalar channels, dropout 0.05. 2,327,284 parameters, 2,310,900 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.15 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 100,000 steps. Validate every 5,000 steps on the first 64,000 validation jets. The highest logged validation AUC selected step 100,000. The last saved step is 100,000. The selected checkpoint scored 0.986785 AUC on full validation. Recorded training time 23662.05 s, peak allocation 2.314 GiB.

The selected checkpoint has lower raw NLL and higher AUC than B1 and B2. In the original paired analysis the full-sample intervals for both rejection measures against either control include zero. With more draws the R50 bounds against B2 are positive on both panels. R30 and both rejection comparisons with B1 remain inconclusive. Combined changes, a mid-pass reshuffle absent from both baselines, post hoc selection and one seed limit attribution. These exploratory results concern one selected checkpoint. The original study examined test results during development, found repeated inputs across Top splits and failed a shuffled-label control. No confirmed architectural effect, real-detector sensitivity or generalization to other training seeds follows from these numbers. [Independent review](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-review.md)

## Test results

Of 404,000 test jets, 4,727 match training inputs. “Exclude train” drops those rows. “Filtered” additionally excludes matches to validation and later test copies, leaving 396,909 jets. Matching uses unordered momenta rounded to 0.0001 GeV. Filtering cannot reverse the original training and checkpoint selection.

| Metric | Full | Full 95% CI | Exclude train | Filtered | Filtered 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.942950 | [0.942218, 0.943663] | 0.942916 | 0.942901 | [0.942176, 0.943604] |
| AUC | 0.987298 | [0.987039, 0.987555] | 0.987300 | 0.987294 | [0.987037, 0.987547] |
| NLL | 0.142859 | [0.141330, 0.144408] | 0.142848 | 0.142878 | [0.141363, 0.144436] |
| NLL(T) | 0.141886 | [0.140472, 0.143295] | 0.141874 | 0.141903 | [0.140505, 0.143304] |
| R50 | 573.62 | [516.40, 638.97] | 575.03 | 573.36 | [515.28, 637.89] |
| R30 | 2347.84 | [1941.48, 2969.32] | 2375.42 | 2390.17 | [1983.35, 3052.06] |
| Brier | 0.042175 | — | 0.042180 | 0.042188 | — |
| ECE | 0.007588 | — | 0.007634 | 0.007653 | — |
| T | 1.126825 | — | 1.126825 | 1.127442 | — |
| ECE(T) | 0.001435 | — | 0.001488 | 0.001487 | — |

Accuracy is a fraction. AUC measures ranking. R50 and R30 are inverse background efficiencies at 50% and 30% signal efficiency. Higher values favor these four metrics. Lower negative log likelihood (NLL in nats), Brier loss and binned calibration error (ECE) are better. T is a temperature fitted on validation and refitted on filtered validation for the filtered column. A dash means unavailable. Percentile intervals use 2,000 class-stratified jet resamples with fixed model and temperature. They omit training, selection and calibration uncertainty.

Background mass and raw signal probability have estimated distance correlation 0.66440 ± 0.00253 (block jackknife standard error). The background is QCD jets. [Definitions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/standardized-methods-review.md) · [Scores](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_m2_c3_top_muon_reg_s42.json) · [Replay](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_score_audit.json) · [Experiment](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md)

## Archived examples

These are illustrative predictions with simulation labels, rounded before storage. [Particle inputs and outputs](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c3-top-muon-reg-s42/blob/50ff716245c74afaee910b6bd6b7e32c40c1f047/example_outputs.json)

| Test row | True class | Predicted | P(class 1) | Mass (GeV) | pT (GeV) | Particles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | QCD | 0.00010 | 73.59 | 604.31 | 17 |
| 30 | Top | Top | 0.99977 | 165.97 | 551.76 | 38 |
| 1 | QCD | QCD | 0.00835 | 113.15 | 564.02 | 61 |
| 31 | Top | Top | 0.99858 | 179.94 | 636.02 | 45 |
| 2 | QCD | QCD | 0.00010 | 71.6 | 646.01 | 45 |
| 32 | Top | Top | 0.99927 | 175.64 | 646.02 | 51 |
| 3 | QCD | QCD | 0.34290 | 150.7 | 577.56 | 74 |
| 33 | Top | Top | 0.98128 | 170.22 | 566.76 | 41 |

## Loading verified weights

Follow [setup and dataset preparation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md) in the repository checkout. With the validation cache present, run the following in the project environment. The helper verifies the model digest, loads it on CPU and reports raw probabilities on a validation jet.

```python
from collider_ml.release import validation_example

print(validation_example("M2v3"))
```

[Weights and configuration](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c3-top-muon-reg-s42/tree/50ff716245c74afaee910b6bd6b7e32c40c1f047) · [Loader](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/release.py) · [Checkpoint evidence](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

Run `t1_m2_c3_top_muon_reg_s42` · Weight file SHA-256 `20b68cf45178115562524d52c808ff9cb6572b4438063284f272763925f4c081`
