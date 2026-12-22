---
license: mit
tags:
  - collider-physics
  - high-energy-physics
  - jet-tagging
  - lorentz-equivariant
  - pytorch
---

# B2 · Wider L-GATr-slim

**Baseline** in a simulation study by Libor “Burny” Burian, Hypercurious Lab.
[Track 1](https://github.com/BurnyCoder/collider-physics-machine-learning) · [Paper](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/paper.pdf) · [Collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb) · [Interactive results](https://burnycoder.github.io/collider-physics-machine-learning/)

Increase hidden scalar width to approximate the total parameter count of the coupled model. Keep the optimizer recipe, training horizon and input features fixed.

[Top Tagging Reference Dataset](https://zenodo.org/records/2603256). QCD = 0, hadronic top = 1. Inputs derive from constituent four-momenta. Equivariance refers to the intended joint action on the retained particles and reference vectors. Finite precision, selection and fixed references limit symmetry. At most 128 particles per jet. [Inputs and split definitions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/datasets.md) · [Model details](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/architecture.md)

## Training and limitations

12 blocks, 8 heads, 32 vector and 104 scalar channels, dropout 0.05. 2,339,042 parameters, 2,322,626 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.15 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 100,000 steps. Validate every 5,000 steps on the first 64,000 validation jets. The highest logged validation AUC selected step 100,000. The last saved step is 100,000. The selected checkpoint scored 0.986193 AUC on full validation. Recorded training time 16519.68 s, peak allocation 1.733 GiB.

Additional width did not match the observed AUC of M2v3 here. Similar parameter count leaves representation, optimization geometry, throughput and tuning effort unmatched. This does not exclude capacity as a general explanation. These exploratory results concern one selected checkpoint. The original study examined test results during development, found repeated inputs across Top splits and failed a shuffled-label control. No confirmed architectural effect, real-detector sensitivity or generalization to other training seeds follows from these numbers. [Independent review](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-review.md)

## Test results

Of 404,000 test jets, 4,727 match training inputs. “Exclude train” drops those rows. “Filtered” additionally excludes matches to validation and later test copies, leaving 396,909 jets. Matching uses unordered momenta rounded to 0.0001 GeV. Filtering cannot reverse the original training and checkpoint selection.

| Metric | Full | Full 95% CI | Exclude train | Filtered | Filtered 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.941683 | [0.940938, 0.942391] | 0.941646 | 0.941659 | [0.940964, 0.942395] |
| AUC | 0.986720 | [0.986447, 0.986980] | 0.986729 | 0.986724 | [0.986470, 0.986986] |
| NLL | 0.145948 | [0.144396, 0.147519] | 0.145908 | 0.145928 | [0.144379, 0.147481] |
| NLL(T) | 0.144969 | [0.143554, 0.146402] | 0.144930 | 0.144951 | [0.143557, 0.146352] |
| R50 | 531.35 | [480.72, 588.67] | 533.52 | 531.86 | [482.66, 586.98] |
| R30 | 2294.48 | [1887.05, 2843.86] | 2320.17 | 2306.79 | [1889.37, 2917.41] |
| Brier | 0.043110 | — | 0.043111 | 0.043116 | — |
| ECE | 0.007426 | — | 0.007454 | 0.007451 | — |
| T | 1.124638 | — | 1.124638 | 1.124979 | — |
| ECE(T) | 0.001386 | — | 0.001416 | 0.001454 | — |

Accuracy is a fraction. AUC measures ranking. R50 and R30 are inverse background efficiencies at 50% and 30% signal efficiency. Higher values favor these four metrics. Lower negative log likelihood (NLL in nats), Brier loss and binned calibration error (ECE) are better. T is a temperature fitted on validation and refitted on filtered validation for the filtered column. A dash means unavailable. Percentile intervals use 2,000 class-stratified jet resamples with fixed model and temperature. They omit training, selection and calibration uncertainty.

Background mass and raw signal probability have estimated distance correlation 0.67568 ± 0.00258 (block jackknife standard error). The background is QCD jets. [Definitions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/standardized-methods-review.md) · [Scores](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/t1_b2_c2_matched_muon_reg_s42.json) · [Replay](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_score_audit.json) · [Experiment](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/experiments/t1_b2_c2_matched_muon_reg_s42/experiment.md)

## Archived examples

These are illustrative predictions with simulation labels, rounded before storage. [Particle inputs and outputs](https://huggingface.co/BurnyCoder/collider-ml-t1-b2-c2-matched-muon-reg-s42/blob/3810de194d132b58a37f799d64377641f49beaf6/example_outputs.json)

| Test row | True class | Predicted | P(class 1) | Mass (GeV) | pT (GeV) | Particles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | QCD | 0.00011 | 73.59 | 604.31 | 17 |
| 30 | Top | Top | 0.99985 | 165.97 | 551.76 | 38 |
| 1 | QCD | QCD | 0.00954 | 113.15 | 564.02 | 61 |
| 31 | Top | Top | 0.99770 | 179.94 | 636.02 | 45 |
| 2 | QCD | QCD | 0.00024 | 71.6 | 646.01 | 45 |
| 32 | Top | Top | 0.99809 | 175.64 | 646.02 | 51 |
| 3 | QCD | QCD | 0.29610 | 150.7 | 577.56 | 74 |
| 33 | Top | Top | 0.98652 | 170.22 | 566.76 | 41 |

## Loading verified weights

Follow [setup and dataset preparation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md) in the repository checkout. With the validation cache present, run the following in the project environment. The helper verifies the model digest, loads it on CPU and reports raw probabilities on a validation jet.

```python
from collider_ml.release import validation_example

print(validation_example("B2"))
```

[Weights and configuration](https://huggingface.co/BurnyCoder/collider-ml-t1-b2-c2-matched-muon-reg-s42/tree/3810de194d132b58a37f799d64377641f49beaf6) · [Loader](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/release.py) · [Checkpoint evidence](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/_provenance.json)

Run `t1_b2_c2_matched_muon_reg_s42` · Weight file SHA-256 `2782cbbe2ca146e14c096e5aa4a7e7015b41f474b6010980ad457f0d069eceef`
