---
tags:
- collider-physics
- jet-tagging
- pytorch
---

# L-GATr-slim on simulated light-quark and gluon jets

Libor “Burny” Burian · Hypercurious Lab · [Collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb) · [Study](https://github.com/BurnyCoder/collider-physics-machine-learning) · [Independent review](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-review.md)

Experimental same-width baseline `qg_slim_followup_s42`, trained from scratch. The network has 2,014,786 trainable parameters (2,031,202 total). Training used cross-entropy, seed 42, and 100,000 optimizer updates. Step 95,000 maximized validation AUC (0.913104) on the first 64,000 validation jets. The display name comes from the earlier B5a configuration. That run remains paused.

[Pythia 8.226](https://doi.org/10.5281/zenodo.3164691) light-flavor sample, locally split by file. Gluon = 0 and quark = 1 are simulation labels. The model uses massless constituent momenta, particle categories and charge, plus fixed beam and time vectors. At most 128 constituents are kept. Output is two logits. Raw probabilities use softmax. Quark scores rank by the second logit minus the first.

On 200,000 Pythia jets, raw log loss was 0.370976 for M4a and 0.370019 for the fresh same-width slim model. M4a minus slim was +0.000957 [+0.000538, +0.001411] nats per jet. The lower observed loss for slim contradicts the directional prediction. Both endpoints favor slim. Applying the same M4a weights to 200,000 Herwig jets changed raw loss by +0.239453 [+0.234955, +0.243910] nats relative to Pythia. The lower observed loss for Pythia agrees with the directional prediction. Both endpoints favor Pythia. On Herwig, M4a minus slim was +0.006863 [+0.006260, +0.007466] nats. The change in this gap was +0.005906 [+0.005161, +0.006631] nats. Brackets show pointwise 95% resampling intervals for fixed classifiers. They quantify finite-sample variation within the simulations. They omit training variability and uncertainty about the simulators’ agreement with real jets.

## First validation examples

| Validation row | Label | Count | Mass (GeV) | Raw P(quark) | Prediction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Gluon | 75 | 47.70 | 0.05886 | Gluon |
| 2 | Quark | 30 | 26.76 | 0.97978 | Quark |
| 1 | Gluon | 55 | 50.87 | 0.08751 | Gluon |
| 3 | Quark | 56 | 47.26 | 0.40409 | Gluon |
| 5 | Gluon | 64 | 32.16 | 0.02302 | Gluon |
| 4 | Quark | 39 | 29.95 | 0.62150 | Quark |
| 6 | Gluon | 45 | 30.63 | 0.04277 | Gluon |
| 8 | Quark | 37 | 23.18 | 0.48996 | Gluon |

[Method and results](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/qg-comparison.md) · [Reproduction](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md) · [Original architecture](https://arxiv.org/abs/2512.17011) · [Upstream](https://github.com/heidelberg-hepml/lgatr)

Use `model_weights.pt` (SHA-256 `758d5316e08624c40fa1e75be82173d0df52f02539d9f324aa15742faa87ddad`) with `config.yaml` and the [training implementation](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/bc10096241620177e6103325a7f476c589f97310) to restore the state dictionary strictly. The repo includes validation evidence in `fit.json` and example outputs in `examples.json`. No optimizer state is distributed.

This model is for simulation studies. Class priors, event selection, generator, input definitions and detector response can change performance. One seed cannot measure training variability. Pythia test outcomes for M4a were known before this study. No application to real data is validated.

In a [separate CPU check](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/independent-2026-12-29.md), this checkpoint preserved the sampled validation classes but exceeded the [fixed logit tolerance](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/validation-sample-plan.md). This small check cannot estimate the mismatch rate.

Jet-derived material adapted from [Komiske, Metodiev and Thaler](https://doi.org/10.5281/zenodo.3164691) and [Pathak, Komiske, Metodiev and Schwartz](https://doi.org/10.5281/zenodo.3066475), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

An app restart interrupted training before the first validation. The last logged step was 2,400 after 392.91 training seconds. Replaying from initialization matched all 9 checked fields in all 13 log entries at recorded precision. The interrupted time is additional. This is one initialization. [Recovery evidence](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/qg-precheckpoint.md)

M4a is our extension. Slim is our local fit of the prior L-GATr-slim architecture. [All paired intervals](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/qg-comparison.md) · [Matched readouts](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/paired-readouts.md)

| Pythia | Accuracy | AUC | NLL | NLL(T) | R50 | R30 | T | Brier | ECE | ECE(T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4a | 0.843015 | 0.914528 | 0.370976 | 0.370205 | 41.88 | 105.15 | 1.078389 | 0.114686 | 0.011986 | 0.003101 |
| Slim | 0.843090 | 0.914699 | 0.370019 | 0.369864 | 42.00 | 109.29 | 1.039211 | 0.114503 | 0.006288 | 0.002675 |

| Herwig | Accuracy | AUC | NLL | NLL(T) | R50 | R30 | T | Brier | ECE | ECE(T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4a | 0.713760 | 0.809190 | 0.610429 | 0.596302 | 12.92 | 39.11 | 1.078389 | 0.200418 | 0.102902 | 0.091409 |
| Slim | 0.713100 | 0.809370 | 0.603566 | 0.596615 | 12.93 | 39.79 | 1.039211 | 0.199314 | 0.098744 | 0.092838 |
