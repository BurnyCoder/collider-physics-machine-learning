# M4a · QG with particle ID on QG

[Configuration](../../../configs/t1_m4a_qg_exp.yaml) · [Original record](../../../results/t1_m4a_qg_exp_muon_reg_s42.json) · [Replay](../../../results/_score_audit.json) · [Telemetry](../../../results/_provenance.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42/tree/bb44f756683371bc8a7bd8c8006e7dfe4fba1bd8)

## Question and status

Apply the M2v3 recipe to a distinct classification task by training new weights with particle identities and charge.

The model separates simulated light quark and gluon jets on the local file split. B5a stopped before its final test evaluation. Cross-paper differences and a separate training run do not measure transfer or an architectural gain. [Registered hypotheses](../../preregistration.md) · [Post hoc assessment](../../reviews/independent-review.md)

## Implementation

12 blocks, 8 heads, 32 vector and 96 scalar channels, dropout 0.05. 2,327,860 parameters, 2,311,476 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.15 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 100,000 steps. Validate every 5,000 steps on the first 64,000 validation jets. The highest logged validation AUC selected step 90,000. The last saved step is 100,000. The selected checkpoint scored 0.913598 AUC on full validation. Recorded training time 21205.19 s, highest logged PyTorch peak allocation 2.296 GiB. The allocation counter excludes reserved but unused memory.

## Observed test scores

Full sample 200,000 jets. Filtered sample 200,000 jets. Intervals use 2,000 class-stratified resamples of jets with checkpoint and calibration fixed. Exclude train removes inputs found in training. Filtered additionally excludes validation matches and later copies within test, then uses a temperature fitted on unique validation rows outside training. A dash denotes an unavailable or inapplicable statistic. [Metric definitions](../../standardized-methods-review.md) · [Masks](../../../results/_split_audit.json)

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

## Dependence on reconstructed mass

On a background subsample the distance correlation of mass with raw signal probability is 0.20520 ± 0.00345 (block jackknife SE). The base-2 Jensen–Shannon divergence is 0.30876. The signal-median cut accepts 2,388 background jets before [histogram limits](../../reviews/score-conventions.md#which-jets-enter-the-mass-histograms) are applied. Restricting to [25, 55] GeV retains 102,631 jets. Within that range R50 is 30.22 and R30 is 89.47. These diagnostics cannot establish decorrelation, independence or physical discovery sensitivity.

## Archived linear probes

| Observable | Val rows | Test rows | R² | Ridge α | Scalar R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 10000 | 10000 | 0.889624 | 0.31623 | 0.889624 |
| jet_pt | 10000 | 10000 | 0.010051 | 3.1623 | 0.010051 |
| jet_eta | 10000 | 10000 | 0.371836 | 0.31623 | 0.371836 |
| multiplicity | 10000 | 10000 | 0.939765 | 0.31623 | 0.939765 |
| tau1 | 2000 | 2000 | 0.865652 | 0.31623 | 0.865652 |
| tau2 | 2000 | 2000 | 0.808705 | 0.31623 | 0.808705 |
| tau3 | 2000 | 2000 | 0.881065 | 0.31623 | 0.881065 |
| tau21 | 2000 | 2000 | 0.695001 | 0.31623 | 0.695001 |
| tau32 | 2000 | 2000 | 0.222664 | 31.623 | 0.222664 |

The readouts used validation features for standardization, ridge penalty selection and fitting. They were then scored on test prefixes. The τ targets use approximate axes. A duplicate scalar column can arise from the same pooled representation. [Probe implementation](../../../src/collider_ml/evaluation/diagnostics.py)

## Archived boost stress test

| References | γ | Mean rel. | Max rel. | Mean abs Δp | Max abs Δp | Max abs Δlog odds | AUC | Accuracy | R50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| joint | 1.0 | 0 | 0 | 0 | 0 | 0 | 0.925972 | 0.850586 | 64 |
| joint | 1.5 | 0.00101793 | 0.536173 | 8.00487e-05 | 0.00492196 | 0.0352815 | 0.925972 | 0.850586 | 64 |
| joint | 2.0 | 0.00176254 | 0.329816 | 0.000141524 | 0.00612703 | 0.0403659 | 0.92593 | 0.850586 | 64 |
| joint | 3.0 | 0.00343349 | 0.430596 | 0.000325166 | 0.0281834 | 0.12121 | 0.925896 | 0.850586 | 64 |
| joint | 5.0 | 0.0132409 | 7.48241 | 0.000876691 | 0.0557148 | 0.252122 | 0.925812 | 0.850586 | 64 |
| fixed_lab | 1.0 | 0 | 0 | 0 | 0 | 0 | 0.925972 | 0.850586 | 64 |
| fixed_lab | 1.5 | 0.688526 | 58.1225 | 0.0590323 | 0.42137 | 2.76403 | 0.917622 | 0.829102 | 64 |
| fixed_lab | 2.0 | 0.959516 | 86.4855 | 0.0764167 | 0.518997 | 2.80612 | 0.908684 | 0.833984 | 46.5455 |
| fixed_lab | 3.0 | 1.13529 | 113.311 | 0.102707 | 0.66565 | 3.51752 | 0.90369 | 0.816406 | 34.1333 |
| fixed_lab | 5.0 | 1.31882 | 123.553 | 0.130979 | 0.736465 | 3.82798 | 0.89703 | 0.796875 | 34.1333 |

Relative error uses each logit, which can be close to zero. Absolute probability and log-odds differences are less sensitive to a common logit shift. A dash means the archive lacks the field. Fixed laboratory references change the physical relation to the beams. Repeated γ values reuse jets. [Implementation](../../../src/collider_ml/pipeline.py)

## Comparison with fixed and permuted-target readouts

[All definitions and intervals](../../reviews/probe-sensitivity.md#m4a) · [Validation and test matrices](../../../results/probes/M4a.npz) · [Predictions](../../../results/probes/M4a-predictions.npz)

## Same-width baseline and external evaluation

On 200,000 Pythia jets, raw log loss was 0.370976 for M4a and 0.370019 for the fresh same-width slim model. M4a minus slim was +0.000957 [+0.000538, +0.001411] nats per jet. The lower observed loss for slim contradicts the directional prediction. Both endpoints favor slim. Applying the same M4a weights to 200,000 Herwig jets changed raw loss by +0.239453 [+0.234955, +0.243910] nats relative to Pythia. The lower observed loss for Pythia agrees with the directional prediction. Both endpoints favor Pythia. On Herwig, M4a minus slim was +0.006863 [+0.006260, +0.007466] nats. The change in this gap was +0.005906 [+0.005161, +0.006631] nats. Brackets show pointwise 95% resampling intervals for fixed classifiers. They quantify finite-sample variation within the simulations. They omit training variability and uncertainty about the simulators’ agreement with real jets. [Design, data and contrasts](../../reviews/qg-comparison.md)

## Fixed-weight interventions

M4a used 200,000 retained validation jets. Turning off each addition separately changed raw log loss by Pair +0.141026, S→V +0.003243, V→S +0.110627 nats per jet. Positive changes mean worse predictions. Removing all three changed 60,965 class decisions. At the same zero logit-difference cut the edited network predicted class one on 37,186 of 200,000 jets, with AUC 0.841498.

[Interpretation and controls](../../reviews/ablations.md) · [All validation contrasts](../../../results/ablations/M4a.json)

## Example outputs

| Row | Target | Prediction | Raw P(class 1) | pT (GeV) | Mass (GeV) | N | Shown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Gluon | Gluon | 0.1115 | 517.52 | 81.79 | 79 | 40 |
| 1 | Quark | Quark | 0.7530 | 514.93 | 56.47 | 41 | 40 |
| 3 | Gluon | Quark | 0.5399 | 513.99 | 53.85 | 56 | 40 |
| 2 | Quark | Quark | 0.9780 | 539.95 | 9.82 | 19 | 19 |
| 5 | Gluon | Gluon | 0.0345 | 530.98 | 51.11 | 59 | 40 |
| 4 | Quark | Quark | 0.9250 | 507.92 | 26.82 | 37 | 37 |
| 7 | Gluon | Gluon | 0.0481 | 515.24 | 59.7 | 80 | 40 |
| 6 | Quark | Gluon | 0.0582 | 535.53 | 87.68 | 31 | 31 |

Class-balanced lowest indices. Scores are rounded. For C1b the target identifies the original row, not the source class.

[Learnings](learnings.md) · [Original report, superseded interpretation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/t1_m4a_qg_exp_muon_reg_s42/experiment.md)
