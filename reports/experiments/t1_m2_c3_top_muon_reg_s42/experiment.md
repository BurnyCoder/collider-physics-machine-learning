# M2v3 · Coupled GLU + smooth pair bias on Top

[Configuration](../../../configs/t1_m2_c3_top_muon_reg.yaml) · [Original record](../../../results/t1_m2_c3_top_muon_reg_s42.json) · [Replay](../../../results/_score_audit.json) · [Telemetry](../../../results/_provenance.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c3-top-muon-reg-s42/tree/50ff716245c74afaee910b6bd6b7e32c40c1f047)

## Question and status

Compare a joint vector–scalar GLU and smooth rest-frame pair bias with two regularized slim baselines.

The selected checkpoint has lower raw NLL and higher AUC than B1 and B2. In the original paired analysis the full-sample intervals for both rejection measures against either control include zero. With more draws the R50 bounds against B2 are positive on both panels. R30 and both rejection comparisons with B1 remain inconclusive. Combined changes, a mid-pass reshuffle absent from both baselines, post hoc selection and one seed limit attribution. [Registered hypotheses](../../preregistration.md) · [Post hoc assessment](../../reviews/independent-review.md)

## Implementation

12 blocks, 8 heads, 32 vector and 96 scalar channels, dropout 0.05. 2,327,284 parameters, 2,310,900 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.15 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 100,000 steps. Validate every 5,000 steps on the first 64,000 validation jets. The highest logged validation AUC selected step 100,000. The last saved step is 100,000. The selected checkpoint scored 0.986785 AUC on full validation. Recorded training time 23662.05 s, highest logged PyTorch peak allocation 2.314 GiB. The allocation counter excludes reserved but unused memory.

## Observed test scores

Full sample 404,000 jets. Filtered sample 396,909 jets. Intervals use 2,000 class-stratified resamples of jets with checkpoint and calibration fixed. Exclude train removes inputs found in training. Filtered additionally excludes validation matches and later copies within test, then uses a temperature fitted on unique validation rows outside training. A dash denotes an unavailable or inapplicable statistic. [Metric definitions](../../standardized-methods-review.md) · [Masks](../../../results/_split_audit.json)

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

## Observed differences with paired 95% intervals

| M2v3 minus | Sample | Accuracy | AUC | NLL | NLL(T) | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | full | +0.001267 [+0.000869, +0.001661] | +0.000578 [+0.000506, +0.000648] | -0.003089 [-0.003481, -0.002686] | -0.003083 [-0.003430, -0.002721] | +42.27 [+0.00, +84.35] | +53.36 [-335.91, +506.96] |
| B2 | filtered | +0.001242 [+0.000847, +0.001610] | +0.000569 [+0.000495, +0.000640] | -0.003050 [-0.003439, -0.002643] | -0.003048 [-0.003388, -0.002686] | +41.50 [+2.62, +83.75] | +83.38 [-315.84, +556.64] |
| B1 | full | +0.001181 [+0.000794, +0.001599] | +0.000481 [+0.000409, +0.000553] | -0.002523 [-0.002927, -0.002137] | -0.002587 [-0.002941, -0.002238] | +36.61 [-10.47, +81.40] | +199.82 [-165.47, +665.65] |
| B1 | filtered | +0.001179 [+0.000811, +0.001562] | +0.000476 [+0.000405, +0.000548] | -0.002507 [-0.002913, -0.002123] | -0.002573 [-0.002931, -0.002231] | +35.74 [-5.99, +80.00] | +210.12 [-186.35, +713.23] |
| M2v2 | full | +0.000985 [+0.000597, +0.001384] | +0.000556 [+0.000476, +0.000636] | -0.004129 [-0.004612, -0.003664] | -0.003233 [-0.003640, -0.002826] | +85.90 [+40.28, +129.32] | +348.69 [-32.23, +823.72] |
| M2v2 | filtered | +0.001010 [+0.000610, +0.001401] | +0.000575 [+0.000501, +0.000658] | -0.004245 [-0.004731, -0.003798] | -0.003335 [-0.003750, -0.002950] | +88.32 [+44.25, +129.66] | +406.33 [+37.36, +893.12] |

Subtraction is always M2v3 minus the named comparator. Smaller log losses and larger classification metrics favor M2v3. No adjustment for repeated model development or multiple endpoints.

## Dependence on reconstructed mass

On a background subsample the distance correlation of mass with raw signal probability is 0.66440 ± 0.00253 (block jackknife SE). The base-2 Jensen–Shannon divergence is 0.63973. The signal-median cut accepts 352 background jets before [histogram limits](../../reviews/score-conventions.md#which-jets-enter-the-mass-histograms) are applied. Restricting to [140, 210] GeV retains 205,417 jets. Within that range R50 is 108.52 and R30 is 474.54. These diagnostics cannot establish decorrelation, independence or physical discovery sensitivity.

## Archived linear probes

| Observable | Val rows | Test rows | R² | Ridge α | Scalar R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 10000 | 10000 | 0.978512 | 0.1 | 0.978512 |
| jet_pt | 10000 | 10000 | 0.170075 | 0.31623 | 0.170075 |
| jet_eta | 10000 | 10000 | 0.205382 | 0.1 | 0.205382 |
| multiplicity | 10000 | 10000 | 0.944219 | 0.031623 | 0.944219 |
| tau1 | 2000 | 2000 | 0.959681 | 0.1 | 0.959681 |
| tau2 | 2000 | 2000 | 0.905085 | 0.31623 | 0.905085 |
| tau3 | 2000 | 2000 | 0.853670 | 0.31623 | 0.853670 |
| tau21 | 2000 | 2000 | 0.562881 | 1 | 0.562881 |
| tau32 | 2000 | 2000 | 0.593275 | 3.1623 | 0.593275 |

The readouts used validation features for standardization, ridge penalty selection and fitting. They were then scored on test prefixes. The τ targets use approximate axes. A duplicate scalar column can arise from the same pooled representation. [Probe implementation](../../../src/collider_ml/evaluation/diagnostics.py)

## Archived boost stress test

| References | γ | Mean rel. | Max rel. | Mean abs Δp | Max abs Δp | Max abs Δlog odds | AUC | Accuracy | R50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| joint | 1.0 | 0 | 0 | 0 | 0 | 0 | 0.99035 | 0.960938 | 504 |
| joint | 1.5 | 0.000201655 | 0.0528015 | 1.34245e-05 | 0.00102542 | 0.0127892 | 0.99035 | 0.960938 | 504 |
| joint | 2.0 | 0.000379919 | 0.119125 | 2.12971e-05 | 0.00159502 | 0.098568 | 0.990358 | 0.960938 | 504 |
| joint | 3.0 | 0.000895586 | 0.175633 | 6.11351e-05 | 0.00481942 | 0.315755 | 0.990339 | 0.960938 | 504 |
| joint | 5.0 | 0.00169399 | 0.0746095 | 0.000149693 | 0.0118494 | 0.398881 | 0.990358 | 0.960938 | 504 |
| fixed_lab | 1.0 | 0 | 0 | 0 | 0 | 0 | 0.99035 | 0.960938 | 504 |
| fixed_lab | 1.5 | 0.5442 | 274.177 | 0.0444704 | 0.725645 | 8.42495 | 0.98249 | 0.938477 | 252 |
| fixed_lab | 2.0 | 0.765427 | 344.833 | 0.0583359 | 0.961423 | 9.67868 | 0.982044 | 0.933594 | 252 |
| fixed_lab | 3.0 | 0.978758 | 419.32 | 0.0841241 | 0.803946 | 7.39093 | 0.976923 | 0.908203 | 252 |
| fixed_lab | 5.0 | 0.946195 | 272.005 | 0.137474 | 0.972223 | 11.2273 | 0.970047 | 0.871094 | 126 |

Relative error uses each logit, which can be close to zero. Absolute probability and log-odds differences are less sensitive to a common logit shift. A dash means the archive lacks the field. Fixed laboratory references change the physical relation to the beams. Repeated γ values reuse jets. [Implementation](../../../src/collider_ml/pipeline.py)

## Comparison with fixed and permuted-target readouts

[All definitions and intervals](../../reviews/probe-sensitivity.md#m2v3) · [Validation and test matrices](../../../results/probes/M2v3.npz) · [Predictions](../../../results/probes/M2v3-predictions.npz)

## Fixed-weight interventions

M2v3 used 397,494 retained validation jets. Turning off each addition separately changed raw log loss by Pair +0.684683, S→V +0.000666, V→S +0.861490 nats per jet. Positive changes mean worse predictions. Removing all three changed 203,780 class decisions. At the same zero logit-difference cut the edited network predicted class one on 0 of 397,494 jets, with AUC 0.900184.

[Interpretation and controls](../../reviews/ablations.md) · [All validation contrasts](../../../results/ablations/M2v3.json)

## Training exposure

M2v3 restarted inside a pass. B1 and B2 ran continuously. The restart changed the sequence of permutations. The [checkpoint and training history check](../../reviews/training-records.md) compares reconstructed visits through selection and all validation scores before and after the interruption.

## Example outputs

| Row | Target | Prediction | Raw P(class 1) | pT (GeV) | Mass (GeV) | N | Shown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | QCD | 0.0001 | 604.31 | 73.59 | 17 | 17 |
| 30 | Top | Top | 0.9998 | 551.76 | 165.97 | 38 | 38 |
| 1 | QCD | QCD | 0.0083 | 564.02 | 113.15 | 61 | 40 |
| 31 | Top | Top | 0.9986 | 636.02 | 179.94 | 45 | 40 |
| 2 | QCD | QCD | 0.0001 | 646.01 | 71.6 | 45 | 40 |
| 32 | Top | Top | 0.9993 | 646.02 | 175.64 | 51 | 40 |
| 3 | QCD | QCD | 0.3429 | 577.56 | 150.7 | 74 | 40 |
| 33 | Top | Top | 0.9813 | 566.76 | 170.22 | 41 | 40 |

Class-balanced lowest indices. Scores are rounded. For C1b the target identifies the original row, not the source class.

[Learnings](learnings.md) · [Original report, superseded interpretation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md)
