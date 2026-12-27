# M2v2 · Coupled GLU + hard pair floor on Top

[Configuration](../../../configs/t1_m2_c2_top_muon.yaml) · [Original record](../../../results/t1_m2_c2_top_muon_s42.json) · [Replay](../../../results/_score_audit.json) · [Telemetry](../../../results/_provenance.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c2-top-muon-s42/tree/8c0e563245f4757484773d0bf89c790bd84458be)

## Question and status

Train the joint-normalization and global-token variant chosen from short validation screens, using hard floors on pair features.

The final logged validation loss was higher than earlier values. The stored best checkpoint precedes the last saved state. Interpreting this as proof of memorization, or attributing later gains solely to a pair-feature floor, would require new controls. [Registered hypotheses](../../preregistration.md) · [Post hoc assessment](../../reviews/independent-review.md)

## Implementation

12 blocks, 8 heads, 32 vector and 96 scalar channels, dropout 0. 2,327,284 parameters, 2,310,900 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.01 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 200,000 steps. Validate every 5,000 steps on the first 64,000 validation jets. The highest logged validation AUC selected step 75,000. The last saved step is 100,000. The selected checkpoint scored 0.986262 AUC on full validation. Recorded training time 22015.42 s, highest logged PyTorch peak allocation 2.246 GiB. The allocation counter excludes reserved but unused memory.

## Observed test scores

Full sample 404,000 jets. Filtered sample 396,909 jets. Intervals use 2,000 class-stratified resamples of jets with checkpoint and calibration fixed. Exclude train removes inputs found in training. Filtered additionally excludes validation matches and later copies within test, then uses a temperature fitted on unique validation rows outside training. A dash denotes an unavailable or inapplicable statistic. [Metric definitions](../../standardized-methods-review.md) · [Masks](../../../results/_split_audit.json)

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

## Observed differences with paired 95% intervals

| M2v3 minus | Sample | Accuracy | AUC | NLL | NLL(T) | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v2 | full | +0.000985 [+0.000597, +0.001384] | +0.000556 [+0.000476, +0.000636] | -0.004129 [-0.004612, -0.003664] | -0.003233 [-0.003640, -0.002826] | +85.90 [+40.28, +129.32] | +348.69 [-32.23, +823.72] |
| M2v2 | filtered | +0.001010 [+0.000610, +0.001401] | +0.000575 [+0.000501, +0.000658] | -0.004245 [-0.004731, -0.003798] | -0.003335 [-0.003750, -0.002950] | +88.32 [+44.25, +129.66] | +406.33 [+37.36, +893.12] |

Subtraction is always M2v3 minus the named comparator. Smaller log losses and larger classification metrics favor M2v3. No adjustment for repeated model development or multiple endpoints.

## Dependence on reconstructed mass

On a background subsample the distance correlation of mass with raw signal probability is 0.66923 ± 0.00264 (block jackknife SE). The base-2 Jensen–Shannon divergence is 0.63829. The signal-median cut accepts 414 background jets before [histogram limits](../../reviews/score-conventions.md#which-jets-enter-the-mass-histograms) are applied. Restricting to [140, 210] GeV retains 205,417 jets. Within that range R50 is 95.56 and R30 is 399.97. These diagnostics cannot establish decorrelation, independence or physical discovery sensitivity.

## Archived linear probes

| Observable | Val rows | Test rows | R² | Ridge α | Scalar R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 10000 | 10000 | 0.921372 | 0.1 | 0.921372 |
| jet_pt | 10000 | 10000 | 0.056571 | 3.1623 | 0.056571 |
| jet_eta | 10000 | 10000 | 0.001577 | 31.623 | 0.001577 |
| multiplicity | 10000 | 10000 | 0.805553 | 0.31623 | 0.805553 |
| tau1 | 2000 | 2000 | 0.902351 | 0.1 | 0.902351 |
| tau2 | 2000 | 2000 | 0.821393 | 1 | 0.821393 |
| tau3 | 2000 | 2000 | 0.713761 | 1 | 0.713761 |
| tau21 | 2000 | 2000 | 0.387388 | 1 | 0.387388 |
| tau32 | 2000 | 2000 | 0.545755 | 10 | 0.545755 |

The readouts used validation features for standardization, ridge penalty selection and fitting. They were then scored on test prefixes. The τ targets use approximate axes. A duplicate scalar column can arise from the same pooled representation. [Probe implementation](../../../src/collider_ml/evaluation/diagnostics.py)

## Archived boost stress test

| References | γ | Mean rel. | Max rel. | Mean abs Δp | Max abs Δp | Max abs Δlog odds | AUC | Accuracy | R50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| joint | 1.0 | 0 | 0 | — | — | — | 0.990759 | 0.958984 | 252 |
| joint | 1.5 | 0.0260886 | 16.6245 | — | — | — | 0.990602 | 0.958984 | 252 |
| joint | 2.0 | 0.0233194 | 20.4134 | — | — | — | 0.990652 | 0.958984 | 252 |
| joint | 3.0 | 0.0343244 | 21.6004 | — | — | — | 0.990678 | 0.957031 | 504 |
| joint | 5.0 | 0.0294151 | 3.68624 | — | — | — | 0.990709 | 0.958984 | 504 |
| fixed_lab | 1.0 | 0 | 0 | — | — | — | 0.990759 | 0.958984 | 252 |
| fixed_lab | 1.5 | 0.686947 | 100.681 | — | — | — | 0.979357 | 0.925781 | 168 |
| fixed_lab | 2.0 | 0.843522 | 100.566 | — | — | — | 0.976133 | 0.899414 | 100.8 |
| fixed_lab | 3.0 | 1.0636 | 97.2068 | — | — | — | 0.966636 | 0.862305 | 84 |
| fixed_lab | 5.0 | 1.39108 | 281.993 | — | — | — | 0.960401 | 0.801758 | 50.4 |

Relative error uses each logit, which can be close to zero. Absolute probability and log-odds differences are less sensitive to a common logit shift. A dash means the archive lacks the field. Fixed laboratory references change the physical relation to the beams. Repeated γ values reuse jets. [Implementation](../../../src/collider_ml/pipeline.py)

## Comparison with fixed and permuted-target readouts

[All definitions and intervals](../../reviews/probe-sensitivity.md#m2v2) · [Validation and test matrices](../../../results/probes/M2v2.npz) · [Predictions](../../../results/probes/M2v2-predictions.npz)

## Fixed-weight interventions

M2v2 used 397,494 retained validation jets. Turning off each addition separately changed raw log loss by Pair +0.408257, S→V +0.008771, V→S +0.531229 nats per jet. Positive changes mean worse predictions. Removing all three changed 203,823 class decisions. At the same zero logit-difference cut the edited network predicted class one on 0 of 397,494 jets, with AUC 0.786483.

[Interpretation and controls](../../reviews/ablations.md) · [All validation contrasts](../../../results/ablations/M2v2.json)

## Example outputs

| Row | Target | Prediction | Raw P(class 1) | pT (GeV) | Mass (GeV) | N | Shown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | QCD | 0.0001 | 604.31 | 73.59 | 17 | 17 |
| 30 | Top | Top | 1.0000 | 551.76 | 165.97 | 38 | 38 |
| 1 | QCD | QCD | 0.0068 | 564.02 | 113.15 | 61 | 40 |
| 31 | Top | Top | 0.9997 | 636.02 | 179.94 | 45 | 40 |
| 2 | QCD | QCD | 0.0002 | 646.01 | 71.6 | 45 | 40 |
| 32 | Top | Top | 0.9996 | 646.02 | 175.64 | 51 | 40 |
| 3 | QCD | QCD | 0.2931 | 577.56 | 150.7 | 74 | 40 |
| 33 | Top | Top | 0.9996 | 566.76 | 170.22 | 41 | 40 |

Class-balanced lowest indices. Scores are rounded. For C1b the target identifies the original row, not the source class.

[Learnings](learnings.md) · [Original report, superseded interpretation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/t1_m2_c2_top_muon_s42/experiment.md)
