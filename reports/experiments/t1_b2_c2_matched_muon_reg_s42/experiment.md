# B2 · Wider L-GATr-slim on Top

[Configuration](../../../configs/t1_b2_c2_matched_muon_reg.yaml) · [Original record](../../../results/t1_b2_c2_matched_muon_reg_s42.json) · [Replay](../../../results/_score_audit.json) · [Telemetry](../../../results/_provenance.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-b2-c2-matched-muon-reg-s42/tree/3810de194d132b58a37f799d64377641f49beaf6)

## Question and status

Increase hidden scalar width to approximate the total parameter count of the coupled model. Keep the optimizer recipe, training horizon and input features fixed.

Additional width did not match the observed AUC of M2v3 here. Similar parameter count leaves representation, optimization geometry, throughput and tuning effort unmatched. This does not exclude capacity as a general explanation. [Registered hypotheses](../../preregistration.md) · [Post hoc assessment](../../reviews/independent-review.md)

## Implementation

12 blocks, 8 heads, 32 vector and 104 scalar channels, dropout 0.05. 2,339,042 parameters, 2,322,626 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.15 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 100,000 steps. Validate every 5,000 steps on the first 64,000 validation jets. The highest logged validation AUC selected step 100,000. The last saved step is 100,000. The selected checkpoint scored 0.986193 AUC on full validation. Recorded training time 16519.68 s, highest logged PyTorch peak allocation 1.733 GiB. The allocation counter excludes reserved but unused memory.

## Observed test scores

Full sample 404,000 jets. Filtered sample 396,909 jets. Intervals use 2,000 class-stratified resamples of jets with checkpoint and calibration fixed. Exclude train removes inputs found in training. Filtered additionally excludes validation matches and later copies within test, then uses a temperature fitted on unique validation rows outside training. A dash denotes an unavailable or inapplicable statistic. [Metric definitions](../../standardized-methods-review.md) · [Masks](../../../results/_split_audit.json)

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

## Observed differences with paired 95% intervals

| M2v3 minus | Sample | Accuracy | AUC | NLL | NLL(T) | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | full | +0.001267 [+0.000869, +0.001661] | +0.000578 [+0.000506, +0.000648] | -0.003089 [-0.003481, -0.002686] | -0.003083 [-0.003430, -0.002721] | +42.27 [+0.00, +84.35] | +53.36 [-335.91, +506.96] |
| B2 | filtered | +0.001242 [+0.000847, +0.001610] | +0.000569 [+0.000495, +0.000640] | -0.003050 [-0.003439, -0.002643] | -0.003048 [-0.003388, -0.002686] | +41.50 [+2.62, +83.75] | +83.38 [-315.84, +556.64] |

Subtraction is always M2v3 minus the named comparator. Smaller log losses and larger classification metrics favor M2v3. No adjustment for repeated model development or multiple endpoints.

## Dependence on reconstructed mass

On a background subsample the distance correlation of mass with raw signal probability is 0.67568 ± 0.00258 (block jackknife SE). The base-2 Jensen–Shannon divergence is 0.64977. The signal-median cut accepts 380 background jets before [histogram limits](../../reviews/score-conventions.md#which-jets-enter-the-mass-histograms) are applied. Restricting to [140, 210] GeV retains 205,417 jets. Within that range R50 is 104.86 and R30 is 399.97. These diagnostics cannot establish decorrelation, independence or physical discovery sensitivity.

## Archived linear probes

| Observable | Val rows | Test rows | R² | Ridge α | Scalar R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 10000 | 10000 | 0.974996 | 0.1 | 0.974996 |
| jet_pt | 10000 | 10000 | 0.152940 | 1 | 0.152940 |
| jet_eta | 10000 | 10000 | 0.143839 | 0.31623 | 0.143839 |
| multiplicity | 10000 | 10000 | 0.949325 | 0.031623 | 0.949325 |
| tau1 | 2000 | 2000 | 0.960809 | 0.1 | 0.960809 |
| tau2 | 2000 | 2000 | 0.901391 | 0.1 | 0.901391 |
| tau3 | 2000 | 2000 | 0.828131 | 0.1 | 0.828131 |
| tau21 | 2000 | 2000 | 0.572461 | 0.31623 | 0.572461 |
| tau32 | 2000 | 2000 | 0.613108 | 1 | 0.613108 |

The readouts used validation features for standardization, ridge penalty selection and fitting. They were then scored on test prefixes. The τ targets use approximate axes. A duplicate scalar column can arise from the same pooled representation. [Probe implementation](../../../src/collider_ml/evaluation/diagnostics.py)

## Archived boost stress test

| References | γ | Mean rel. | Max rel. | Mean abs Δp | Max abs Δp | Max abs Δlog odds | AUC | Accuracy | R50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| joint | 1.0 | 0 | 0 | 0 | 0 | 0 | 0.989454 | 0.964844 | 252 |
| joint | 1.5 | 0.0014989 | 0.841244 | 6.84516e-05 | 0.0102196 | 0.13806 | 0.989454 | 0.964844 | 252 |
| joint | 2.0 | 0.00509603 | 4.22472 | 0.000109058 | 0.0119145 | 0.288709 | 0.989469 | 0.964844 | 252 |
| joint | 3.0 | 0.00622815 | 3.06241 | 0.000275573 | 0.0294055 | 2.03529 | 0.989457 | 0.964844 | 252 |
| joint | 5.0 | 0.0194569 | 12.1556 | 0.000633366 | 0.100793 | 1.35595 | 0.989431 | 0.964844 | 168 |
| fixed_lab | 1.0 | 0 | 0 | 0 | 0 | 0 | 0.989454 | 0.964844 | 252 |
| fixed_lab | 1.5 | 1.76219 | 1689.84 | 0.0501469 | 0.891888 | 9.7705 | 0.980311 | 0.933594 | 168 |
| fixed_lab | 2.0 | 1.7416 | 1769.47 | 0.0626029 | 0.968285 | 9.92291 | 0.979842 | 0.928711 | 126 |
| fixed_lab | 3.0 | 1.59379 | 819.248 | 0.0961593 | 0.885407 | 8.28433 | 0.972768 | 0.889648 | 126 |
| fixed_lab | 5.0 | 2.25618 | 1647.5 | 0.175538 | 0.993443 | 12.2037 | 0.961306 | 0.821289 | 63 |

Relative error uses each logit, which can be close to zero. Absolute probability and log-odds differences are less sensitive to a common logit shift. A dash means the archive lacks the field. Fixed laboratory references change the physical relation to the beams. Repeated γ values reuse jets. [Implementation](../../../src/collider_ml/pipeline.py)

## Comparison with fixed and permuted-target readouts

[All definitions and intervals](../../reviews/probe-sensitivity.md#b2) · [Validation and test matrices](../../../results/probes/B2.npz) · [Predictions](../../../results/probes/B2-predictions.npz)

## Training exposure

M2v3 restarted inside a pass. B1 and B2 ran continuously. The restart changed the sequence of permutations. The [checkpoint and training history check](../../reviews/training-records.md) compares reconstructed visits through selection and all validation scores before and after the interruption.

## Example outputs

| Row | Target | Prediction | Raw P(class 1) | pT (GeV) | Mass (GeV) | N | Shown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | QCD | 0.0001 | 604.31 | 73.59 | 17 | 17 |
| 30 | Top | Top | 0.9999 | 551.76 | 165.97 | 38 | 38 |
| 1 | QCD | QCD | 0.0095 | 564.02 | 113.15 | 61 | 40 |
| 31 | Top | Top | 0.9977 | 636.02 | 179.94 | 45 | 40 |
| 2 | QCD | QCD | 0.0002 | 646.01 | 71.6 | 45 | 40 |
| 32 | Top | Top | 0.9981 | 646.02 | 175.64 | 51 | 40 |
| 3 | QCD | QCD | 0.2961 | 577.56 | 150.7 | 74 | 40 |
| 33 | Top | Top | 0.9865 | 566.76 | 170.22 | 41 | 40 |

Class-balanced lowest indices. Scores are rounded. For C1b the target identifies the original row, not the source class.

[Learnings](learnings.md) · [Original report, superseded interpretation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/t1_b2_c2_matched_muon_reg_s42/experiment.md)
