# B1 · L-GATr-slim on Top

[Configuration](../../../configs/t1_b1_top_muon_reg.yaml) · [Original record](../../../results/t1_b1_top_muon_reg_s42.json) · [Replay](../../../results/_score_audit.json) · [Telemetry](../../../results/_provenance.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-b1-top-muon-reg-s42/tree/308bff6176b1acc65cdbfee279e0fc8e586afe42)

## Question and status

Test the upstream slim backbone under the same local optimizer and regularization recipe as M2v3.

This is a recipe-matched baseline. It had fewer parameters and less elapsed training time. Its architecture and preprocessing differ from a reproduction of the published paper's complete pipeline. [Registered hypotheses](../../preregistration.md) · [Post hoc assessment](../../reviews/independent-review.md)

## Implementation

12 blocks, 8 heads, 32 vector and 96 scalar channels, dropout 0.05. 2,030,626 parameters, 2,014,210 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.15 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 100,000 steps. Validate every 5,000 steps on the first 64,000 validation jets. The highest logged validation AUC selected step 95,000. The last saved step is 100,000. The selected checkpoint scored 0.986315 AUC on full validation. Recorded training time 15932.77 s, highest logged PyTorch peak allocation 1.681 GiB. The allocation counter excludes reserved but unused memory.

## Observed test scores

Full sample 404,000 jets. Filtered sample 396,909 jets. Intervals use 2,000 class-stratified resamples of jets with checkpoint and calibration fixed. Exclude train removes inputs found in training. Filtered additionally excludes validation matches and later copies within test, then uses a temperature fitted on unique validation rows outside training. A dash denotes an unavailable or inapplicable statistic. [Metric definitions](../../standardized-methods-review.md) · [Masks](../../../results/_split_audit.json)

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

## Observed differences with paired 95% intervals

| M2v3 minus | Sample | Accuracy | AUC | NLL | NLL(T) | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | full | +0.001181 [+0.000794, +0.001599] | +0.000481 [+0.000409, +0.000553] | -0.002523 [-0.002927, -0.002137] | -0.002587 [-0.002941, -0.002238] | +36.61 [-10.47, +81.40] | +199.82 [-165.47, +665.65] |
| B1 | filtered | +0.001179 [+0.000811, +0.001562] | +0.000476 [+0.000405, +0.000548] | -0.002507 [-0.002913, -0.002123] | -0.002573 [-0.002931, -0.002231] | +35.74 [-5.99, +80.00] | +210.12 [-186.35, +713.23] |

Subtraction is always M2v3 minus the named comparator. Smaller log losses and larger classification metrics favor M2v3. No adjustment for repeated model development or multiple endpoints.

## Dependence on reconstructed mass

On a background subsample the distance correlation of mass with raw signal probability is 0.67226 ± 0.00250 (block jackknife SE). The base-2 Jensen–Shannon divergence is 0.64237. The signal-median cut accepts 376 background jets before [histogram limits](../../reviews/score-conventions.md#which-jets-enter-the-mass-histograms) are applied. Restricting to [140, 210] GeV retains 205,417 jets. Within that range R50 is 106.05 and R30 is 417.88. These diagnostics cannot establish decorrelation, independence or physical discovery sensitivity.

## Archived linear probes

| Observable | Val rows | Test rows | R² | Ridge α | Scalar R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 10000 | 10000 | 0.966910 | 0.1 | 0.966910 |
| jet_pt | 10000 | 10000 | 0.147400 | 0.31623 | 0.147400 |
| jet_eta | 10000 | 10000 | 0.110139 | 0.1 | 0.110139 |
| multiplicity | 10000 | 10000 | 0.942098 | 0.031623 | 0.942098 |
| tau1 | 2000 | 2000 | 0.956550 | 0.1 | 0.956550 |
| tau2 | 2000 | 2000 | 0.886345 | 0.31623 | 0.886345 |
| tau3 | 2000 | 2000 | 0.845394 | 0.1 | 0.845394 |
| tau21 | 2000 | 2000 | 0.587733 | 0.31623 | 0.587733 |
| tau32 | 2000 | 2000 | 0.618429 | 0.31623 | 0.618429 |

The readouts used validation features for standardization, ridge penalty selection and fitting. They were then scored on test prefixes. The τ targets use approximate axes. A duplicate scalar column can arise from the same pooled representation. [Probe implementation](../../../src/collider_ml/evaluation/diagnostics.py)

## Archived boost stress test

| References | γ | Mean rel. | Max rel. | Mean abs Δp | Max abs Δp | Max abs Δlog odds | AUC | Accuracy | R50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| joint | 1.0 | 0 | 0 | 0 | 0 | 0 | 0.989923 | 0.963867 | 1008 |
| joint | 1.5 | 0.000299665 | 0.28974 | 1.34522e-05 | 0.00222319 | 0.0141763 | 0.989923 | 0.963867 | 1008 |
| joint | 2.0 | 0.000485318 | 0.240105 | 1.9418e-05 | 0.00154109 | 0.0215878 | 0.989927 | 0.963867 | 1008 |
| joint | 3.0 | 0.00157434 | 0.559262 | 6.38429e-05 | 0.00606907 | 0.233229 | 0.989927 | 0.963867 | 1008 |
| joint | 5.0 | 0.00235665 | 0.568209 | 0.000141273 | 0.0138934 | 0.251463 | 0.989934 | 0.963867 | 1008 |
| fixed_lab | 1.0 | 0 | 0 | 0 | 0 | 0 | 0.989923 | 0.963867 | 1008 |
| fixed_lab | 1.5 | 0.714133 | 212.024 | 0.0493301 | 0.835653 | 8.43934 | 0.98096 | 0.933594 | 168 |
| fixed_lab | 2.0 | 0.845143 | 312.095 | 0.0661907 | 0.960063 | 9.54647 | 0.981521 | 0.925781 | 252 |
| fixed_lab | 3.0 | 1.39883 | 978.044 | 0.102048 | 0.899197 | 8.8064 | 0.97268 | 0.891602 | 252 |
| fixed_lab | 5.0 | 1.81535 | 680.727 | 0.18433 | 0.983047 | 11.3378 | 0.960615 | 0.80957 | 56 |

Relative error uses each logit, which can be close to zero. Absolute probability and log-odds differences are less sensitive to a common logit shift. A dash means the archive lacks the field. Fixed laboratory references change the physical relation to the beams. Repeated γ values reuse jets. [Implementation](../../../src/collider_ml/pipeline.py)

## Comparison with fixed and permuted-target readouts

[All definitions and intervals](../../reviews/probe-sensitivity.md#b1) · [Validation and test matrices](../../../results/probes/B1.npz) · [Predictions](../../../results/probes/B1-predictions.npz)

## Training exposure

M2v3 restarted inside a pass. B1 and B2 ran continuously. The restart changed the sequence of permutations. The [checkpoint and training history check](../../reviews/training-records.md) compares reconstructed visits through selection and all validation scores before and after the interruption.

## Example outputs

| Row | Target | Prediction | Raw P(class 1) | pT (GeV) | Mass (GeV) | N | Shown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | QCD | 0.0001 | 604.31 | 73.59 | 17 | 17 |
| 30 | Top | Top | 0.9999 | 551.76 | 165.97 | 38 | 38 |
| 1 | QCD | QCD | 0.0068 | 564.02 | 113.15 | 61 | 40 |
| 31 | Top | Top | 0.9987 | 636.02 | 179.94 | 45 | 40 |
| 2 | QCD | QCD | 0.0002 | 646.01 | 71.6 | 45 | 40 |
| 32 | Top | Top | 0.9988 | 646.02 | 175.64 | 51 | 40 |
| 3 | QCD | QCD | 0.3215 | 577.56 | 150.7 | 74 | 40 |
| 33 | Top | Top | 0.9829 | 566.76 | 170.22 | 41 | 40 |

Class-balanced lowest indices. Scores are rounded. For C1b the target identifies the original row, not the source class.

[Learnings](learnings.md) · [Original report, superseded interpretation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/t1_b1_top_muon_reg_s42/experiment.md)
