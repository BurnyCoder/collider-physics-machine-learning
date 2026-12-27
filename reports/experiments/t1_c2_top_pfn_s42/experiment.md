# C2 · Local PFN on Top

[Configuration](../../../configs/t1_c2_top.yaml) · [Original record](../../../results/t1_c2_top_pfn_s42.json) · [Replay](../../../results/_score_audit.json) · [Telemetry](../../../results/_provenance.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-c2-top-pfn-s42/tree/cb707907d1e31e4cc036a5a3d4e39721d23a2ea5)

## Question and status

Provide a fast set-based comparison using a per-particle network, masked sum and jet-level network on detector features.

This local implementation had lower test accuracy and AUC and higher log loss than B1 and B2. Architecture size, data representation, optimizer and update budget all differ. This is neither a lower bound nor an exact reproduction of the published PFN. [Registered hypotheses](../../preregistration.md) · [Post hoc assessment](../../reviews/independent-review.md)

## Implementation

Per-particle widths [100, 100, 128] and readout widths [100, 100, 100]. 57,130 parameters, 57,130 trainable. FP32 cross-entropy training with seed 42, AdamW at 0.001, decay 0.0001. Microbatch 256 × 1 accumulated batches. Linear warmup over 1,000 updates, cosine schedule planned for 30,000 steps. Validate every 3,000 steps on the first 102,400 validation jets. The highest logged validation AUC selected step 30,000. The last saved step is 30,000. The selected checkpoint scored 0.970768 AUC on full validation. Recorded training time 695.44 s, highest logged PyTorch peak allocation 0.099 GiB. The allocation counter excludes reserved but unused memory.

## Observed test scores

Full sample 404,000 jets. Filtered sample 396,909 jets. Intervals use 2,000 class-stratified resamples of jets with checkpoint and calibration fixed. Exclude train removes inputs found in training. Filtered additionally excludes validation matches and later copies within test, then uses a temperature fitted on unique validation rows outside training. A dash denotes an unavailable or inapplicable statistic. [Metric definitions](../../standardized-methods-review.md) · [Masks](../../../results/_split_audit.json)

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

## Dependence on reconstructed mass

On a background subsample the distance correlation of mass with raw signal probability is 0.79754 ± 0.00177 (block jackknife SE). The base-2 Jensen–Shannon divergence is 0.65295. The signal-median cut accepts 2,130 background jets before [histogram limits](../../reviews/score-conventions.md#which-jets-enter-the-mass-histograms) are applied. Restricting to [140, 210] GeV retains 205,417 jets. Within that range R50 is 17.79 and R30 is 54.26. These diagnostics cannot establish decorrelation, independence or physical discovery sensitivity.

## Archived linear probes

| Observable | Val rows | Test rows | R² | Ridge α | Scalar R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 10000 | 10000 | 0.968466 | 0.031623 | — |
| jet_pt | 10000 | 10000 | 0.070752 | 0.31623 | — |
| jet_eta | 10000 | 10000 | 0.000293 | 10000 | — |
| multiplicity | 10000 | 10000 | 0.892535 | 0.031623 | — |
| tau1 | 2000 | 2000 | 0.970643 | 0.1 | — |
| tau2 | 2000 | 2000 | 0.798432 | 0.1 | — |
| tau3 | 2000 | 2000 | 0.727649 | 0.31623 | — |
| tau21 | 2000 | 2000 | 0.347640 | 0.31623 | — |
| tau32 | 2000 | 2000 | 0.408299 | 0.31623 | — |

The readouts used validation features for standardization, ridge penalty selection and fitting. They were then scored on test prefixes. The τ targets use approximate axes. A duplicate scalar column can arise from the same pooled representation. [Probe implementation](../../../src/collider_ml/evaluation/diagnostics.py)

## Comparison with fixed and permuted-target readouts

[All definitions and intervals](../../reviews/probe-sensitivity.md#c2) · [Validation and test matrices](../../../results/probes/C2.npz) · [Predictions](../../../results/probes/C2-predictions.npz)

## Example outputs

| Row | Target | Prediction | Raw P(class 1) | pT (GeV) | Mass (GeV) | N | Shown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | QCD | 0.0002 | 604.31 | 73.59 | 17 | 17 |
| 30 | Top | Top | 0.9906 | 551.76 | 165.97 | 38 | 38 |
| 1 | QCD | QCD | 0.0093 | 564.02 | 113.15 | 61 | 40 |
| 31 | Top | Top | 0.9856 | 636.02 | 179.94 | 45 | 40 |
| 2 | QCD | QCD | 0.0000 | 646.01 | 71.6 | 45 | 40 |
| 32 | Top | Top | 0.9973 | 646.02 | 175.64 | 51 | 40 |
| 3 | QCD | QCD | 0.3335 | 577.56 | 150.7 | 74 | 40 |
| 33 | Top | Top | 0.9975 | 566.76 | 170.22 | 41 | 40 |

Class-balanced lowest indices. Scores are rounded. For C1b the target identifies the original row, not the source class.

[Learnings](learnings.md) · [Original report, superseded interpretation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/t1_c2_top_pfn_s42/experiment.md)
