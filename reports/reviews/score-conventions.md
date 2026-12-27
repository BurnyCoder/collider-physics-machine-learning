# Which numerical conventions change the published results?

The [calculation](../../src/collider_ml/publication/score_conventions.py) reads [archived predictions](../../results/README.md) during the [publication build](../../scripts/regenerate_all.py). It leaves the original measurements and fitted models unchanged.

## Decisions and confidence bins

The historical probability rule assigns class one at or above one half. The [current scorer](../../src/collider_ml/evaluation/metrics.py) and [example writer](../../src/collider_ml/training/trainer.py) compare the two logits directly. A tiny negative margin can round to a probability of one half. The second check compares the confidence bins from the original probabilities with bins from the sigmoid of the absolute logit difference divided by temperature. [Analytic counterexamples](../../tests/test_metric_edgecases.py) cover rounding, ties and common offsets.

| Archive | Rows evaluated | Decision changes | Bin changes |
| --- | ---: | ---: | ---: |
| Validation | 3,021,000 | 0 | 0 |
| Test | 3,028,000 | 0 | 0 |
| Test (scaled) | 3,028,000 | 0 | 0 |
| QG slim validation | 200,000 | 0 | 0 |
| QG slim test, both scales | 400,000 | 0 | 0 |
| Herwig, both scales | 800,000 | 0 | 0 |
| Interventions | 18,317,000 | 0 | 0 |
| Early Top | 1,025,024 | 0 | 0 |
| Controls | 1,728,000 | 0 | 0 |
| QG checkpoints | 1,280,000 | 0 | 0 |
| Total | 32,827,024 | 0 | 0 |

Rows recur across classifiers, states, interventions and temperatures. The largest absolute difference from 31 saved expected calibration errors was 5.04e-15. This comparison uses raw validation scores and both test scales for the original runs and fresh QG fit, plus both Herwig scales. Other rows test decisions and bin membership only. See [calibration definitions](../standardized-methods-review.md).

## Probability clipping and log loss

The [historical scorer](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/97d7d6f/src/collider_ml/evaluation/metrics.py) clipped class-one probabilities before taking logarithms. We compare that formula with [logit-based loss](../../src/collider_ml/evaluation/evidence.py) on the same full test rows. Differences give logit-based minus historical mean loss in nats per jet. Tiny differences also arise from floating-point arithmetic without clipping. T uses the saved validation temperature.

| Run | Clipped | Δ NLL | Clipped (T) | Δ NLL(T) |
| --- | ---: | ---: | ---: | ---: |
| [M2v3](../../results/t1_m2_c3_top_muon_reg_s42.json) | 0 | +0 | 0 | +0 |
| [B2](../../results/t1_b2_c2_matched_muon_reg_s42.json) | 0 | +0 | 0 | +0 |
| [B1](../../results/t1_b1_top_muon_reg_s42.json) | 0 | +0 | 0 | +0 |
| [M2v2](../../results/t1_m2_c2_top_muon_s42.json) | 0 | +5.55e-17 | 0 | +0 |
| [C2](../../results/t1_c2_top_pfn_s42.json) | 21,757 | -5.01e-14 | 20,472 | -4.71e-14 |
| [C1a](../../results/t1_c1a_top_shuffled_s42.json) | 0 | +0 | 0 | -2.22e-16 |
| [C1b](../../results/t1_c1b_top_featshuffle_s42.json) | 0 | -5.33e-15 | 0 | -1.78e-15 |
| [M4a](../../results/t1_m4a_qg_exp_muon_reg_s42.json) | 0 | +0 | 0 | +0 |

## Which jets enter the mass histograms?

The passing count applies the signal-median probability cut to class-zero rows. The [Jensen–Shannon divergence](../../src/collider_ml/evaluation/diagnostics.py) uses only rows from zero through the stated upper limit, inclusive. The two histograms normalize separately. The [C1b input permutation](cpu-metrics.md) moves masses with the jet. Its label-zero group mixes physical classes. Distance correlation uses a separate [block subsample](../standardized-methods-review.md#4-physics-diagnostics).

| Run | Upper limit (GeV) | Class zero | In histogram | Passing | Passing in histogram |
| --- | ---: | ---: | ---: | ---: | ---: |
| [M2v3](../../results/t1_m2_c3_top_muon_reg_s42.json) | 300 | 201,914 | 201,807 | 352 | 352 |
| [B2](../../results/t1_b2_c2_matched_muon_reg_s42.json) | 300 | 201,914 | 201,807 | 380 | 380 |
| [B1](../../results/t1_b1_top_muon_reg_s42.json) | 300 | 201,914 | 201,807 | 376 | 376 |
| [M2v2](../../results/t1_m2_c2_top_muon_s42.json) | 300 | 201,914 | 201,807 | 414 | 414 |
| [C2](../../results/t1_c2_top_pfn_s42.json) | 300 | 201,914 | 201,807 | 2,130 | 2,127 |
| [C1a](../../results/t1_c1a_top_shuffled_s42.json) | 300 | 201,914 | 201,807 | 81,275 | 81,235 |
| [C1b](../../results/t1_c1b_top_featshuffle_s42.json) | 300 | 201,914 | 201,734 | 101,379 | 101,244 |
| [M4a](../../results/t1_m4a_qg_exp_muon_reg_s42.json) | 140 | 100,000 | 99,997 | 2,388 | 2,388 |
