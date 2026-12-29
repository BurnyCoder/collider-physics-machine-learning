# Independent scientific review of the jet classification study

29 December 2026 · [Starting revision](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/73ccc0738529510cd69e357d37e60db6f7854b27) · [Verification plan](independent-checks-plan-2026-12-29.md) · [CPU sample protocol](validation-sample-plan.md)

**Recommendation.** Retain the comparisons of the fitted classifiers as exploratory evidence. Major revisions and new experiments would be necessary to claim general superiority, a causal benefit of either addition in a full training run, or exact numerical invariance. I found no defect that requires discarding the measured checkpoint differences. The original hypothesis family lacks a complete confirmatory test.

The [hypothesis review](hypothesis-evidence-2026-12-29.md) traces the dated decisions, calculations and missing controls. The [methods review](physics-methods-2026-12-29.md) compares the physics, architecture, normalization, optimizer and deferred proposals with primary papers and released code. I used protocols, source history, raw measurements and direct calculations as evidence. Earlier review verdicts were excluded.

## What survives a paired check?

M2v3 makes fewer classification errors than both local slim baselines on each panel. Its mean raw log loss is lower and its AUC is higher. The difference in accuracy is small relative to the number of predictions on which the classifiers disagree. A better average can coexist with many individual jets on which the baseline alone is right.

<!-- BEGIN paired -->
| Panel | Prior | Jets | Only M2v3 right | Only prior right | Δ accuracy (pp) | Δ AUC | Δ loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | B1 | 404,000 | 3,406 | 2,929 | +0.118 | +0.000481 | -0.002523 |
| full | B2 | 404,000 | 3,396 | 2,884 | +0.127 | +0.000578 | -0.003089 |
| filtered | B1 | 396,909 | 3,335 | 2,867 | +0.118 | +0.000476 | -0.002507 |
| filtered | B2 | 396,909 | 3,325 | 2,832 | +0.124 | +0.000569 | -0.003050 |
| truth | B1 | 391,312 | 3,286 | 2,834 | +0.116 | +0.000474 | -0.002476 |
| truth | B2 | 391,312 | 3,275 | 2,791 | +0.124 | +0.000567 | -0.003021 |
<!-- END paired -->

Every difference is M2v3 minus the named baseline, with accuracy in percentage points and loss in nats per jet. The two middle counts are mutually exclusive. Their difference divided by the row count gives the change in accuracy. The [computation](../../src/collider_ml/publication/verification.py) uses the [archived logits](../../results/frozen/manifest.json), both class scores for log loss, zero margin as signal and half credit for ties in AUC. The procedure checks each model separately before subtracting. See the [paired bootstrap ranges](../../results/_direct.json) and [additional signal exclusions and paired loss bounds](../../results/_source_overlap.json).

**Leakage and scope.** Full uses all test jets. Filtered removes later copies of rounded constituent sets, including matches to earlier splits. Truth additionally removes later matches of simulated signal four-momenta. These nested panels share observations. The [data definitions](../../docs/datasets.md) and [source records](../../results/_split_audit.json) establish overlap. No event ID establishes independence of the remaining rows. Labels and generator truth are excluded from the classifier features. The [training log](../../src/collider_ml/pipeline.py) now names its small prefix check explicitly. Even zero prefix matches would not clear a dataset for training.

**Uncertainty.** Paired resampling holds the fitted weights and calibration fixed. Reusing the same jets across comparisons gives correlated estimates. The larger [rejection calculation](../../results/_precision.json) narrows uncertainty about simulation of the bootstrap quantiles. It does not increase the number of observed jets. Report the original and expanded R50 results together. R30 and the two rejection comparisons against B1 remain uncertain. Selection after earlier test exposure and the [failure of the shuffled control](hypothesis-evidence-2026-12-29.md) preclude a confirmatory claim. I found no evidence that the evaluation code selected only favorable early cells. Neither that check nor passing tests can establish the absence of selective reporting.

## Do the released weights reproduce the validation scores on CPU?

<!-- BEGIN sample -->
On fixed validation examples, 41 of 64 model–jet pairs exceeded the raw score tolerance on CPU. Predicted classes changed in 0 pairs. The same jets recur across models. This small check cannot estimate the mismatch rate.

| Model | Pairs | Exact | Outside tolerance | Class changes | Max ∣Δ logit∣ | Max ∣Δ margin∣ | Max ∣Δ probability∣ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 | 8 | 0 | 5 | 0 | 0.00511312 | 0.00975585 | 5.83063e-05 |
| B2 | 8 | 0 | 7 | 0 | 0.00702715 | 0.0136514 | 4.98634e-05 |
| B1 | 8 | 0 | 8 | 0 | 0.000431061 | 0.000835657 | 3.86712e-06 |
| M2v2 | 8 | 0 | 8 | 0 | 0.00261211 | 0.00498843 | 9.61935e-06 |
| C2 | 8 | 2 | 0 | 0 | 1.90735e-06 | 1.90735e-06 | 2.1247e-08 |
| C1a | 8 | 0 | 0 | 0 | 1.8999e-07 | 1.00583e-07 | 2.51457e-08 |
| M4a | 8 | 0 | 5 | 0 | 0.000166684 | 0.000319317 | 7.22332e-05 |
| QG slim | 8 | 0 | 8 | 0 | 0.00126962 | 0.00203414 | 0.000488284 |
<!-- END sample -->

**Strict numerical agreement failed.** Exact counts require both raw logits to match. A pair exceeds tolerance if either logit exceeds the absolute plus relative tolerance in the [frozen protocol](validation-sample-plan.md). The margin is signal logit minus background logit. Probability refers to class one before calibration. The [record](../../results/_validation_sample.json) includes the raw pairs, deviations, validation indices, input digests and release identities. The [loader and comparison](../../scripts/check_validation_sample.py) exclude targets and row numbers from classifier inputs.

The discrepancy appears in both baseline and extended models. In each model the largest observed margin change was smaller than the smallest absolute archived margin in its sample. The sign therefore stayed fixed. The CPU check uses one mixed-length batch per model. The [historical loader](../../src/collider_ml/data/datasets.py) grouped jets by length. Device, padding and batch composition can affect [floating-point arithmetic](https://docs.pytorch.org/docs/2.11/notes/numerical_accuracy.html). Their individual effects are unresolved. These examples cannot validate exact tail rankings, calibration or all test predictions. The earlier archives also lack contemporaneous identifiers that would exclude every permutation among same-class rows.

## What changed and what should happen next?

* **Scientific interpretation.** The README, manuscript and explorer now distinguish the early interaction from direct wins across seeds. The [interaction](../../results/early_top/analysis.json) was negative throughout, while the joint model beat the control in only half of the blocks. On QG the [local slim baseline](../../results/qg_followup/generator_slim.json) has lower raw loss in both simulations. No conclusion extends to real detector data.
* **Future baselines.** The [LLoCa wrapper](../../src/collider_ml/models/baselines.py) could initialize edge statistics from an evaluation batch. It now refuses evaluation without trained statistics. A [regression test](../../tests/test_audit_regressions.py) checks this guard and the invariance and padding tests with fixed statistics. No completed benchmark used this wrapper. B3 and B4 labels now identify the local adaptations.
* **Training handoff.** Keep the [first coupling-only record](../../results/_partial_top.json) distinct from the [later attempt](../../results/_partial_top_followup.json). Neither the missing ablations nor the interrupted training can be filled in by reanalysis. For a future confirmatory study, freeze independent groups before splitting, use a previously untouched assessment sample, match restart and tuning budgets, repeat all component settings across training seeds, and prespecify uncertainty and multiplicity rules. Preserve both IDs. No training was resumed.

## Reproduction and limits

**Source data.** I checked every local Top and Pythia training, validation and test file against the [saved source checksums](../../results/_split_audit.json). I used [`verify_split`](../../scripts/audit_splits.py) to compare the original files with the converted labels, particle counts, four-momenta and additional QG features. To check exclusion order independently, I concatenated the keys in split order and used [first occurrence indices](https://numpy.org/doc/stable/reference/generated/numpy.unique.html) for the exact, rounded and capped definitions. The retained counts agreed. The rounded validation and test masks, test matches to training, evaluation labels, test masses and counts matched the [saved panels](../../results/frozen/). I also reconstructed the [Top truth groups](../../scripts/verify_truth_groups.py) from the source files with its `--source` option pointing to the Top raw directory. This check shares the project's constituent fingerprint definitions. It does not identify all physically related events or verify a fresh download. The Herwig comparison uses the [archived inputs](../../results/qg_followup/herwig_inputs.json).

**Literature and figures.** I compared all rows of the [reference values](../../results/_literature.json) and [comparison tables](../../results/_comparison_tables.json) to their cited tables. Their numbers agree at the quoted precision. These values mix training budgets, input choices and reporting conventions. An external paper's spread across fits cannot be substituted for uncertainty from resampling jets. I checked the [README illustrations](../../assets/figures/), the manuscript figure inclusions and the [interactive explorer](../../site/). On desktop and phone I exercised the selectors, checked that wide tables scroll within the page and simulated unavailable data and recovery. The [automated chart checks](../../tests/explorer_science.cjs) compare displayed values with the underlying results.

Use the [locked environment](../../docs/reproducibility.md) with CUDA hidden. The [validation command](validation-sample-plan.md#reproduce) requires source inputs and released weights. The commands below use the repository evidence and do not fit a model.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:MPLBACKEND = 'Agg'
uv run --frozen python scripts/verify_cpu_metrics.py
uv run --frozen python scripts/verify_truth_groups.py
uv run --frozen python scripts/verify_overlap_loss.py
uv run --frozen python scripts/verify_qg_scores.py
uv run --frozen python scripts/verify_factorial_scores.py
uv run --frozen python scripts/audit_direct.py
uv run --frozen python scripts/verify_paired_readouts.py
uv run --frozen python scripts/regenerate_all.py
uv run --frozen python scripts/verify_cpu_publication.py --base 73ccc0738529510cd69e357d37e60db6f7854b27 --index --inventory
node tests/explorer_science.cjs
node tests/monitor_geometry.cjs
```

The [inventory and link checker](../../scripts/verify_cpu_publication.py) writes the starting file list and a Markdown block index under `tmp/`. Its comparison count comes from the [saved calculations](../../results/_cpu_metrics.json). I reran the [calculation](../../scripts/verify_cpu_metrics.py) separately and compared its output. Repeated scalar checks often involve the same observations. They provide no additional independent samples. The review does not certify every historical environment, unlogged training choice, external benchmark, URL or unobserved event relationship. No original optimization run was repeated. A precise benchmark claim must remain tied to its source panel, checkpoint and selection history.
