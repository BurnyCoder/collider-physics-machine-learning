# Repository map and research conventions

## Scope

This repository studies supervised classification of simulated particle jets. [Track 1](docs/architecture.md) extends the [L-GATr-slim backbone](https://github.com/heidelberg-hepml/lgatr) with a coupled feed-forward layer and rest-frame pair bias. It uses a local split-matrix Muon variant. Treat the results as exploratory. Separate normalization and end-only class attention have [early screening evidence](reports/experiments/t1_stage1_screening/experiment.md) only. The implemented joint transformation has [kinematic and numerical limits](docs/architecture.md).

Track 2 proposes [OmniLearned](https://github.com/ViniciusMikuni/OmniLearned) fine-tuning, sign averaging, residual adaptation and fusion. No test score here establishes an effect for those proposals. Check the [run matrix](reports/runs.md), [decision rules and chronology](reports/reviews/cpu-protocol.md) and [earlier review](reports/reviews/independent-review.md) before making a claim.

The [shuffled-label follow-up](reports/reviews/validation-control-protocol.md) is a diagnostic on existing development data. Its seeds vary label assignments, initialization and sampling order. They do not replicate the benchmark contrast. Keep the two validation panels distinct and record the fixed endpoint even when the selection rule chooses the earlier checkpoint. The [input checks](reports/reviews/input-sensitivity.md) and [validation-only JetClass check](docs/datasets.md#jetclass-validation-data) have separate scopes.


The [QG follow-up](reports/reviews/qg-comparison.md) uses a separate run ID and preserves the paused B5a state. Publish the new validation selection before testing. The [generator shift](reports/reviews/generator-plan.md) changes only the evaluation simulation. Require a verified replay of Pythia outputs, keep thresholds and temperatures fixed, and exclude Herwig data from training or selection.

The [early Top training comparison](reports/reviews/early-factorial-plan.md) is a separate, validation-only test of component effects during learning. Follow the [fixed order](reports/reviews/early-factorial.md) without choosing cells by outcome. Keep all examples and zero multipliers with the matching weights. Use the [dedicated command](scripts/audit_factorial.py) for these fits.

The [Top source sensitivity](reports/reviews/top-source-overlap.md) detects repeated truth momenta beyond identical inputs. Keep training, calibration and checkpoint selection separate from this reanalysis. The [group flags](results/README.md#top-source-matches), split tag and generator truth are for auditing only.

The [full-budget protocol](reports/reviews/full-ablation-plan.md) is distinct from the early factorial experiment. The [first A3-Reg log](results/_partial_top.json) gives separate training and validation endpoints. The [second attempt](results/_partial_top_followup.json) has no recorded validation. Neither a final A3-Reg result nor an A1-Reg benchmark is available. Preserve both records and the existing checkpoint IDs.

The [CPU validation sample](reports/reviews/validation-sample-plan.md) checks fixed examples from the released benchmark models. Keep [raw score mismatches](results/_validation_sample.json) separate from changed predictions and from full-panel metric calculations. See the [independent review](reports/reviews/independent-2026-12-29.md) before attributing a difference to the architecture.

## Files

- [Pipeline](src/collider_ml/pipeline.py), [data](src/collider_ml/data/), [models](src/collider_ml/models/), [training](src/collider_ml/training/), [evaluation](src/collider_ml/evaluation/) and [local monitor](src/collider_ml/dashboard/) implement the research workflow. [YAML recipes](configs/) include deferred variants.
- [Scripts](scripts/) launch fits, evaluation, source checks, frozen-array replay, publication and Hugging Face uploads. [Tests](tests/) include analytic examples, upstream parity, CUDA, resume and publication checks. Tests cannot establish the absence of leakage.
- [Results](results/README.md) include immutable historical measurements and separate corrections. [Logs](reports/progress.md) are local. Compact telemetry and pinned release identifiers are in [provenance](results/_provenance.json).
- The [CPU audit](reports/reviews/cpu-audit.md) distinguishes independent calculations from checks of recorded metadata. Follow the [CPU instructions](docs/reproducibility.md#independent-cpu-checks) for verification without fitting or running a model. Compare binary logits before rounding probabilities. Distinguish all jets that pass the classifier cut from the [in-range histogram counts](reports/reviews/score-conventions.md). Keep [restarted traces](tests/explorer_science.cjs) in recorded order.
- [Reports](reports/) hold the [original protocol](reports/preregistration.md), [plan](reports/plan.md), [experiments](reports/experiments/), [reviews](reports/reviews/), [summary](reports/summary.md) and [paper](reports/paper.pdf). [LaTeX source](paper/main.tex), [publication code](src/collider_ml/publication/), [explorer](site/) and [documentation](docs/) are tracked. [Pages](https://burnycoder.github.io/collider-physics-machine-learning/) serves the static analysis, separate from the local monitor.

The [post hoc controls](reports/reviews/validation-control-protocol.md) use a separate [validation-only command](scripts/validation_control.py). Keep assessment outside selection and use the registered endpoint on every trajectory. Preserve the [original and follow-up evidence](results/README.md) separately.


## Non-negotiable engineering and scientific rules

1. Keep measured numbers in results files. Regenerate tables, figures, README sections, paper and explorer data with `uv run --frozen python scripts/regenerate_all.py`. Do not edit generated measurements by hand. Validate the [reproduction procedure](docs/reproducibility.md).
2. Default to FP32 for Track 1 and use gradient accumulation for a target allocation of at most 5.2 GB. Treat this as a resource goal. Measure peak and reserved memory separately. [The precision study, §2.2](https://arxiv.org/pdf/2608.02735) motivates checking reduced precision in each setup.
3. Use validation only for tuning, stopping and checkpoint selection. Freeze the protocol and evaluate test once per checkpoint. Reanalysis must be identified separately. Check *all* splits before training. The [historical Top overlaps](docs/datasets.md) and shared evaluation history preclude a blanket claim of disjointness.
4. Reuse upstream `lgatr`, `lloca`, [tagging-guide](https://github.com/heidelberg-hepml/tagging-guide) and OmniLearned components wherever practical. Document and test deviations. A wrapper is not evidence that a complete upstream recipe was reproduced.
5. Keep datasets and weights outside Git, configured through `.env`. See [the example](.env.example). Never commit credentials or local environment files. Preserve frozen results and use new run IDs.
6. Commit functional units on feature branches, open pull requests and merge verified changes into `main`. Preserve negative results, historical context and visualizations.
