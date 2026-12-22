# Independent reanalysis plan

The starting point is [cdb1a05](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/cdb1a05).
The [registered tests](../preregistration.md) predate the results. **This audit is post hoc.**
The reported outcomes, control failure and train/test overlap were already visible when
choosing these checks. No new training, checkpoint selection or test inference is needed.

1. Compare the source files against [Top](https://zenodo.org/records/2603256)
   and [QG](https://zenodo.org/records/3164691) checksums. Reconstruct labels,
   momenta and QG features and check row order against the cached data. Compare
   unordered constituent four-momenta across **all** splits and within each split,
   both as stored and rounded to four decimal places in GeV. Count affected rows,
   conflicts and repeats. Use all particles for matching. Examine the effect of
   the input cap separately. Without event identifiers this cannot rule out related
   events, near duplicates, or pretraining overlap.
2. Keep the published test results and the old train-only exclusion. Additionally
   exclude every test jet matching train **or validation** at the rounded precision,
   keeping only the first test copy. Apply the mask to the feature source for the
   feature permutation. Fit the temperature on validation only, checking the recorded
   fit, and repeat calibration on unique validation rows excluding train matches.
   The selected models cannot be retroactively blinded to earlier validation or test use.
3. Verify all archived binary endpoints from saved labels and logits, with a second
   implementation using ranks, signal order statistics and stable log losses.
   Check examples, checkpoint selection, training logs and mass diagnostics. Never
   pair runs on matching labels alone. Verify archive identities and document any
   missing original row identifiers or bindings to weights.
4. Report signed observed differences (M2v3 minus comparator) and two-sided
   95% percentile intervals, resampling positive and negative jets separately
   and using the same rows for both models, 2,000 replicates with seed 42.
   Include raw NLL, calibrated NLL, accuracy, ROC AUC, R50 and R30 on the full
   and filtered samples. Include B1, B2 and M2v2. Reproduce the original
   bootstrap where possible. These intervals condition on fixed training runs
   and fitted temperatures. They cannot establish across-seed effects.
5. Apply the registered control bands literally. Check the shuffle operation,
   residual label association, validation selection and feature permutation.
   Do not infer the cause of an anomalous control from test performance alone.
   For each hypothesis check prerequisites before applying a decision rule.
   Report missing contrasts as untested. Do not select a new primary endpoint.

Use the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist),
[Lones](https://arxiv.org/abs/2108.02497) and the original papers and releases
for methodology and reporting. Historical documents are records of their time.
