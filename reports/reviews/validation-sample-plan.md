# CPU check of selected validation predictions

This is a new post hoc reproducibility check. Freeze this plan and [script](../../scripts/check_validation_sample.py) before running inference. The question is whether released weights and current preprocessing reproduce both uncalibrated scores (logits) for these specific archived examples.

## Sample and identity

- Cover the seven distinct [original releases](../../results/_provenance.json) M2v3, B2, B1, M2v2, C2, C1a and M4a, plus the [QG slim follow-up](../../results/qg_followup/fit.json). C1b reuses M2v2 and permutes test inputs only. Exclude it, partial runs, validation-only studies and simulation shifts.
- Use one FP32 CPU batch per model with eight validation jets at zero-based indices `floor(j × (N − 1) / 7)` for `j = 0,…,7` and validation size `N`. Reuse the same indices within each dataset. No selection by label, length or score. No test inference, fitting, calibration or new parameter selection.
- Require the recipe settings, weight hashes and prediction file hashes to agree with the release records. Match every validation label and the digest of all ordered inputs, including the 128-particle cap and QG particle features, to the [Top](../../results/controls/inputs.json) or [QG](../../results/qg_followup/inputs.json) reference. Check stored indices and checkpoint identity for QG slim. The [older archives](../../results/frozen/manifest.json) lack contemporaneous row IDs and checkpoint hashes. Their match is positional and cannot rule out within-class permutations. Stop on identity failure or nonfinite scores. Report any gaps without substituting rows.

## Interpretation

Record each pair of scores and exact numerical equality. Flag a row if either logit differs by more than `1e-5 + 1.3e-6 × |archived logit|`, following [PyTorch's FP32 comparison defaults](https://docs.pytorch.org/docs/2.11/testing.html#torch.testing.assert_close). Any flag falsifies agreement at that tolerance for this sample. Compare decisions separately using class 1 for a nonnegative difference of logit 1 minus logit 0. Report maximum absolute changes in logits, margin and uncalibrated class 1 probability, computed in float64.

An exceedance or class change calls for investigation. [Platform and batching differences](https://docs.pytorch.org/docs/2.11/notes/numerical_accuracy.html) can change arithmetic. The tolerance is a diagnostic, not a threshold for physics significance or proof of a defect. Even complete agreement covers only these examples, with no estimate of mismatch prevalence, training reproducibility or test performance.

## Reproduce

Use the [project environment](../../docs/reproducibility.md#environment) and validation CSR files under `DATA_DIR`. With pinned Hub downloads, run the following in PowerShell. For offline use append `--archive PATH --slim-weights FILE`, where PATH contains each original run's `config.yaml` and `model_weights.pt` under its run ID and FILE is the QG slim tensor file.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:MPLBACKEND = 'Agg'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
uv run --frozen python scripts/check_validation_sample.py --out tmp/validation-sample.json
```

The script refuses to overwrite a saved check. Use a fresh path for each comparison.
