# Reproducing the study

## Choose a question first

* **Do the paper and explorer agree with the archived evidence?** Rebuild the publication.
* **Do the reported differences follow from the logits?** Replay the scores and uncertainty.
* **Were those the right rows?** Reconstruct the public data and overlap masks.
* **Can the training be repeated?** Run a new replication with a distinct ID. Older optimizer states, original RNG positions, local logs and screening histories have different availability. See [provenance](../results/README.md) and [the review](../reports/reviews/independent-review.md).

## Environment

Use PowerShell from a checkout. [uv](https://docs.astral.sh/uv/) creates a project-local virtual environment. Set absolute storage paths in `.env` before data preparation or running a model. Keep credentials outside Git. Existing shell variables override the file. The paper requires `pdflatex` and `bibtex` on PATH.

```powershell
git clone https://github.com/BurnyCoder/collider-physics-machine-learning.git
Set-Location collider-physics-machine-learning
git rev-parse HEAD
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv sync --frozen
uv run --frozen python -VV
uv run --frozen python -m torch.utils.collect_env
```

[Project metadata](../pyproject.toml) and the [lock](../uv.lock) specify Python 3.12, PyTorch 2.11.0 with the CUDA 12.8 wheel index, lgatr and lloca 2.0.0, pytorch-optimizer 4.1.1, [OmniLearned at 25a02b9](https://github.com/ViniciusMikuni/OmniLearned/tree/25a02b94583206f1ee12add7c3f75027d45310e9), NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.10.0. These are replication pins. A lock file alone cannot prove the versions active during every past run. CPU replay still needs compatible Python wheels. Full training used a local NVIDIA laptop GPU. [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) limits comparisons across devices and versions.

## Rebuild tables, plots, reports, cards and paper

```powershell
uv run --frozen python scripts/regenerate_all.py
uv run --frozen python -m http.server 8080 --bind 127.0.0.1 --directory site
```

Open [localhost](http://127.0.0.1:8080/) or [the public explorer](https://burnycoder.github.io/collider-physics-machine-learning/). Use `--skip-pdf` if TeX is unavailable. The [publication code](../src/collider_ml/publication/) reads the repository's [results directory](../results/), checks the frozen evidence, formats the same rows for the README, reports, [paper](../reports/paper.pdf) and static site, and renders the scientific plots. It performs no training, data preparation, model evaluation or network publication. Screenshots are captures. Literature rows cite their original sources and historical screening entries retain their evidence labels. The historical [preregistration](../reports/preregistration.md) and raw result files remain records of what was written at the time. Rebuilds can differ in font rendering, TeX versions and binary metadata.

## Recalculate metrics on CPU

```powershell
uv run --frozen python scripts/audit_scores.py
uv run --frozen python scripts/regenerate_all.py
git diff --stat
```

[Independent score replay](../scripts/audit_scores.py) uses the [frozen arrays](../results/frozen/README.md) included in Git. It checks validation and test scores, permutation alignment, mass diagnostics and examples, refits temperatures, and recomputes paired intervals for the complete and filtered panels. It writes [the score audit](../results/_score_audit.json). The original raw rows stay intact. Run at the repository root with the documented environment. Compare floating-point numbers at the precision reported, particularly optimizer fits. This step takes minutes on a laptop.

For a separate check of the pipeline bootstrap, use a scratch destination. The historical comparison file includes bootstrap means and a positive-draw fraction. Use the observed differences from the score audit for effect estimates. The fraction is not a p-value.

```powershell
$replay = Join-Path (Get-Location) ("tmp/replay-" + [guid]::NewGuid())
New-Item $replay -ItemType Directory | Out-Null
Copy-Item results/*.json -Destination $replay
Copy-Item results/frozen -Recurse -Destination $replay
$previous = $env:RESULTS_DIR
try {
    $env:RESULTS_DIR = $replay
    uv run --frozen python scripts/compute_paired_bootstraps.py
} finally {
    $env:RESULTS_DIR = $previous
}
```

## Rebuild split evidence from Zenodo

The [dataset guide](datasets.md) explains the class labels, local file split, conversion and fingerprint limitations. The following retrieves the public data under `DATA_DIR` if missing. Allow space for both raw data and compressed sparse row (CSR) arrays. A CSR index gives the range of particles for each jet. Run in a separate clean checkout when comparing against the archived masks, since the split audit writes masks and a new audit summary there.

```powershell
uv run --frozen python -c "from collider_ml.utils import load_project_env; from collider_ml.data.download import prepare_top_dataset, prepare_qg_exp_dataset; path=load_project_env()['DATA_DIR']; prepare_top_dataset(path); prepare_qg_exp_dataset(path)"
uv run --frozen python scripts/audit_splits.py
uv run --frozen python scripts/audit_scores.py
```

The [independent reader](../scripts/audit_splits.py) requires connectivity to Zenodo for the release checksums even with a populated cache. It verifies all raw files and compares the converted momenta, labels and particle features before computing overlap. See [split evidence](../results/_split_audit.json). Do not treat checksums as proof of statistically independent events.

## Check the physical inputs and conditional AUC

The [analysis plan](../reports/reviews/input-sensitivity-plan.md) preceded these calculations on already observed data. The [full report](../reports/reviews/input-sensitivity.md) includes the later check on pairs whose constituents have nonnegative squared mass. The source scan needs all six Top and QG caches. It uses CPU tensors to run only the pair-feature formula. The conditional analysis can also run from the committed [physical check](../results/_input_domain.json), [panel masks](../results/frozen/README.md) and [scores](../results/_score_audit.json) alone.

```powershell
uv run --frozen python scripts/audit_input_domain.py
uv run --frozen python scripts/audit_conditional.py
uv run --frozen python scripts/regenerate_all.py
```

For an independent implementation, install [R](https://cran.r-project.org/) and [pROC](https://cran.r-project.org/package=pROC). The R verification is optional for routine regeneration. It rebuilds the bin membership and class counts, fixes the score direction, evaluates each AUC and its [DeLong variance](https://pubmed.ncbi.nlm.nih.gov/3203132/) and compares every estimate with Python. The intermediate TSVs contain per-jet results and are ignored by Git. The aggregate verification file records the pROC version actually used. Rerunning the check may give slightly different rounding on another system.

```powershell
uv run --frozen python scripts/audit_conditional.py --reference-dir tmp/auc
Rscript --vanilla scripts/verify_auc.R tmp/auc
Copy-Item -LiteralPath tmp/auc/verified.tsv -Destination results/_auc_crosscheck.tsv
uv run --frozen python scripts/regenerate_all.py
```

To recheck the [mass diagnostics](../reports/reviews/input-sensitivity.md#can-unrelated-code-reproduce-the-mass-diagnostics) on CPU, use the optional [dcor](https://dcor.readthedocs.io/en/latest/) reference package. Disabling Numba compilation avoids cache path problems on Windows. The separate script reads the frozen arrays and compares all fields to [the corrected measurements](../results/_score_audit.json) before it writes [the verification record](../results/_mass_crosscheck.json). The routine report build only needs the record.

```powershell
$previous = $env:NUMBA_DISABLE_JIT
try {
    $env:NUMBA_DISABLE_JIT = "1"
    uv run --frozen --with dcor==0.7 python scripts/audit_mass.py
} finally {
    $env:NUMBA_DISABLE_JIT = $previous
}
```


## Check JetClass validation data

The optional [source verification](../scripts/audit_jetclass.py) reads only the [official validation archive](https://zenodo.org/records/6619768), builds or checks the [local subset](datasets.md#jetclass-validation-data) and writes [the verification results](../results/_jetclass_audit.json). It does not evaluate a tagger. Choose a healthy volume with room for both the archive and the uncompressed cache. A preexisting cache requires its matching raw archive. To avoid replacing an incompatible file, use a fresh data root. The following uses space in the checkout.

```powershell
$previous = $env:DATA_DIR
try {
    $env:DATA_DIR = Join-Path (Get-Location) "tmp/jetclass-check"
    uv run --frozen python scripts/audit_jetclass.py
} finally {
    $env:DATA_DIR = $previous
}
```

The archive must match the MD5 digest in the [Zenodo metadata](https://zenodo.org/api/records/6619768). A write failure interrupted local staging. The recorded result uses a verified copy on a separate volume. The validation data pass gives no evidence about the other splits.


## Reuse the released models

The [card manifest](../reports/model-cards/manifest.json) maps the [collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb) to immutable weight revisions. After the cache preparation above, try a validation jet or check the live cards without uploading anything.

```powershell
uv run --frozen python -c "from collider_ml.release import validation_example; print(validation_example('M2v3'))"
uv run --frozen python scripts/upload_hf.py --verify-cards
```

[The loader](../src/collider_ml/release.py) supports M2v3, B2, B1, M2v2, M4a, C2 and C1a. Use `load_release('B2')` for the model and configuration without reading any jet data. C1b used M2v2 on reordered inputs. The validation example is a CPU forward pass and may differ numerically from batched GPU inference. Weight-only files omit optimizer and random number generator state. See [Hub downloads](https://huggingface.co/docs/huggingface_hub/guides/download) and [PyTorch serialization](https://docs.pytorch.org/docs/stable/notes/serialization.html).

For maintainers, [the uploader](../scripts/upload_hf.py) separates `--cards-only` from `--run-id ... --checkpoint .../best.pt --result ...json`. The latter is for a trusted new binary run with its prediction archive beside the checkpoint. It checks row order, metric agreement, examples, the selection step and file digests. It refuses to overwrite an existing model repository. Never supply an untrusted full training checkpoint. The old records predate these digests and remain available through their pinned releases. [Atomic commits](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.create_commit) · [Card format](https://huggingface.co/docs/hub/model-cards)

## Verify the weights against the frozen outputs

The [Hub mirror](https://huggingface.co/datasets/BurnyCoder/collider-ml-reproduction) contains the study under `study/` and a scores CSV derived from the [score replay](../results/_score_audit.json). The [mirror script](../scripts/publish_study.py) verifies the files against the public GitHub revision with `uv run --frozen python scripts/publish_study.py` from an up-to-date main checkout. Maintainers can add `--publish` to mirror committed research files. No local logs, unpublished working files or training state enter that snapshot. See [dataset configuration](https://huggingface.co/docs/hub/datasets-manual-configuration).

The [follow-up protocol](../reports/reviews/validation-control-protocol.md) specifies a separate check of already released predictions. It requires the public weights, the source-verified validation and test caches, and substantial computation. It does not choose a checkpoint or recompute a test leaderboard. [Replay script](../scripts/audit_release.py) · [Errors and boost calculations](../src/collider_ml/evaluation/reproduction.py)

```powershell
uv run --frozen python scripts/audit_release.py --out tmp/replayed-weights
```

By default this uses CUDA with TF32 disabled and the original evaluation batch size for each run. The same code supports `--device cpu`, which changes numerical kernels and disables graph replay. To select a subset use `--keys M2v3 B2`. For offline use supply `--archive PATH` containing the verified Hub files in subfolders named by original run ID. The script compares the two raw logits before any temperature scaling, withholding row IDs and labels from the classifier. For each split the saved `*_rows` array indexes every changed pair, with the replacement values in `*_logits`. Unchanged rows are recoverable from the original arrays. Boost stacks, where applicable, use the order in the protocol, an event axis and the two logits. JSON also contains readout results, numerical differences, execution context and hashes. The FP64 sweep promotes the inputs and checkpoint tensors. It cannot restore information already lost to rounding.

## Reproduce the shuffled training label diagnostic

The [fixed design](../reports/reviews/validation-control-protocol.md) specifies each seed pair and stopping point. [Array definitions](../results/controls/README.md) describe the ordering, exclusions and score conventions. Use the independent analysis once the corresponding records have been released. This command checks the row assignment, selection, individual examples, point estimates, randomizations and conditional intervals. It runs on CPU and requires no original jet files. Add `--cell 1` to check one record.

```powershell
uv run --frozen python scripts/validation_control.py --recompute
```

For a fresh replication, obtain the Top training and validation files and their CSR conversions as described above. Verify them against the public checksums and the frozen input definitions. This step reads only training and validation data. The command checks any existing input archive rather than replacing it with a different one.

```powershell
uv run --frozen python scripts/verify_control_inputs.py
```

Use separate storage to preserve historical optimizer state. The following PowerShell example runs the first cell of the [schedule](../reports/reviews/validation-control-protocol.md). Repeat in order for the remaining cells, in the same directories. Before assessing a cell, preserve its selection record and weight hashes. The assessment command refuses to overwrite an existing outcome. Repeating an interrupted fit resumes its local checkpoint under the same settings. Only load trusted local optimizer state.

```powershell
$env:CHECKPOINT_DIR = "$PWD/tmp/replication/weights"
$env:LOGS_DIR = "$PWD/tmp/replication/logs"
$run = 1
uv run --frozen python scripts/validation_control.py --fit --cell $run --out tmp/replication/results
uv run --frozen python scripts/validation_control.py --assess --cell $run --out tmp/replication/results
uv run --frozen python scripts/validation_control.py --recompute --cell $run --out tmp/replication/results
```

The [fit and assessment paths](../src/collider_ml/training/control_fit.py) use CUDA, FP32, disabled TF32, the C1a recipe, verified row order and fixed random seeds. No benchmark evaluation is invoked. The original training source and the corrected derivative differ. A recorded seed alone cannot ensure identical floating-point execution. [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) · [Synthetic pipeline test](../tests/test_control_pipeline.py) · [CPU analysis](../src/collider_ml/evaluation/controls.py)


## Reading the training monitor

Run `uv run --frozen uvicorn collider_ml.dashboard.server:app --host 127.0.0.1 --port 8765` and open [the local view](http://127.0.0.1:8765). A clean checkout has no live logs. Start a smoke test in another terminal to populate the view or point `LOGS_DIR` at existing run files. Keep this server local. Its [API](../src/collider_ml/dashboard/server.py) exposes log tails and results. The [public explorer](https://burnycoder.github.io/collider-physics-machine-learning/) instead reads a generated snapshot.

The [display](../src/collider_ml/dashboard/static/monitor.js) polls the latest entries. A result on disk can predate today's session. Training and validation points can come from different steps. Runs can resume from earlier steps, so the plotted trace breaks when the step counter goes backwards. Axis limits adapt to the displayed data. Sparse validation rows get priority when reducing long series. Each logged training loss reflects a single accumulated update. The historical learning rate is the next scheduled rate, while new logs report the rate applied. Validation jets are early examples within class. They can differ from [test examples](../reports/experiments/experiments.md). Only the stored particle subset appears. The two angular axes have equal scale.

[GPU peak allocation](https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.max_memory_allocated.html) measures live tensor memory at its process peak. [Reserved memory](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) includes the allocator cache. [Host RAM](https://psutil.readthedocs.io/en/latest/) is system-wide. Values use GiB. The [gradient ratio](../src/collider_ml/training/optimizers.py) compares the lower medians of post-clipping spectral norms of selected vector and scalar projection gradients. The old PFN placeholder for an absent ratio is suppressed. No fixed device-wide memory cap or live process detection is implied.

## Training, evaluation and restart

```powershell
uv run --frozen pytest -q
uv run --frozen ruff check src tests scripts
uv run --frozen python scripts/train.py --config configs/smoke_track1.yaml --run-id local_smoke
```

The suite includes synthetic training. The smoke configuration is a software check. Its scores have no benchmark interpretation. [Run recipes](../reports/runs.md) link the completed, paused and planned cells. For example, the following are separate new fits with automatic validation selection and subsequent test evaluation. A run can take hours. Reserve unseen evaluation data before using results to design another model.

```powershell
uv run --frozen python scripts/train.py --config configs/t1_m2_c3_top_muon_reg.yaml --run-id replication_m2v3_s42
uv run --frozen python scripts/train.py --config configs/t1_m4a_qg_exp.yaml --run-id replication_m4a_s42
```

[The pipeline](../src/collider_ml/pipeline.py) reads YAML, prepares data, builds the network and optimizer, applies a warm-up and cosine schedule, checkpoints on validation ROC AUC, restores the selected model, fits temperature on validation, and evaluates on test. `CHECKPOINT_DIR/<run-id>` contains training state and optional prediction archives. `RESULTS_DIR/<run-id>.json` records metrics, configuration and examples. `LOGS_DIR` receives logs and telemetry. Use a fresh ID for a different recipe or seed. A real result already on disk blocks a second write. For a trusted full training checkpoint **without an existing evaluation**, use the matching configuration and run ID with `scripts/evaluate.py --config ... --run-id ... --checkpoint .../best.pt`. A plain Hub state dictionary requires the model builder and `load_state_dict`, as shown on the [model cards](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb). Never load untrusted pickled training state.

The [evaluation checks](../tests/test_frozen_source.py) compare the declared run, selected step and training recipe hash including the ordered training and validation inputs. For original releases lacking that hash, the fallback requires the original YAML content, selected step and the exact local file digest in the [provenance record](../results/_provenance.json). Those full-state hashes were measured during this audit and cannot certify the original training order. To reproduce the releases on another machine use the [tensor-only replay](../scripts/audit_release.py). A file hash detects substitution relative to a trusted record. It does not make deserializing an unknown training checkpoint safe.

The [planned reflection comparison](../configs/t2_b1_top_omni_s_tta.yaml) is evaluation only. It references the [unaugmented recipe](../configs/t2_b1_top_omni_s.yaml) and expects its selected `best.pt` under `CHECKPOINT_DIR`. The two recipes share training settings. No additional fit is performed by `uv run --frozen python scripts/evaluate.py --config configs/t2_b1_top_omni_s_tta.yaml`. For the proposed adapter, training-time validation also uses the original view before any reflection averaging at final evaluation. Passing the test-input permutation recipe selects the M2v2 source, with an explicit `--checkpoint` taking precedence over the historical local path. These interventions need their own result IDs.

Repeat a training command after interruption to continue from `latest.pt`. `--no-resume` starts fresh and can replace training state, so use a new ID. New checkpoints store a recipe and ordered-data identity, RNG state and iterator position. [Restart tests](../tests/test_resume_order.py) exercise CPU dropout, batch order and recovery. No exact GPU replay is assumed. Historical checkpoints lack some of these fields. M1 changed accumulation across training segments and M2v2 resumed with an older sampler path. Their original trajectories cannot be recreated from a seed alone. Leave paused runs untouched when reproducing the paper.

## Provenance and monitoring

[Audit provenance](../scripts/audit_provenance.py) compares the original local best/latest checkpoints and training telemetry with [pinned Hub revisions](../results/_provenance.json). It requires the original training machine's trusted local state, not included in the repository. The public record includes selected validation events, sampled losses, restart steps and file hashes. It lacks raw per-batch history, most screening outputs and proof of original archive creation time. The [frozen manifest](../results/frozen/manifest.json) binds the recovered arrays at review time.

```powershell
uv run --frozen uvicorn collider_ml.dashboard.server:app --host 127.0.0.1 --port 8765
```

Open the [local monitor](http://127.0.0.1:8765/) from the training machine. It reads logs in a separate process. A checkout without logs cannot show live model activity. Allocated and reserved memory come from PyTorch. CPU utilization and RAM samples are system-wide. See [telemetry definitions](../src/collider_ml/utils.py) and [the run ledger](../reports/progress.md).
