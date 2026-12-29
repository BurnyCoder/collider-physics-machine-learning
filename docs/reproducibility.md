# Reproducing the study

## Choose a question first

For **CPU inference on fixed validation jets**, use the [sample protocol and command](../reports/reviews/validation-sample-plan.md). The [paired scores](../results/_validation_sample.json) include numerical discrepancies. Rebuilding the publication checks the sample against archived scores and recomputes the summary without running the networks. Replaying a checkpoint also requires its exact weights and validation inputs. The [review](../reports/reviews/independent-2026-12-29.md) explains what this can verify.

* **Do the paper and explorer agree with the archived evidence?** Rebuild the publication.
* **Do the reported differences follow from the logits?** Replay the scores and uncertainty.
* **Were those the right rows?** Reconstruct the public data and overlap masks.
* **Can the training be repeated?** Run a new replication with a distinct ID. Older optimizer states, original RNG positions, local logs and screening histories have different availability. See [provenance](../results/README.md) and [the review](../reports/reviews/independent-review.md).

**Clean checkout check.** Starting at [a7a1fc7](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/a7a1fc7), we cloned the public repository, created a fresh local environment with `uv sync --frozen`, hid CUDA, pointed data and weight paths at absent directories and used `uv run --offline --frozen python` for each of [validation-control recomputation](../scripts/validation_control.py) with `--recompute`, [score analysis](../scripts/audit_scores.py) and [publication](../scripts/regenerate_all.py). The control checks passed. The score JSON agreed after Git line-ending normalization. Windows initially emitted CRLF, now covered by a [byte-level test](../tests/test_evidence.py). The rendered figures, TeX, Markdown, site data and PDF had no Git diff. Installation needed network access and the machine already had a TeX installation. This checks analysis on one Windows system. It does not reconstruct the historical training environment.

We repeated that offline check at [3945682](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/3945682) with a new shallow checkout and an environment installed from the local uv cache. We added [the readout calculations](../scripts/audit_probes.py) between scoring and publication. All four commands exited successfully. Git reported a clean checkout after the rebuild, including the score JSON and PDF. This exercise used archived representations and checked observables. It did not rerun the FastJet calculation or read private weights or source datasets.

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

After a new release, refresh the page. A cached copy of the HTML can still show an earlier release. The [builder](../src/collider_ml/publication/data.py) gives the script, stylesheet and results a shared [version in the URL](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Caching#cache_busting). The explorer requests the same file linked by **Explorer data** at the bottom of the page. For an exact snapshot, check out the desired commit and serve its whole [site directory](../site/).

## Independent CPU checks

For a check using only recorded predictions, start in a full Git checkout with the locked environment. The [publication comparison](../scripts/verify_cpu_publication.py) needs the [starting tree](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/afce6a3e73802e051371add6630ac706d6e9445e) in local history. The [score calculation](../scripts/verify_cpu_metrics.py) works without Git history and imports no classifier. See the [coverage and limitations](../reports/reviews/cpu-audit.md) before using its output.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:MPLBACKEND = 'Agg'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
uv run --frozen python scripts/verify_cpu_metrics.py
uv run --frozen python scripts/regenerate_all.py
uv run --frozen python scripts/verify_cpu_publication.py --index
uv run --frozen python -m pytest -q '@reports/reviews/cpu-tests.txt'
node --test tests/monitor_geometry.cjs tests/explorer_science.cjs
git diff --stat
```

The [CUDA visibility setting](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html) hides CUDA devices from PyTorch. The publication command writes generated files, including the [comparison of score conventions and mass histogram counts](../reports/reviews/score-conventions.md). For the Markdown index, search `tmp/claim-locations.tsv` by file, heading or phrase. Nearby links are leads for source inspection. To regenerate the [baseline inventory](../reports/reviews/cpu-coverage.tsv), add `--inventory` to the publication comparison.

The [selected Python tests](../reports/reviews/cpu-tests.txt) use [pytest's argument file](https://docs.pytest.org/en/stable/how-to/usage.html#read-arguments-from-file). Keep the quotes around the filename in PowerShell. The [monitor](../tests/monitor_geometry.cjs) and [explorer](../tests/explorer_science.cjs) checks use [Node's test runner](https://nodejs.org/api/test.html). The full Python suite includes model execution. The raw source reconstruction, readout fitting and weight replay procedures below are separate tasks.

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


## Check interval simulation and design sensitivity

The [simulation](../reports/reviews/precision.md) needs the frozen arrays and the independent [R power solution](../results/_power_reference.tsv). Reuse the committed R result or rerun [the short R script](../scripts/verify_power.R) with base R. It requests both rejection tails with `strict = TRUE`. The Python calculation uses the noncentral F distribution for the square of the t statistic and cross-checks the answer in statsmodels. It logs each completed simulation block. Worker count affects scheduling only. Results include all paired differences in arrays indexed by block, replicate, comparator and metric, in the order given by [the metadata](../results/_precision.json).

```powershell
# Optional independent solution for the seed-count illustration
Rscript --vanilla scripts/verify_power.R results/_power_reference.tsv
# Recompute the fixed simulation on CPU, comparing with the original measurements
uv run --frozen --with statsmodels==0.15.0 python scripts/audit_precision.py --workers 2
uv run --frozen python scripts/regenerate_all.py
```

To keep a second copy, append `--out tmp/precision-check` to the audit command and compare that directory with [the published draws](../results/_precision_draws.npz). The study generator reads the version under `results/`.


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

To update the original cards a second time, inspect the remote changes first. Use `--cards-only --previous-source <commit>` with the full Git SHA of the reviewed [manifest](../reports/model-cards/manifest.json) whose cards currently appear on the Hub. This command checks that revision is an ancestor, checks every weight release and rejects intervening edits that differ from both the old and new card digests. It binds the write to the current Hub parent and verifies every non-card file against the original model. To verify without writing, run `--verify-cards`.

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


### Verify the assignment and all validation states

The [independent check](../reports/reviews/control-replay-plan.md) uses the unmodified Top training and validation CSR files, the saved row IDs and a single [control release](https://huggingface.co/BurnyCoder/collider-ml-validation-controls). The command only reads trainer inputs, runs differentiation and evaluation and writes diagnostics in a separate directory. It does not update weights. For a first verification before a report exists, supply the immutable revision of the release after all assessments. For a repeat use the recorded revision.

```powershell
$revision = (Get-Content -Raw results/controls/replay.json | ConvertFrom-Json).revision
uv run --frozen python scripts/audit_controls.py --revision $revision --out tmp/control-replay
```

Compare the saved state hashes and logged first step with the [independent calculations](../src/collider_ml/evaluation/control_replay.py). Each result stores the two eager counterfactuals and the full logit, probability, AUC and decision comparisons. The companion `replay.npz` uses keys `{run}-{panel}-{step}-rows` and `{run}-{panel}-{step}-logits` for changed rows. To reconstruct a replay, replace the listed rows at that step in the original [control archive](../results/controls/README.md) with the corresponding two logits. The [publication check](../src/collider_ml/publication/control_check.py) verifies the reconstructed arrays and recalculates both AUCs. Empty replacement arrays indicate that no values changed. Hardware, timing and floating-point order may differ. The exact numerical check is local to the stated implementation and batches.

## Check the substructure targets and linear readouts

The [methods check](../reports/reviews/probe-sensitivity.md) uses the historical Top and QG validation and test prefixes, with controls on the same retained jets. It never trains a classifier. Recreating the frozen encoder features needs the original CSR data. Fitting the auxiliary regressions from archived matrices needs only the Git files. The [plan](../reports/reviews/probe-check-plan.md) names the fixed penalty, prefix lengths, masks, targets and resampling scheme.

### Reference observables from the source jets

[FastJet contrib](https://fastjet.fr/contrib/) is used through its C++ interface. The following example matches the checked x86-64 Ubuntu build with g++, curl, unzip and [this wheel](https://pypi.org/project/fastjet/3.5.3.0/). Use Bash in the project root on Linux or in WSL. Only headers and shared libraries are needed. The executable checks the azimuth branch cut, normalized distance and scaling at startup.

```bash
set -eu
mkdir -p tmp/fj
curl --fail --location 'https://files.pythonhosted.org/packages/22/be/84e2f1d8cd5e0cb2cd7ce056a785cbb280bf1820f58c3d26966427cb62a3/fastjet-3.5.3.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl' -o tmp/fj/lib.whl
echo '111dc2620d57648ea52534604f1efa3f116330c040b3836c6b2b51d2f67f5b82  tmp/fj/lib.whl' | sha256sum -c -
unzip -q -o tmp/fj/lib.whl -d tmp/fj
base=$PWD/tmp/fj/fastjet
g++ -std=c++17 -Wall -Wextra -O2 -I"$base/include" scripts/fastjet_tau.cc \
  -L"$base/lib64" -Wl,-rpath,"$base/lib64" -lfastjetcontribfragile \
  -lfastjettools -lfastjet -o tmp/fj/fastjet_tau
```

From the same repository root, run the following in PowerShell. On native Linux omit `--wsl Ubuntu`. Compare `tmp/probe-check/observables.json` with [the reference](../results/probes/observables.json). Report any discrepancy before using that build. The [input checks](../scripts/audit_observables.py) use the ordered CSR hashes. The program does no jet finding before computing candidate axes.

```powershell
uv run --frozen python scripts/audit_observables.py --wsl Ubuntu --fastjet tmp/fj/fastjet_tau --out tmp/probe-check
```

### Recreate or check the frozen readouts

The first command below replays all taggers with archived probes on their full original panels and exports just the matrices for the observable prefixes. The second runs the [comparison](../scripts/audit_probes.py) with the archived local and FastJet measurements. The two commands accept the same subset of model keys. Preserve the two separate output directories and use new ones for a different build. Running the final command alone verifies the alternative fits, test predictions and conditional intervals from the published matrices for the named model. For other public records replace `M2v3` with the respective model key. Use a key only once its [matrices and readout record](../results/probes/) are available.

```powershell
uv run --frozen python scripts/audit_release.py --keys M2v3 B2 B1 M2v2 C2 M4a --feature-dir tmp/probe-features --out tmp/probe-replay
uv run --frozen python scripts/audit_probes.py --keys M2v3 B2 B1 M2v2 C2 M4a --receipts tmp/probe-replay --out tmp/probe-features
uv run --frozen python scripts/audit_probes.py --keys M2v3
```

The two historical global-token readouts use the same numerical design matrix. The [export](../scripts/audit_release.py) checks equality before retaining a single copy. Any change in input order or classifier logits requires investigation before refitting. The validation scaler and coefficients cannot consume test targets. Changing held-out truth in a [synthetic test](../tests/test_probe_check.py) checks this explicitly.

## Reading the training monitor

The [historical records and new logs](../reports/reviews/training-records.md) use different learning-rate conventions. The historical trainer logged the first group's rate after advancing the schedule. The current trainer logs the rate used on that update. A resume can produce two different losses at the same step. Read them in file order.

For the three principal Top fits, run `uv run --frozen python scripts/check_epoch_history.py --check-loader`. It replays CPU initialization, the sampler and each validation iterator, without model inference. The second check uses the real loader with row indices and artificial lengths. Lengths affect sorting within the optimizer batch, which leaves visits unchanged. See the [challenge to interpreting a generator state](../reports/reviews/training-order-plan.md) and [PyTorch source](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/utils/data/dataloader.py#L651-L660). To check the original epoch labels and CPU states directly, append `--logs <original-log-folder> --checkpoints <original-checkpoint-folder>`. Only use trusted local optimizer checkpoints. Published digests are checked before loading. A fresh clone can verify the arithmetic and generator predictions against the [archived extract](../results/_top_epochs.json). The original full training files are local.

Run `uv run --frozen uvicorn collider_ml.dashboard.server:app --host 127.0.0.1 --port 8765` and open [the local view](http://127.0.0.1:8765). A clean checkout has no live logs. Start a smoke test in another terminal to populate the view or point `LOGS_DIR` at existing run files. Keep this server local. Its [API](../src/collider_ml/dashboard/server.py) exposes log tails and results. The [public explorer](https://burnycoder.github.io/collider-physics-machine-learning/) instead reads a generated snapshot.

The [display](../src/collider_ml/dashboard/static/monitor.js) polls the latest entries. A result on disk can predate today's session. Training and validation points can come from different steps. Runs can resume from earlier steps, so the plotted trace breaks when the step counter goes backwards. Axis limits adapt to the displayed data. Sparse validation rows get priority when reducing long series. Each logged training loss reflects a single accumulated update. The historical learning rate is the next scheduled rate, while new logs report the rate applied. Validation jets are early examples within class. They can differ from [test examples](../reports/experiments/experiments.md). Only the stored particle subset appears. The two angular axes have equal scale.

[GPU peak allocation](https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.max_memory_allocated.html) measures live tensor memory at its process peak. [Reserved memory](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) includes the allocator cache. [Host RAM](https://psutil.readthedocs.io/en/latest/) is system-wide. Values use GiB. The [gradient ratio](../src/collider_ml/training/optimizers.py) compares the lower medians of post-clipping spectral norms of selected vector and scalar projection gradients. The old PFN placeholder for an absent ratio is suppressed. No fixed device-wide memory cap or live process detection is implied.

When supported, [NVIDIA's NVML bindings](https://pypi.org/project/nvidia-ml-py/) supply the device-wide [busy fraction](https://docs.pytorch.org/docs/2.11/generated/torch.cuda.utilization.html) and [memory in use](https://docs.pytorch.org/docs/2.11/generated/torch.cuda.device_memory_used.html) via PyTorch. The former counts the fraction of a short driver sampling window with a kernel running. These readings cover all processes and are collected at log events. We [report the median](../src/collider_ml/publication/usage.py) over available training snapshots, with coverage. It cannot measure run-average utilization or energy. Missing fields are left out, including on historical runs. The first nonblocking [CPU sample](https://psutil.readthedocs.io/en/latest/#psutil.cpu_percent) can be uninformative. Host and device sampling may miss peaks.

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

[The pipeline](../src/collider_ml/pipeline.py) reads YAML, prepares data, builds the network and optimizer, applies a warm-up and cosine schedule, checkpoints on validation ROC AUC, restores the selected model, fits temperature on validation, and evaluates on test. `CHECKPOINT_DIR/<run-id>` contains training state and optional prediction archives. `RESULTS_DIR/<run-id>.json` records metrics, configuration and examples. `LOGS_DIR` receives logs and telemetry. Use a fresh ID for a different recipe or seed. A result JSON or a saved `predictions.npz` for the same target ID [stops the pipeline before data preparation](../tests/test_pipeline_smoke.py), even after an interruption between prediction and reporting. Preserve both files when present and investigate an incomplete report from its saved arrays. For a trusted full training checkpoint **without an existing evaluation**, use the matching configuration and run ID with `scripts/evaluate.py --config ... --run-id ... --checkpoint .../best.pt`. A plain Hub state dictionary requires the model builder and `load_state_dict`, as shown on the [model cards](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb). Never load untrusted pickled training state.

The [evaluation checks](../tests/test_frozen_source.py) compare the declared run, selected step and training recipe hash including the ordered training and validation inputs. For original releases lacking that hash, the fallback requires the original YAML content, selected step and the exact local file digest in the [provenance record](../results/_provenance.json). Those full-state hashes were measured during this audit and cannot certify the original training order. To reproduce the releases on another machine use the [tensor-only replay](../scripts/audit_release.py). A file hash detects substitution relative to a trusted record. It does not make deserializing an unknown training checkpoint safe.

The [planned reflection comparison](../configs/t2_b1_top_omni_s_tta.yaml) is evaluation only. It references the [unaugmented recipe](../configs/t2_b1_top_omni_s.yaml) and expects its selected `best.pt` under `CHECKPOINT_DIR`. The two recipes share training settings. No additional fit is performed by `uv run --frozen python scripts/evaluate.py --config configs/t2_b1_top_omni_s_tta.yaml`. For the proposed adapter, training-time validation also uses the original view before any reflection averaging at final evaluation. Passing the test-input permutation recipe selects the M2v2 source, with an explicit `--checkpoint` taking precedence over the historical local path. These interventions need their own result IDs.

Repeat a training command after interruption to continue from `latest.pt`. `--no-resume` starts fresh and can replace training state, so use a new ID. New checkpoints store a recipe and ordered-data identity, RNG state and iterator position. [Restart tests](../tests/test_resume_order.py) exercise CPU dropout, batch order and recovery. The [synthetic QG recovery test](../tests/test_qg_fit.py) compares all saved states, input orders, validation logits and selected weights on the same machine. No cross-device or full-run identity is assumed.

**CUDA graph warm-up.** The [failing revision](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/bb13c86) produced different fitted states after reloading the same step on the local GPU. Rebuilding the validation graph after restart [advanced the random stream](../tests/test_cuda_graphs.py) used for dropout. A [private generator](https://docs.pytorch.org/docs/2.11/generated/torch.Generator.html) now supplies [synthetic warm-up momenta](../src/collider_ml/training/cuda_graphs.py) via [torch.randn](https://docs.pytorch.org/docs/2.11/generated/torch.randn.html). The same recovery test then passed on CPU and CUDA. To repeat, run `uv run --frozen pytest -q tests/test_cuda_graphs.py tests/test_qg_fit.py tests/test_resume_order.py` on a CUDA machine. This repair can change subsequent stochastic updates even in a fresh fit because the first validation previously consumed training randomness. The original weights and frozen scores are preserved.

**Historical scope.** Historical checkpoints lack some of these fields. M1 changed accumulation across training segments and M2v2 resumed with an older sampler path. Their original trajectories cannot be recreated from a seed alone. Leave paused runs untouched when reproducing the paper.

**CUDA stream ordering.** A separate issue affected [the code used for the fresh QG fit](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/bc10096/src/collider_ml/training/cuda_graphs.py#L179-L208). PyTorch’s [stream wait](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/cuda/streams.py#L58-L74) only orders previously submitted work. The training warm-up waited once before generating the synthetic inputs for successive sequence lengths. Its side stream could therefore read an unfinished input. The [updated runner](../src/collider_ml/training/cuda_graphs.py) waits after producing each bucket. The [queue test](../tests/test_graph_inputs.py) checks this dependency without relying on a particular GPU schedule.

This race concerns discarded warm-up work. [Graph capture](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/cuda/graphs.py) synchronizes before recording. Warm-up uses no optimizer step, restores the training random stream and clears gradients. Each real microbatch replaces the inputs, including targets. [Evaluation](../src/collider_ml/training/cuda_graphs.py) already waits after preparing its buffers. The [pool-sharing rules](https://docs.pytorch.org/docs/2.11/notes/cuda.html#sharing-memory-across-captures) require serial replay here. The trainer consumes the loss before the next replay and the evaluation runner clones its output. The code review establishes a missing dependency. It does not show that a real fit used corrupt training examples or quantify any historical effect.

## Provenance and monitoring

[Audit provenance](../scripts/audit_provenance.py) compares the original local best/latest checkpoints and training telemetry with [pinned Hub revisions](../results/_provenance.json). It requires the original training machine's trusted local state, not included in the repository. The public record includes selected validation events, sampled losses, restart steps and file hashes. It lacks raw per-batch history, most screening outputs and proof of original archive creation time. The [frozen manifest](../results/frozen/manifest.json) binds the recovered arrays at review time.

```powershell
uv run --frozen uvicorn collider_ml.dashboard.server:app --host 127.0.0.1 --port 8765
```

Open the [local monitor](http://127.0.0.1:8765/) from the training machine. It reads logs in a separate process. A checkout without logs cannot show live model activity. Allocated and reserved memory come from PyTorch. CPU utilization and RAM samples are system-wide. See [telemetry definitions](../src/collider_ml/utils.py) and [the run ledger](../reports/progress.md).

## Fixed-weight interventions

The [ablation protocol](../reports/reviews/ablation-plan.md) applies to the released M2v3, M2v2, C1a and M4a classifiers. It reads validation jets only, selects no model and changes no weight file. Read the [comparison and limitations](../reports/reviews/ablations.md) before interpreting a change. For each model with a published result, verify its saved outputs with a CPU-only calculation. This command requires no model archive or external data.

```powershell
uv run --frozen python scripts/audit_ablation.py --keys M2v3
```

To redo inference, use the matching NVIDIA device and locked environment, set `DATA_DIR` to the original CSR data root and use fresh output and work directories. Weights and recipes come from the pinned Hub releases. As in the original replay, `--archive` can name a verified local mirror. The example runs the entire matrix for one model.

```powershell
uv run --frozen python scripts/audit_ablation.py --infer --keys M2v3 --out tmp/validation-check --work tmp/validation-work
uv run --frozen python scripts/audit_ablation.py --keys M2v3 --out tmp/validation-check
```

Repeat with each desired model key. To continue a partial model, repeat the inference command with both paths unchanged. Completed conditions are checked against the code, device, model, input order, intervention and saved digests before reuse. A partial condition restarts. Completed model records require a fresh output directory to rerun inference. Every archive contains the full FP32 logit matrix in original validation order for each condition. Read only `val_targets` and `val_keep` in the [matching archives](../results/frozen/README.md) to score retained jets. The intact and two structural control matrices must match the original unfiltered validation logits. If the check fails on another system, retain the work files and report the discrepancy. Do not select hardware based on edited results.

## Repeated validation-target permutations

After all the [probe matrices](../results/probes/README.md) are available, the following verifies the [additional control](../reports/reviews/readout-permutations-plan.md) on CPU. The first command computes a separate record. The second compares every score with the public arrays once they have been published. Use a new output directory to avoid mixing archives.

```powershell
uv run --frozen python scripts/audit_readout_permutations.py --out tmp/readout-shuffles
uv run --frozen python scripts/audit_readout_permutations.py
```

The original, single shuffled predictions must agree with the archive before additional fits. The [calculation](../src/collider_ml/evaluation/probe_permutations.py) uses the centered validation design $X$. It solves $(X^\top X + I)A=X^\top$ once per row set and multiplies $A$ by each matrix of permuted, centered validation targets. This is ridge regression with penalty one. The validation target mean supplies the unpenalized intercept after centering. Each test prediction is evaluated both directly and by the expanded sum-of-squares identity in the plan.


## Fresh same-width QG model and generator shift

The [design](../reports/reviews/qg-comparison-plan.md), [external protocol](../reports/reviews/generator-plan.md) and [evidence dictionary](../results/qg_followup/README.md) distinguish the original Pythia fit from the new comparison and the independent Herwig sample.

The [source check](../src/collider_ml/evaluation/qg_records.py) compares the bytes of [the split audit](../results/_split_audit.json) against [the pre-fit digest](../results/qg_followup/inputs.json). When upgrading an existing Windows checkout, `git ls-files --eol results/_split_audit.json` should show `w/lf`. An older copy can have `w/crlf` even with an empty Git diff. See [the line-ending rules](../.gitattributes) and [Git's working-tree documentation](https://git-scm.com/docs/git-ls-files#Documentation/git-ls-files.txt---eol). A clean checkout at the same commit provides the original bytes without replacing local edits. Investigate any other mismatch before continuing. Never change the expected digest to accept a different file.

**Interruption before any validation.** The [interrupted prefix and reconstruction](../reports/reviews/qg-precheckpoint.md) are separate from resumes using an optimizer checkpoint. The original process exited during an app update before one existed. Regeneration checks that the reconstructed execution used the same model initialization, source tree, inputs, software and logged training diagnostics. The fit code also requires the old epoch sampler state to match before replay. To preserve this evidence in a comparable incident, inspect the trace first, archive the unfinished log and keep the original trace directory unchanged. Record the decision before starting again. The QG fit command rejects an orphaned log by default. A fresh reproduction in a new directory does not require an interruption.

### Verify published arrays on CPU

The first command reconstructs all cross-sample matches from archived keys. The second requires a completed fit. When present it also recalculates both models' Pythia scores, the paired differences and every bootstrap draw. The third checks the available external results. Before external testing it checks only input identities, overlap and the original Pythia reference.

```powershell
uv run --frozen python scripts/verify_generator_inputs.py
if (Test-Path results/qg_followup/fit.json) {
    uv run --frozen python scripts/audit_qg.py recompute
}
uv run --frozen python scripts/audit_generator.py
if (Test-Path results/qg_followup/generator_slim.json) {
    uv run --frozen python scripts/verify_qg_scores.py
}
```

The [last check](../scripts/verify_qg_scores.py) requires both models and both generators. It imports no project scoring functions. It draws literal jet rows with replacement within each class, sorts each draw with [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html) and compares every resampled score. This is slower than the main implementation. It also recovers log loss with [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html), checks both directions of subtraction, combines the class-specific standard errors and compares every interval. It uses [empirical quantiles](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html) on Pythia validation scores to reconstruct the fixed thresholds and the [Wilson formula](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) to check passing fractions. It introduces no new endpoint or decision rule.

The [sampler replay](../src/collider_ml/evaluation/qg_order.py) uses the captured CPU state immediately before each training epoch. It reproduces the [DataLoader base-seed draw](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/utils/data/dataloader.py) with a private [PyTorch generator](https://docs.pytorch.org/docs/2.11/generated/torch.Generator.html), then the epoch permutation and stable length ordering within each optimizer batch. It requires the complete row sequence to agree. The [source checks](../results/qg_followup/training_columns.json) verify the label and capped constituent count of every training row independently of class totals. These checks cover what was supplied to the training loop. Exact repetition of all GPU operations remains a separate question.


### Reconstruct source data and repeat the training design

Choose a storage location with enough space for raw Pythia and Herwig files as well as both converted datasets. The first call uses the `DATA_DIR` configured above. Keep the downloaded originals in `qg_exp/raw` or supply their location explicitly with `--raw-dir` to `verify_qg_inputs.py`. A complete existing CSR cache suppresses downloads. Use an empty data root for a new download. The source checks include labels and all splits, with no fitting or prediction.

```powershell
uv run --frozen python -c "from collider_ml.data.download import prepare_qg_exp_dataset; from collider_ml.utils import load_project_env; prepare_qg_exp_dataset(load_project_env()['DATA_DIR'])"
uv run --frozen python scripts/verify_qg_inputs.py
uv run --frozen python scripts/verify_generator_inputs.py --prepare
```

The training procedure requires CUDA. Use an isolated output directory plus **new checkpoint and log roots** to preserve the published fit. Keep these environment variables, checkout, device and files unchanged for a restart. Rerun `fit` using the same paths to resume at a saved validation boundary. The trainer checks the complete recipe and sampler state. Inspect an interruption before the first checkpoint or any trace disagreement. A new run can have different logits. Report that difference without choosing the closest result.

```powershell
$trial = Join-Path (Get-Location) ("tmp/qg-" + [guid]::NewGuid())
$env:CHECKPOINT_DIR = Join-Path $trial "checkpoints"
$env:LOGS_DIR = Join-Path $trial "logs"
$out = Join-Path $trial "measurements"
uv run --frozen python scripts/audit_qg.py fit --out $out
uv run --frozen python scripts/audit_qg.py recompute --out $out
```

Here `fit` substitutes only the [new identifier](../src/collider_ml/evaluation/qg_followup.py) in the B5a recipe. It uses no test loader. It checks every submitted target against its input row. `trajectory.npz` and `fit.json` are written under `$out`. For the reported study we use the default `results/qg_followup` and publish the selected state, telemetry and input identities before assessment. After freezing the winning state, use the same environment for its single assessment.

```powershell
uv run --frozen python scripts/audit_qg.py evaluate --out $out
uv run --frozen python scripts/audit_qg.py recompute --out $out
```

The second command recomputes statistics without running the network. The first preserves logits before auxiliary diagnostics. If the assessment and predictions already exist but their derived comparison is missing, `score` writes only the analysis. Keep incomplete recordings. The training scripts accept only trusted locally created optimizer checkpoints.

The new assessment keeps the exact [boost responses and scalar readouts](../src/collider_ml/evaluation/qg_diagnostics.py) in `diagnostics.npz`. In the automatic checks we compare the probabilities, relative logit errors, flips, AUC, accuracy and background rejection from each recorded sweep. The distinct flip count counts each jet once across all boost factors. The canonical test prefix is checked at input. The [global token's final scalar features](../src/collider_ml/models/baselines.py) are identical under both names for this wrapper. We check the equality and store one copy for each split.

The full `recompute` command also repeats the [ridge readouts](../src/collider_ml/evaluation/diagnostics.py) against the [archived targets](../results/probes/observables.json), recalculates mass diagnostics against [source-checked test masses](../results/frozen/README.md) and compares the two marginal bootstrap summaries against the same draws used for pairing. The ordinary publication build verifies archive digests and recorded metrics and does not fit readouts.

### Replay the published external evaluation

This uses the **public** Pythia assessments and their immutable states in the [collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb). It does not evaluate a replication fit. Once both original external receipts exist, use the verified data directories above and a separate output location.

```powershell
$external = Join-Path (Get-Location) ("tmp/herwig-" + [guid]::NewGuid())
$revision = (Get-Content results/qg_followup/herwig_slim.json -Raw | ConvertFrom-Json).release.revision
uv run --frozen python scripts/audit_generator.py --infer m4a --out $external
uv run --frozen python scripts/audit_generator.py --infer slim --slim-revision $revision --out $external
uv run --frozen python scripts/audit_generator.py --out $external
```

`--infer m4a` requires the [earlier complete replay](../results/replay/M4a.json). `--infer slim` replays all Pythia validation and test predictions before touching the external scores. Both check input hashes and load tensors strictly. A discrepancy stops scoring. `--score m4a` or `--score slim` can recover an analysis from an existing inference receipt and predictions. Compare the derived estimates, arrays and source identities, excluding execution-specific fields such as timestamps. The [full report](../reports/reviews/qg-comparison.md) distinguishes Pythia versus Herwig from the same-generator differences between classifiers.

## Matched early Top training

Use `uv run --frozen python scripts/verify_factorial_truth.py` to replay the [additional common validation subset](../reports/reviews/early-truth-plan.md) from the [public indices and group distances](../results/early_top/README.md). To repeat both independent scans, append `--source path/to/top/raw` where the directory contains the original `train.h5` and `val.h5`. Neither scan reads test records. The verifier checks the file digests, tuple equality at stored precision, all exclusion reasons and intersections with each fixed training permutation. The ordinary analysis below also checks that the original contrasts are unchanged in the paired comparison.

The [design](../reports/reviews/early-factorial-plan.md) has its own [run matrix](../reports/reviews/early-factorial.md). The default path is a **read-only analysis**. It works before the matrix is complete and never trains a model. From a clone with the locked environment, run

```powershell
uv run --frozen python scripts/verify_factorial_inputs.py
uv run --frozen python scripts/audit_factorial.py
```

The [first command](../scripts/verify_factorial_inputs.py) checks exact and rounded unordered four-momenta with and without truncation. It reconstructs the common validation rows and ordered training samples from the [public inputs](../results/early_top/README.md). To repeat the calculation from the local Top training and validation CSR files, use `--prepare` in a separate checkout. The [second command](../scripts/audit_factorial.py) reconstructs the loss and secondary metrics from every pair of logits and checks the matched starts, the sequence of learning rates, target digests and recorded endpoint. Published weights and monitoring logs are unnecessary for rescoring. After generating any completed cells, run `uv run --frozen python scripts/verify_factorial_scores.py`. The [independent check](../scripts/verify_factorial_scores.py) computes log loss directly from both logits, reconstructs the ROC, and solves a [two-level factorial model](https://www.itl.nist.gov/div898/handbook/pri/section3/pri3331.htm) for each jet. It verifies both validation subsets, the contrasts, variation across seeds and the conditional jet intervals. With [base R](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/binom.test.html) installed, `Rscript scripts/verify_factorial_sign.R` regenerates the [reference fixture](../tests/fixtures/factorial_sign.tsv) and prints an independent comparison when all cell means are available.

The [release check](../reports/reviews/early-replay-plan.md) follows publication of the matrix. Run `uv run --frozen python scripts/replay_factorial.py` to reconstruct the stored comparisons on CPU. It reports when no replay exists. To repeat inference after the [comparison archive](../results/early_top/README.md) is available, supply only the Top validation CSR file under `DATA_DIR`. Use the same software and GPU for comparison at the stored precision. A GPU is optional for the replay and CPU output can differ. The [script](../scripts/replay_factorial.py) reads all models at the recorded [Hub revision](https://huggingface.co/docs/huggingface_hub/guides/download), checks file and tensor identities, installs both training factors and compares both output values on every validation jet.

```powershell
$release = Get-Content -Raw results/early_top/replay.json | ConvertFrom-Json
$verification = Join-Path (Get-Location) ("tmp/early-replay-" + [guid]::NewGuid())
uv run --frozen python scripts/replay_factorial.py --revision $release.revision --out $verification
uv run --frozen python scripts/replay_factorial.py --out $verification
```

For a **new fit** on CUDA, use a checkout at the implementation revision given by `code` in the corresponding public cell record, or the current revision for a new replication. Ensure `DATA_DIR` contains `top/csr/train.csr.h5` and `top/csr/val.csr.h5`. An isolated run can start as follows.

```powershell
$trial = Join-Path (Get-Location) ("tmp/early-" + [guid]::NewGuid())
$env:CHECKPOINT_DIR = Join-Path $trial "checkpoints"
$env:LOGS_DIR = Join-Path $trial "logs"
$out = Join-Path $trial "measurements"
uv run --frozen python scripts/audit_factorial.py --fit 1 --out $out
uv run --frozen python scripts/audit_factorial.py --out $out
```

Keep the same paths and increment the cell number in [schedule order](../src/collider_ml/evaluation/factorial.py) after checking and retaining each result. The driver requires all preceding cells. Keep all four configurations and initial tensors matched within a seed. Use a single software and hardware setup across the matrix. The [checks across seeds](../src/collider_ml/evaluation/factorial_records.py) compare the training source digest, input archive, runtime versions, reported GPU model and parameter counts. They reject reused initial weights, random generator states or ordering of training rows across blocks. Distinct digests detect some copying errors without proving statistical independence. The fit includes the sole validation event. No command in this procedure opens a Top test data file or chooses a checkpoint from multiple candidates.

On interruption, preserve the files and rerun the same cell at the **same revision**. The [driver](../src/collider_ml/training/factorial_fit.py) checks the source record. A recorded endpoint can be finalized without a refit. Before any endpoint is captured the same fit restarts from initialization, with prior logs retained. Inspect partial or inconsistent artifacts before recovery. Never change seed or select a trajectory by performance. Different hardware, libraries and nondeterministic arithmetic can change the numerical results, as discussed in [PyTorch's reproducibility guidance](https://docs.pytorch.org/docs/2.11/notes/randomness.html).


## Reconstruct the pooled AUC reference

The [panel B analysis](../reports/reviews/control-ranking.md) uses archived validation labels and scores. The first command recomputes all moments without a network or GPU and exports round-trip decimal inputs. Run the independent second calculation with [R](https://www.r-project.org/), [pROC](https://cran.r-project.org/package=pROC) and [coin](https://cran.r-project.org/package=coin) including its [libcoin dependency](https://cran.r-project.org/package=libcoin). The [checked table](../results/controls/rank_crosscheck.tsv) records versions. The R script rewrites that table after validating every state, group, mean and SD.

```sh
uv run --frozen python scripts/audit_control_ranks.py --reference-dir tmp/control-ranks
Rscript --vanilla scripts/verify_control_ranks.R tmp/control-ranks
uv run --frozen python -m pytest -q tests/test_control_ranks.py
```

Add `--prepare` to the first command to rebuild the input archive with the original Top validation CSR file. The [archive loader](../src/collider_ml/evaluation/rank_records.py) checks the assessment IDs, labels, score lengths and mass bins. No test logits are read for this analysis.

## Reproduce the direct Top comparisons

The [additional analysis](../reports/reviews/direct-comparisons.md) uses the frozen Top prediction files, exclusion mask, per-panel validation temperatures and the previously archived [rejection simulations](../results/_precision_draws.npz). It requires no weights, private data or GPU. Start with the [protocol](../reports/reviews/direct-comparisons-plan.md).

```powershell
uv run --frozen python scripts/audit_direct.py
uv run --frozen python scripts/audit_direct.py --recompute
uv run --frozen python scripts/regenerate_all.py
```

The first command verifies the archive, input order, observed differences, earlier marginal and paired results and initial resamples. The second repeats every class-stratified draw for each model and panel and compares the arrays without replacing them. It can take tens of minutes on one CPU core. Use the last command to check that README tables, the paper, the [comparison report](../reports/reviews/direct-comparisons.md) and explorer agree with the archived values. The large rejection calculation is separate. See [endpoint precision](../reports/reviews/precision.md) to reproduce it.



## Decompose performance on training matches

These two offline commands use only the [frozen Top groups](../results/frozen/top_source_groups.npz), labels, classifier scores and the stored shuffled-label fits.

```powershell
uv run --frozen python scripts/audit_overlap_loss.py
uv run --frozen python scripts/verify_overlap_loss.py
```

The first calculation reconstructs which rows entered training and [compares like with like](../reports/reviews/overlap-loss.md). The second reweights individual test rows and checks the validation regressions using explicit input and fit indicators. The training indices are known for the newer controls. No historical per-batch trace is inferred from them.

## Check partial Top input matches

The [additional source grouping](../reports/reviews/top-source-overlap.md) uses the original HDF5 tables for an optional reconstruction. The CPU-only default needs just the public [group indices](../results/frozen/top_source_groups.npz), labels and saved scores. The second command reads the source files and checks every array against the released copy. Point it to the folder containing `train.h5`, `val.h5` and `test.h5` from [Zenodo](https://zenodo.org/records/2603256).

```bash
uv run --frozen python scripts/audit_source_overlap.py
uv run --frozen python scripts/audit_source_overlap.py --source data/top/raw
uv run --frozen python scripts/verify_truth_groups.py --source data/top/raw
```

The [stored table](../results/_source_overlap.json) includes raw classification metrics and paired conditional log-loss intervals for every exclusion policy. This is a separate sensitivity calculation on the original test results. The [last command](../scripts/verify_truth_groups.py) independently locates every signal truth group using a Python dictionary. It checks the raw metrics using scikit-learn and SciPy on the retained rows. Omit `--source` for the metric checks alone.

## Paired diagnostic comparisons

The [supplementary comparisons](../reports/reviews/paired-diagnostics-plan.md) reuse all existing validation scalers and fitted taggers for their specified settings. The added QG readouts fit only validation targets after the new Pythia assessment. The [Top calculation](../scripts/audit_paired_readouts.py) reconstructs all paired estimates from stored readout predictions, matching both marginal intervals. [A second implementation](../scripts/verify_paired_readouts.py) uses [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) to resample jets by index instead of multiplying by their draw counts. It checks every paired difference, both bounds and the mean and standard deviation of each resampling distribution. It also checks the QG readouts when the new Pythia comparison exists. No downloaded data, network evaluation or refitting is required by these commands.

```powershell
uv run --frozen python scripts/audit_paired_readouts.py
uv run --frozen python scripts/verify_paired_readouts.py
```
