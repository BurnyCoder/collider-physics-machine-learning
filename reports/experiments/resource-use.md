# Resource use during local runs

[Observer](../../scripts/sample_resources.py) · [Archive](../../scripts/archive_resources.py) · [Measurement checks](../../src/collider_ml/publication/resources.py) · [Original telemetry](../../results/_provenance.json) · [Run matrix](../runs.md)

## Which readings describe the training job?

<!-- BEGIN summary -->
Through validation at update 25,000 of 100,000 in the fresh QG baseline, median whole-GPU activity was 75% at 1,989 regular samples versus 30% at 126 optimizer logs. The two schedules observe different parts of the workload. Memory is in GiB. CPU and RAM show sample means for the model process and the whole host. GPU use includes other processes. The observation span omits startup or shutdown time outside sampling.

| Observed windows | Samples | Span (min) | GPU busy | VRAM mean / max | CPU process / host | RAM process / host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Interrupted QG attempt · prior](../../results/resources/qg-interrupted.json.gz) | 117 | 3.9 | 75.5% | 3.59 / 3.89 | 30.0% / 61.5% | 4.96 / 26.20 |
| [QG through first quarter · prior](../../results/resources/qg-start.json.gz) | 1,989 | 66.4 | 76.6% | 4.46 / 5.00 | 31.5% / 49.3% | 5.05 / 26.05 |
<!-- END summary -->

The [optimizer log](../../results/resources/qg-progress.json) records readings at a specific point in the computation. A separate process samples approximately every two seconds across training, checkpoint I/O, validation and other work within the observation window. Both include other applications on the device. Their difference motivates reporting both. Neither measures exclusive training occupancy or energy. A GPU performing several overlapping operations still counts as busy only once per unit time.

* [NVIDIA NVML](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html) reports the fraction of a short driver sampling window with at least one kernel executing. [Used device memory](https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceQueries.html) covers the whole device. The [PyTorch counters](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) in the [run matrix](../runs.md) distinguish maximum tensor allocation and sampled caching allocator reservation.
* [psutil](https://psutil.readthedocs.io/stable/index.html) measures CPU activity since the preceding call. We discard the initial readings. Process CPU is a share of the host's total logical CPU capacity. A Python process keeping one of sixteen logical CPUs busy would average one sixteenth of that capacity. Resident memory is the process working set on Windows and can include shared pages. Host RAM includes the rest of the machine. Model process totals exclude separate worker processes.
* Means are unweighted across observations. Maxima are sampled maxima. Neither summary fills gaps. Sample span runs from the first to last reading, including the gaps. The [interrupted fit](../reviews/qg-precheckpoint.md) has only partial coverage. The repeated prefix costs additional wall time, and counts as the same initialization. Later transfer commands can include replay and statistics on CPU, so compare like phases. There was no cloud training charge. Electricity cost was not logged.

## Coverage and sampled peaks

<!-- BEGIN coverage -->
| Run | From (UTC) | Through (UTC) | Longest gap (s) | Logical CPUs | Max process RAM | Max host RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Interrupted QG attempt · prior | 2026-12-23T02:46:49 | 2026-12-23T02:50:45 | 3.922 | 16 | 4.96 | 27.19 |
| QG through first quarter · prior | 2026-12-23T02:54:13 | 2026-12-23T04:00:40 | 2.109 | 16 | 5.08 | 27.36 |
<!-- END coverage -->

## Checkpoints at matching update counts

We compare the same validation prefix, nominal seed, inputs, update schedule, particle identity features and scalar width. M4a adds our two coupling directions and our learned pair bias to [Petitjean et al.’s L-GATr-slim](https://arxiv.org/abs/2512.17011). The new slim baseline omits the additions. B5a is the earlier paused attempt. Differences between those two executions cannot estimate seed variability. The [comparison plan](../reviews/qg-comparison-plan.md) chooses the fresh fit's checkpoint by unrounded AUC. This table uses recorded precision. Loss and accuracy need not peak at that update. The rows share data and weights across training steps. None is an independent replication.

[Historical logs](../../results/_provenance.json) · [First-quarter log](../../results/resources/qg-progress.json) · [Test comparison and simulation shift](../reviews/qg-comparison.md)

<!-- BEGIN curves -->
Snapshot through 2026-12-23T04:00:40 UTC. The final validation selection and all new model test scores are pending. These early measurements cannot decide the hypothesis.

| Update | M4a (ours) · AUC ↑ | Slim (prior) · AUC ↑ | B5a (prior, paused) · AUC ↑ | M4a (ours) · Loss ↓ | Slim (prior) · Loss ↓ | B5a (prior, paused) · Loss ↓ | M4a (ours) · Acc. ↑ | Slim (prior) · Acc. ↑ | B5a (prior, paused) · Acc. ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,000 | 0.904779 | 0.897174 | 0.897174 | 0.39119 | 0.40654 | 0.40654 | 83.061% | 82.184% | 82.184% |
| 10,000 | 0.905614 | 0.905619 | 0.904567 | 0.38947 | 0.38998 | 0.39335 | 83.350% | 83.177% | 83.061% |
| 15,000 | 0.906720 | 0.906702 | 0.907289 | 0.38676 | 0.38588 | 0.38470 | 83.384% | 83.466% | 83.575% |
| 20,000 | 0.908118 | 0.907308 | 0.906160 | 0.38681 | 0.38528 | 0.38744 | 83.358% | 83.411% | 83.392% |
| 25,000 | 0.909111 | 0.907850 | 0.908355 | 0.38708 | 0.38446 | 0.38321 | 83.319% | 83.481% | 83.577% |
<!-- END curves -->

## Reproduction

The [one-command publication](../../docs/reproducibility.md) reads every observation in each gzip file, validates the time order, unit ranges and CPU count, and rebuilds these summaries. The first quarter cutoff corresponds to the validation timestamp in the saved log. During collection the local clock was UTC+1. The original process sampler was attached to each running Python process. To observe an independent run use a new local file and the actual process ID.

```powershell
uv run --frozen python scripts/sample_resources.py --out tmp/local-observations.jsonl --pid $TrainingProcessId
```

Alternatively, put `--run` followed by the script name and arguments in place of `--pid $TrainingProcessId`. This launches the specified command and preserves its exit status. Only a single NVIDIA GPU at NVML index zero is covered here. The archived time series allow the summaries to be checked. Identical system load on another machine is neither expected nor required.
