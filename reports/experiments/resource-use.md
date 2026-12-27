# Resource use during local runs

[Observer](../../scripts/sample_resources.py) · [Archive](../../scripts/archive_resources.py) · [Measurement checks](../../src/collider_ml/publication/resources.py) · [Original telemetry](../../results/_provenance.json) · [Run matrix](../runs.md)

## Which readings describe the training job?

<!-- BEGIN summary -->
Through validation at update 25,000 of 100,000 in the fresh QG baseline (prior), median whole-GPU activity was 75% at 1,989 regular samples versus 30% at 126 optimizer logs. The two schedules observe different parts of the workload. Memory is in GiB. The table gives mean GPU activity, CPU and RAM. CPU and RAM cover the model process and the whole host. GPU use includes other processes. The observation span omits startup or shutdown time outside sampling. For the Pythia assessment, direct sampling of the interpreter began partway through validation. The observation window includes bootstrap calculations.

| Observed windows | Samples | Span (min) | GPU busy | VRAM mean / max | CPU process / host | RAM process / host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Interrupted QG attempt · prior](../../results/resources/qg-interrupted.json.gz) | 117 | 3.9 | 75.5% | 3.59 / 3.89 | 30.0% / 61.5% | 4.96 / 26.20 |
| QG training · prior [start](../../results/resources/qg-start.json.gz) + [rest](../../results/resources/qg-rest.json.gz) | 7,705 | 257.4 | 77.5% | 4.81 / 5.18 | 32.1% / 48.6% | 3.78 / 24.96 |
| [QG assessment · prior](../../results/resources/qg-eval.json.gz) | 140 | 4.6 | 38.4% | 2.87 / 3.21 | 20.7% / 34.8% | 3.79 / 25.22 |
| [M4a transfer · ours](../../results/resources/qg-m4a.json.gz) | 100 | 3.3 | 36.3% | 3.09 / 4.69 | 16.2% / 28.5% | 1.89 / 23.36 |
| [QG transfer · prior](../../results/resources/qg-slim.json.gz) | 187 | 6.2 | 32.4% | 2.98 / 3.48 | 16.9% / 30.1% | 1.60 / 22.95 |
| [Early Top validation replay · all released fits](../../results/resources/top-replay.json.gz) | 369 | 12.3 | 68.8% | 3.17 / 4.65 | 5.7% / 17.4% | 1.87 / 18.35 |
| [Top 1491883002 · 11 both (ours)](../../results/resources/early-01.json.gz) | 464 | 15.4 | 83.1% | 4.40 / 6.44 | 5.2% / 15.1% | 3.18 / 17.65 |
| [Top 1491883002 · 00 neither (our control)](../../results/resources/early-02.json.gz) | 449 | 14.9 | 84.1% | 4.48 / 6.45 | 5.4% / 15.0% | 3.23 / 17.65 |
| [Top 1491883002 · 10 coupling (ours)](../../results/resources/early-03.json.gz) | 450 | 15.0 | 85.4% | 4.48 / 6.45 | 5.4% / 14.9% | 3.23 / 17.61 |
| [Top 1491883002 · 01 pair bias (ours)](../../results/resources/early-04.json.gz) | 450 | 15.0 | 84.2% | 4.45 / 6.36 | 5.4% / 14.6% | 3.23 / 17.53 |
| [Top 1592698377 · 00 neither (our control)](../../results/resources/early-05.json.gz) | 450 | 15.0 | 85.5% | 4.40 / 6.36 | 5.4% / 15.0% | 3.22 / 17.51 |
| [Top 1592698377 · 10 coupling (ours)](../../results/resources/early-06.json.gz) | 452 | 15.0 | 84.8% | 4.39 / 6.35 | 5.3% / 14.9% | 3.23 / 17.54 |
| [Top 1592698377 · 01 pair bias (ours)](../../results/resources/early-07.json.gz) | 451 | 15.0 | 83.4% | 4.39 / 6.36 | 5.4% / 14.8% | 3.23 / 17.62 |
| [Top 1592698377 · 11 both (ours)](../../results/resources/early-08.json.gz) | 453 | 15.1 | 84.5% | 4.40 / 6.35 | 5.3% / 15.1% | 3.23 / 17.65 |
| [Top 15324323 · 10 coupling (ours)](../../results/resources/early-09.json.gz) | 451 | 15.0 | 84.6% | 4.40 / 6.35 | 5.4% / 14.9% | 3.23 / 17.62 |
| [Top 15324323 · 01 pair bias (ours)](../../results/resources/early-10.json.gz) | 450 | 15.0 | 86.3% | 4.38 / 6.36 | 5.4% / 15.3% | 3.23 / 17.69 |
| [Top 15324323 · 11 both (ours)](../../results/resources/early-11.json.gz) | 452 | 15.0 | 84.7% | 4.39 / 6.36 | 5.3% / 14.8% | 3.23 / 17.54 |
| [Top 15324323 · 00 neither (our control)](../../results/resources/early-12.json.gz) | 450 | 15.0 | 85.2% | 4.39 / 6.36 | 5.4% / 14.9% | 3.23 / 17.54 |
| [Top 2147167773 · 01 pair bias (ours)](../../results/resources/early-13.json.gz) | 449 | 14.9 | 86.2% | 4.40 / 6.35 | 5.4% / 14.8% | 3.22 / 17.46 |
| [Top 2147167773 · 11 both (ours)](../../results/resources/early-14.json.gz) | 451 | 15.0 | 86.7% | 4.39 / 6.36 | 5.4% / 14.7% | 3.22 / 17.52 |
| [Top 2147167773 · 00 neither (our control)](../../results/resources/early-15.json.gz) | 449 | 14.9 | 85.3% | 4.40 / 6.36 | 5.4% / 15.0% | 3.23 / 17.58 |
| [Top 2147167773 · 10 coupling (ours)](../../results/resources/early-16.json.gz) | 450 | 15.0 | 85.3% | 4.39 / 6.36 | 5.4% / 14.7% | 3.22 / 17.59 |
| [Top 1403467358 · 11 both (ours)](../../results/resources/early-17.json.gz) | 450 | 15.0 | 85.3% | 4.39 / 6.35 | 5.4% / 14.9% | 3.22 / 17.59 |
| [Top 1403467358 · 00 neither (our control)](../../results/resources/early-18.json.gz) | 450 | 15.0 | 85.5% | 4.40 / 6.36 | 5.4% / 14.6% | 3.22 / 17.57 |
| [Top 1403467358 · 10 coupling (ours)](../../results/resources/early-19.json.gz) | 452 | 15.0 | 86.4% | 4.38 / 6.35 | 5.4% / 15.8% | 3.22 / 17.83 |
| [Top 1403467358 · 01 pair bias (ours)](../../results/resources/early-20.json.gz) | 451 | 15.0 | 85.1% | 4.39 / 6.36 | 5.4% / 14.8% | 3.22 / 17.66 |
| [Top 1785332468 · 00 neither (our control)](../../results/resources/early-21.json.gz) | 447 | 14.9 | 85.2% | 4.38 / 6.35 | 5.4% / 15.1% | 3.22 / 17.77 |
| [Top 1785332468 · 10 coupling (ours)](../../results/resources/early-22.json.gz) | 451 | 15.0 | 85.8% | 4.39 / 6.35 | 5.3% / 14.7% | 3.23 / 17.74 |
| [Top 1785332468 · 01 pair bias (ours)](../../results/resources/early-23.json.gz) | 450 | 15.0 | 84.7% | 4.39 / 6.37 | 5.4% / 15.0% | 3.23 / 17.81 |
| [Top 1785332468 · 11 both (ours)](../../results/resources/early-24.json.gz) | 451 | 15.0 | 85.5% | 4.40 / 6.35 | 5.4% / 15.3% | 3.23 / 17.87 |
| [Top 1121982622 · 10 coupling (ours)](../../results/resources/early-25.json.gz) | 451 | 15.0 | 85.6% | 4.39 / 6.35 | 5.4% / 15.0% | 3.22 / 17.85 |
| [Top 1121982622 · 01 pair bias (ours)](../../results/resources/early-26.json.gz) | 451 | 15.0 | 86.2% | 4.39 / 6.36 | 5.4% / 14.8% | 3.22 / 17.91 |
| [Top 1121982622 · 11 both (ours)](../../results/resources/early-27.json.gz) | 451 | 15.0 | 86.6% | 4.40 / 6.36 | 5.3% / 14.9% | 3.23 / 17.90 |
| [Top 1121982622 · 00 neither (our control)](../../results/resources/early-28.json.gz) | 450 | 15.0 | 85.7% | 4.40 / 6.35 | 5.4% / 14.8% | 3.23 / 17.97 |
| [Top 1285844343 · 01 pair bias (ours)](../../results/resources/early-29.json.gz) | 449 | 14.9 | 83.7% | 4.40 / 6.36 | 5.4% / 15.1% | 3.22 / 18.00 |
| [Top 1285844343 · 11 both (ours)](../../results/resources/early-30.json.gz) | 450 | 15.0 | 85.8% | 4.39 / 6.36 | 5.3% / 14.8% | 3.22 / 18.02 |
| [Top 1285844343 · 00 neither (our control)](../../results/resources/early-31.json.gz) | 449 | 14.9 | 85.0% | 4.39 / 6.36 | 5.3% / 14.8% | 3.22 / 18.03 |
| [Top 1285844343 · 10 coupling (ours)](../../results/resources/early-32.json.gz) | 450 | 15.0 | 84.8% | 4.39 / 6.36 | 5.3% / 14.8% | 3.22 / 18.02 |
<!-- END summary -->

The [optimizer log](../../results/resources/qg-progress.json) records readings at a specific point in the computation. A separate process samples approximately every two seconds across training, checkpoint I/O, validation and other work within the observation window. Both include other applications on the device. Their difference motivates reporting both. Neither measures exclusive training occupancy or energy. A GPU performing several overlapping operations still counts as busy only once per unit time.

* [NVIDIA NVML](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html) reports the fraction of a short driver sampling window with at least one kernel executing. [Used device memory](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html) covers the whole device. The [PyTorch counters](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) in the [run matrix](../runs.md) distinguish maximum tensor allocation and sampled caching allocator reservation.
* [psutil](https://psutil.readthedocs.io/stable/index.html) measures CPU activity since the preceding call. We discard the initial readings. Process CPU is a share of the host's total logical CPU capacity. A Python process keeping one of sixteen logical CPUs busy would average one sixteenth of that capacity. Resident memory is the process working set on Windows and can include shared pages. Host RAM includes the rest of the machine. Model process totals exclude separate worker processes.
* Means are unweighted across observations. Maxima are sampled maxima. Neither summary fills gaps. Sample span runs from the first to last reading, including the gaps. The [interrupted fit](../reviews/qg-precheckpoint.md) has only partial coverage. The repeated prefix costs additional wall time, and counts as the same initialization. Later transfer commands can include replay and statistics on CPU, so compare like phases. There was no cloud training charge. Electricity cost was not logged.

## Coverage and sampled peaks

The first attempt to observe the Pythia test command followed the [Windows virtual environment launcher](https://github.com/python/cpython/blob/v3.12.13/PC/launcher.c#L810-L817). That small process waits for the interpreter. Its CPU and memory readings cannot represent evaluation. We excluded that trace, attached the observer directly to the running interpreter during validation and kept the original evaluation running. The resulting window omits startup and part of validation. Training used direct attachment from the start of the reported observation window.

The [observer](../../scripts/sample_resources.py) now checks the executable and arguments of the direct child when it encounters a different Windows launcher. If no worker can be identified, it skips the measurements and still waits for the command's exit status. The [process test](../../tests/test_resource_trace.py) checks the selected process against the interpreter's own ID.

<!-- BEGIN coverage -->
| Run | From (UTC) | Through (UTC) | Longest gap (s) | Logical CPUs | Max process RAM | Max host RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top 1491883002 · 11 both (ours) | 2026-12-23T13:50:03 | 2026-12-23T14:05:30 | 2.047 | 16 | 3.42 | 17.81 |
| Top 1491883002 · 00 neither (our control) | 2026-12-23T14:08:39 | 2026-12-23T14:23:35 | 2.032 | 16 | 3.42 | 17.90 |
| Top 1491883002 · 10 coupling (ours) | 2026-12-23T14:26:05 | 2026-12-23T14:41:03 | 2.016 | 16 | 3.42 | 17.87 |
| Top 1491883002 · 01 pair bias (ours) | 2026-12-23T14:43:34 | 2026-12-23T14:58:32 | 2.031 | 16 | 3.42 | 17.68 |
| Top 1592698377 · 00 neither (our control) | 2026-12-23T15:01:37 | 2026-12-23T15:16:35 | 2.016 | 16 | 3.43 | 18.05 |
| Top 1592698377 · 10 coupling (ours) | 2026-12-23T15:19:05 | 2026-12-23T15:34:08 | 2.016 | 16 | 3.42 | 17.81 |
| Top 1592698377 · 01 pair bias (ours) | 2026-12-23T15:37:30 | 2026-12-23T15:52:31 | 2.047 | 16 | 3.42 | 17.80 |
| Top 1592698377 · 11 both (ours) | 2026-12-23T15:55:02 | 2026-12-23T16:10:07 | 2.016 | 16 | 3.43 | 17.84 |
| Top 15324323 · 10 coupling (ours) | 2026-12-23T16:13:21 | 2026-12-23T16:28:22 | 2.032 | 16 | 3.42 | 17.80 |
| Top 15324323 · 01 pair bias (ours) | 2026-12-23T16:30:53 | 2026-12-23T16:45:52 | 2.047 | 16 | 3.42 | 18.49 |
| Top 15324323 · 11 both (ours) | 2026-12-23T16:48:48 | 2026-12-23T17:03:51 | 2.016 | 16 | 3.42 | 17.72 |
| Top 15324323 · 00 neither (our control) | 2026-12-23T17:06:23 | 2026-12-23T17:21:21 | 2.031 | 16 | 3.44 | 17.77 |
| Top 2147167773 · 01 pair bias (ours) | 2026-12-23T17:24:21 | 2026-12-23T17:39:18 | 2.016 | 16 | 3.42 | 17.74 |
| Top 2147167773 · 11 both (ours) | 2026-12-23T17:41:50 | 2026-12-23T17:56:51 | 2.032 | 16 | 3.42 | 17.70 |
| Top 2147167773 · 00 neither (our control) | 2026-12-23T17:59:23 | 2026-12-23T18:14:20 | 2.062 | 16 | 3.42 | 17.73 |
| Top 2147167773 · 10 coupling (ours) | 2026-12-23T18:16:53 | 2026-12-23T18:31:52 | 2.032 | 16 | 3.42 | 17.77 |
| Top 1403467358 · 11 both (ours) | 2026-12-23T18:34:52 | 2026-12-23T18:49:51 | 2.062 | 16 | 3.42 | 17.77 |
| Top 1403467358 · 00 neither (our control) | 2026-12-23T18:52:27 | 2026-12-23T19:07:25 | 2.016 | 16 | 3.42 | 17.74 |
| Top 1403467358 · 10 coupling (ours) | 2026-12-23T19:09:59 | 2026-12-23T19:25:02 | 2.016 | 16 | 3.43 | 18.27 |
| Top 1403467358 · 01 pair bias (ours) | 2026-12-23T19:27:37 | 2026-12-23T19:42:38 | 2.047 | 16 | 3.42 | 17.87 |
| Top 1785332468 · 00 neither (our control) | 2026-12-23T19:45:47 | 2026-12-23T20:00:40 | 2.016 | 16 | 3.41 | 18.05 |
| Top 1785332468 · 10 coupling (ours) | 2026-12-23T20:03:22 | 2026-12-23T20:18:23 | 2.063 | 16 | 3.42 | 17.96 |
| Top 1785332468 · 01 pair bias (ours) | 2026-12-23T20:20:59 | 2026-12-23T20:35:58 | 2.016 | 16 | 3.42 | 18.01 |
| Top 1785332468 · 11 both (ours) | 2026-12-23T20:38:33 | 2026-12-23T20:53:34 | 2.046 | 16 | 3.42 | 18.00 |
| Top 1121982622 · 10 coupling (ours) | 2026-12-23T20:56:40 | 2026-12-23T21:11:41 | 2.063 | 16 | 3.42 | 18.09 |
| Top 1121982622 · 01 pair bias (ours) | 2026-12-23T21:14:18 | 2026-12-23T21:29:19 | 2.094 | 16 | 3.42 | 18.10 |
| Top 1121982622 · 11 both (ours) | 2026-12-23T21:31:55 | 2026-12-23T21:46:56 | 2.047 | 16 | 3.42 | 18.13 |
| Top 1121982622 · 00 neither (our control) | 2026-12-23T21:49:34 | 2026-12-23T22:04:33 | 2.047 | 16 | 3.42 | 18.15 |
| Top 1285844343 · 01 pair bias (ours) | 2026-12-23T22:07:40 | 2026-12-23T22:22:37 | 2.031 | 16 | 3.42 | 18.15 |
| Top 1285844343 · 11 both (ours) | 2026-12-23T22:25:15 | 2026-12-23T22:40:14 | 2.016 | 16 | 3.42 | 18.19 |
| Top 1285844343 · 00 neither (our control) | 2026-12-23T22:42:53 | 2026-12-23T22:57:50 | 2.016 | 16 | 3.43 | 18.25 |
| Top 1285844343 · 10 coupling (ours) | 2026-12-23T23:00:32 | 2026-12-23T23:15:31 | 2.109 | 16 | 3.42 | 18.22 |
| QG assessment · prior | 2026-12-23T07:18:09 | 2026-12-23T07:22:47 | 2.016 | 16 | 4.96 | 26.93 |
| Interrupted QG attempt · prior | 2026-12-23T02:46:49 | 2026-12-23T02:50:45 | 3.922 | 16 | 4.96 | 27.19 |
| M4a transfer · ours | 2026-12-23T07:39:56 | 2026-12-23T07:43:14 | 2.016 | 16 | 2.25 | 23.91 |
| QG transfer · prior | 2026-12-23T07:47:56 | 2026-12-23T07:54:09 | 2.016 | 16 | 1.83 | 23.60 |
| Early Top validation replay · all released fits | 2026-12-24T00:08:54 | 2026-12-24T00:21:11 | 2.094 | 16 | 1.94 | 19.17 |
| QG training · prior | 2026-12-23T02:54:13 | 2026-12-23T07:11:37 | 2.109 | 16 | 5.08 | 27.70 |
<!-- END coverage -->

## Checkpoints at matching update counts

We compare the same validation prefix, nominal seed, inputs, update schedule, particle identity features and scalar width. M4a adds our two coupling directions and our learned pair bias to [Petitjean et al.’s L-GATr-slim](https://arxiv.org/abs/2512.17011). The new slim baseline omits the additions. B5a is the earlier paused attempt. Differences between those two executions cannot estimate seed variability. The [comparison plan](../reviews/qg-comparison-plan.md) chooses the fresh fit's checkpoint by unrounded AUC. This table uses recorded precision. Loss and accuracy need not peak at that update. The rows share data and weights across training steps. None is an independent replication.

[Historical logs](../../results/_provenance.json) · [First-quarter log](../../results/resources/qg-progress.json) · [Test comparison and simulation shift](../reviews/qg-comparison.md)

<!-- BEGIN curves -->
The completed trajectory includes the earlier published snapshot. [Final training record](../../results/qg_followup/fit.json)

| Update | M4a (ours) · AUC ↑ | Slim (prior) · AUC ↑ | B5a (prior, paused) · AUC ↑ | M4a (ours) · Loss ↓ | Slim (prior) · Loss ↓ | B5a (prior, paused) · Loss ↓ | M4a (ours) · Acc. ↑ | Slim (prior) · Acc. ↑ | B5a (prior, paused) · Acc. ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,000 | 0.904779 | 0.897174 | 0.897174 | 0.39119 | 0.40654 | 0.40654 | 83.061% | 82.184% | 82.184% |
| 10,000 | 0.905614 | 0.905619 | 0.904567 | 0.38947 | 0.38998 | 0.39335 | 83.350% | 83.177% | 83.061% |
| 15,000 | 0.906720 | 0.906702 | 0.907289 | 0.38676 | 0.38588 | 0.38470 | 83.384% | 83.466% | 83.575% |
| 20,000 | 0.908118 | 0.907308 | 0.906160 | 0.38681 | 0.38528 | 0.38744 | 83.358% | 83.411% | 83.392% |
| 25,000 | 0.909111 | 0.907850 | 0.908355 | 0.38708 | 0.38446 | 0.38321 | 83.319% | 83.481% | 83.577% |
| 30,000 | 0.909316 | 0.908848 | 0.909245 | 0.38437 | 0.38394 | 0.38259 | 83.555% | 83.594% | 83.692% |
| 35,000 | 0.910031 | 0.909927 | 0.910177 | 0.37984 | 0.38157 | 0.38145 | 83.772% | 83.777% | 83.750% |
| 40,000 | 0.910091 | 0.909181 | 0.909952 | 0.37954 | 0.38394 | 0.38208 | 83.719% | 83.556% | 83.653% |
| 45,000 | 0.910457 | 0.909951 | — | 0.37911 | 0.38061 | — | 83.819% | 83.716% | — |
| 50,000 | 0.910497 | 0.910982 | — | 0.37937 | 0.37846 | — | 83.786% | 83.797% | — |
| 55,000 | 0.910941 | 0.909328 | — | 0.37745 | 0.38679 | — | 83.903% | 83.233% | — |
| 60,000 | 0.911442 | 0.911023 | — | 0.37775 | 0.37773 | — | 83.844% | 83.852% | — |
| 65,000 | 0.911863 | 0.911287 | — | 0.37948 | 0.38016 | — | 83.953% | 83.850% | — |
| 70,000 | 0.912686 | 0.912255 | — | 0.37440 | 0.37537 | — | 84.111% | 84.061% | — |
| 75,000 | 0.912659 | 0.912320 | — | 0.37469 | 0.37510 | — | 84.033% | 84.109% | — |
| 80,000 | 0.912541 | 0.912722 | — | 0.37632 | 0.37409 | — | 84.080% | 84.153% | — |
| 85,000 | 0.913207 | 0.912760 | — | 0.37279 | 0.37415 | — | 84.161% | 84.105% | — |
| 90,000 | 0.913308 | 0.913013 | — | 0.37360 | 0.37344 | — | 84.223% | 84.167% | — |
| 95,000 | 0.913231 | 0.913104 | — | 0.37325 | 0.37317 | — | 84.197% | 84.134% | — |
| 100,000 | 0.913287 | 0.913041 | — | 0.37334 | 0.37366 | — | 84.162% | 84.108% | — |
<!-- END curves -->

## Reproduction

The [one-command publication](../../docs/reproducibility.md) reads every observation in each gzip file, validates the time order, unit ranges and CPU count, and rebuilds these summaries. The first quarter cutoff corresponds to the validation timestamp in the saved log. During collection the local clock was UTC+1. The original process sampler was attached to each running Python process. To observe an independent run use a new local file and the actual process ID.

```powershell
uv run --frozen python scripts/sample_resources.py --out tmp/local-observations.jsonl --pid $TrainingProcessId
```

Alternatively, put `--run` followed by the script name and arguments in place of `--pid $TrainingProcessId`. This launches the specified command and preserves its exit status. Only a single NVIDIA GPU at NVML index zero is covered here. The archived time series allow the summaries to be checked. Identical system load on another machine is neither expected nor required.
