# Experimental Results Summary (Auto-Generated)

- **Generated**: `2026-12-19T15:55:39` via `scripts/regenerate_all.py`
- **Completed Local Runs**: `1`
- **Single Source of Truth**: `results/*.json` (zero hand-typed metrics)

## Combined Benchmark Table

| Run / Model | Track | Dataset | Params (M) | Acc | ROC AUC | R50 | R30 | ECE (cal) | QCD DCorr | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1-M2v2: Coupled-Lund L-GATr-slim (Split-Block Muon, 2.33M) | track1 | top | 2.33 | 0.9420 | 0.98674 | 487.7 | 1999.1 | 0.0025 | 0.6692 | 2.25 |
| L-GATr-slim (arXiv:2512.17011) | published | top | 2.00 | 0.9420 | 0.98690 | 546.0 | 2264.0 | --- | --- | --- |
| OmniLearned-s (arXiv:2510.24066) | published | top | 3.00 | 0.9440 | 0.98750 | 565.0 | 2637.0 | --- | --- | --- |
| OmniLearned-m (arXiv:2510.24066) | published | top | 58.00 | 0.9440 | 0.98800 | 656.0 | 3208.0 | --- | --- | --- |
| OmniLearned-l (arXiv:2510.24066) | published | top | 423.00 | 0.9440 | 0.98800 | 688.0 | 3486.0 | --- | --- | --- |
| OmniLearned-m QG_exp (arXiv:2510.24066) | published | qg_exp | 58.00 | 0.8450 | 0.91620 | 43.2 | 111.2 | --- | --- | --- |
| ParT_exp QG_exp (arXiv:2202.03772) | published | qg_exp | 2.10 | 0.8400 | 0.91210 | 41.3 | 101.2 | --- | --- | --- |
