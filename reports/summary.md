# Experimental Results Summary (Auto-Generated)

- **Generated**: `2026-12-22T14:16:10` via `scripts/regenerate_all.py`
- **Completed Local Runs**: `8`
- **Single Source of Truth**: `results/*.json` (zero hand-typed metrics)

## Combined Benchmark Table

| Run / Model | Track | Dataset | Params (M) | Acc | ROC AUC | R50 | R30 | ECE (cal) | QCD DCorr | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1-B1-Muon-Reg: Verbatim L-GATr-slim 2.03M (Reg-Muon) | track1 | top | 2.03 | 0.9418 | 0.98682 | 537.0 | 2148.0 | 0.0012 | 0.6723 | 1.68 |
| T1-B2-Muon-Reg: Param-Matched Wider L-GATr-slim 2.34M (Reg-Muon) | track1 | top | 2.34 | 0.9417 | 0.98672 | 531.4 | 2294.5 | 0.0014 | 0.6757 | 1.73 |
| T1-C1a: Shuffled-Label Control (C2+Muon) | track1 | top | 2.33 | 0.5435 | 0.57431 | 2.5 | 4.5 | 0.0048 | 0.0757 | 2.23 |
| T1-C1b: Eval Feature-Shuffle Control (T1-M2v2) | track1 | top | 2.33 | 0.4989 | 0.49857 | 2.0 | 3.3 | 0.4409 | 0.0000 | --- |
| T1-C2: PFN Deep Sets Baseline | track1 | top | 0.06 | 0.9170 | 0.97173 | 94.8 | 302.7 | 0.0013 | 0.7975 | 0.10 |
| T1-M2v2: Coupled-Lund L-GATr-slim (Split-Block Muon, 2.33M) | track1 | top | 2.33 | 0.9420 | 0.98674 | 487.7 | 1999.1 | 0.0025 | 0.6692 | 2.25 |
| T1-M2v3: Coupled-Lund L-GATr-slim (Reg-Muon + Smooth Lund, 2.33M) | track1 | top | 2.33 | 0.9430 | 0.98730 | 573.6 | 2347.8 | 0.0014 | 0.6644 | 2.31 |
| T1-M4a: Coupled-Lund L-GATr-slim QG_exp (Reg-Muon, 2.33M) | track1 | qg_exp | 2.33 | 0.8430 | 0.91453 | 41.9 | 105.2 | 0.0031 | 0.2052 | 2.30 |
| L-GATr-slim (arXiv:2512.17011) | published | top | 2.00 | 0.9420 | 0.98690 | 546.0 | 2264.0 | --- | --- | --- |
| OmniLearned-s (arXiv:2510.24066) | published | top | 3.00 | 0.9440 | 0.98750 | 565.0 | 2637.0 | --- | --- | --- |
| OmniLearned-m (arXiv:2510.24066) | published | top | 58.00 | 0.9440 | 0.98800 | 656.0 | 3208.0 | --- | --- | --- |
| OmniLearned-l (arXiv:2510.24066) | published | top | 423.00 | 0.9440 | 0.98800 | 688.0 | 3486.0 | --- | --- | --- |
| OmniLearned-m QG_exp (arXiv:2510.24066) | published | qg_exp | 58.00 | 0.8450 | 0.91620 | 43.2 | 111.2 | --- | --- | --- |
| IAFormer QG_exp (arXiv:2505.03258) | published | qg_exp | 0.21 | 0.8440 | 0.91720 | 42.0 | 101.0 | --- | --- | --- |
| PET v2-s scratch QG_exp (arXiv:2510.24066) | published | qg_exp | 3.00 | 0.8420 | 0.91370 | 41.7 | 104.4 | --- | --- | --- |
| ParT_exp QG_exp (arXiv:2202.03772) | published | qg_exp | 2.10 | 0.8400 | 0.91210 | 41.3 | 101.2 | --- | --- | --- |
