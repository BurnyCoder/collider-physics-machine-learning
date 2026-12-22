# Datasets & Preprocessing Documentation (Rev 2.0 — Locked Splits & Duplicate Audit)

All datasets are cached outside Git in `D:\AI\shared\datasets\collider` (configured via `.env` `DATA_DIR`).

1. **Top Tagging Reference Dataset** ([arXiv:1902.09914](https://arxiv.org/abs/1902.09914), Zenodo `2603256` / `OmniLearned` `top`):
   - **Exact Locked Splits**: `1,211,000` train / `403,000` val / `404,000` test (~2.0 GB CSR).
   - Hadronic $t \to bqq'$ signal vs. QCD dijet background; Pythia8 + Delphes ATLAS, anti-$k_T$ $R=0.8$, $p_T \in [550, 650]$ GeV, $|\eta| < 2$; massless constituent 4-momenta only.
   - **Upstream Zenodo `2603256` Exact Duplicate Audit**: Our full-split SHA-256 fingerprint audit uncovered `4,727 / 404,000` (`1.1700%`) bit-for-bit identical train–test duplicate jets (`4,692` train–val, `1,569` val–test) in the official Zenodo HDF5 files. We keep the official 404k test split untouched for exact literature comparability AND automatically co-report `test_metrics_dedup` (`399,273` strictly disjoint test jets) on every Top evaluation.
2. **Quark–Gluon Tagging Dataset** ([arXiv:1810.05165](https://arxiv.org/abs/1810.05165), Zenodo `3164691` / `OmniLearned` `qg`):
   - **Exact Locked Splits**: `1,600,000` train / `200,000` val / `200,000` test (~1.5 GB CSR); **`0 / 200,000` (`0.0000%`) exact train–test duplicates verified**.
   - $Z(\nu\bar{\nu})+q$ vs. $Z(\nu\bar{\nu})+g$; Pythia8, anti-$k_T$ $R=0.4$, $p_T \in [500, 550]$ GeV, $|y| < 1.7$.
   - Strictly evaluated under **`QG_exp`** (5-class experimentally reconstructible PID + electric charge, `extra_dim=6`) and kept completely separate from **`QG_full`** (truth hadron subtypes). Jets exceeding `max_constituents=128` (`0.004%`) keep the 128 highest-$p_T$ constituents via `_top_pt_slice`.
3. **JetClass 10-Class Subset** ([arXiv:2202.03772](https://arxiv.org/abs/2202.03772), Zenodo `6619768`, deferred):
   - **Locked Splits**: `part0` **10M train** (1M/class) / fixed stratified **500k val** (50k/class) / **FULL official 20M test** (2M/class, ensuring ~80 surviving $q/g$ jets even at $R_{50} \approx 25{,}000$, matching published benchmark variance).
   - 10 balanced jet classes ($q/g$, $H\to b\bar{b}, c\bar{c}, gg, 4q, \ell\nu qq'$, $t\to bqq', b\ell\nu$, $W\to qq'$, $Z\to q\bar{q}$), 17 constituent features (7 kinematic + 6 PID + 4 impact parameters).

## Leakage Prevention
- Automated `tests/test_data_integrity.py` and `find_train_test_duplicate_mask` audit train/val/test overlaps, NaN/Inf freedom, top-$p_T$ truncation, and exact zero-mask & constituent-order permutation invariance; all tuning, early stopping, temperature scaling, and linear probe fitting strictly use `val` only.
