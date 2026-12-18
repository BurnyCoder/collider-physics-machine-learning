# Datasets & Preprocessing Documentation (Rev 1.1 — Locked Splits)

All datasets are cached outside Git in `D:\AI\shared\datasets\collider` (configured via `.env` `DATA_DIR`).

1. **Top Tagging Reference Dataset** ([arXiv:1902.09914](https://arxiv.org/abs/1902.09914), Zenodo `2603256` / `OmniLearned` `top`):
   - **Locked Splits**: 1.2M train / 400k val / 400k test (~2.0 GB).
   - Hadronic $t \to bqq'$ signal vs. QCD dijet background; Pythia8 + Delphes ATLAS, anti-$k_T$ $R=0.8$, $p_T \in [550, 650]$ GeV, $|\eta| < 2$; massless constituent 4-momenta only.
2. **Quark–Gluon Tagging Dataset** ([arXiv:1810.05165](https://arxiv.org/abs/1810.05165), Zenodo `3164691` / `OmniLearned` `qg`):
   - **Locked Splits**: 1.6M train / 200k val / 200k test (~1.5 GB).
   - $Z(\nu\bar{\nu})+q$ vs. $Z(\nu\bar{\nu})+g$; Pythia8, anti-$k_T$ $R=0.4$, $p_T \in [500, 550]$ GeV, $|y| < 1.7$.
   - Strictly evaluated under **`QG_exp`** (5-class experimentally reconstructible PID + charge) and kept completely separate from **`QG_full`** (truth hadron subtypes).
3. **JetClass 10-Class Subset** ([arXiv:2202.03772](https://arxiv.org/abs/2202.03772), Zenodo `6619768`):
   - **Locked Splits**: `part0` **10M train** (1M/class) / fixed stratified **500k val** (50k/class) / **FULL official 20M test** (2M/class, ensuring ~80 surviving $q/g$ jets even at $R_{50} \approx 25{,}000$, matching published benchmark variance).
   - 10 balanced jet classes ($q/g$, $H\to b\bar{b}, c\bar{c}, gg, 4q, \ell\nu qq'$, $t\to bqq', b\ell\nu$, $W\to qq'$, $Z\to q\bar{q}$), 17 constituent features (7 kinematic + 6 PID + 4 impact parameters).

## Leakage Prevention
- Automated `tests/test_data_integrity.py` verifies disjoint cryptographic hashes of jet kinematics across train/val/test, NaN/Inf freedom, and exact zero-mask & constituent-order permutation invariance.
