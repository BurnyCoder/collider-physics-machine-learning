# Datasets, row identity and overlap

## Top tagging

The [Top Quark Tagging Reference Dataset](https://zenodo.org/records/2603256) is a simulated benchmark with fixed train, validation and test files. The [benchmark study](https://arxiv.org/abs/1902.09914) describes the event generation, detector simulation, selection and limitations. The target distinguishes hadronic top jets (1) from QCD background jets (0).

The [converter](../src/collider_ml/data/download.py) reads the constituent columns in the order $E,p_x,p_y,p_z$ in GeV. There are up to 200 slots. It removes zero-energy padding and uses `is_signal_new` as the label. The split tag `ttv` and the four generator-level top components are excluded. [Independent source reader](../scripts/audit_splits.py) checks this ordering against the HDF5 schema, then compares every converted count, row, label and momentum. A correct schema does not imply split independence.

## Quark–gluon tagging

We use the light-flavor Pythia sample from [Zenodo 3164691](https://zenodo.org/records/3164691) and the [EnergyFlow documentation](https://energyflow.network/docs/datasets/). Quark jets are class 1 and gluon jets class 0. The project split is **local**. `QG_jets.npz` is file zero, followed by `QG_jets_1.npz` through `QG_jets_19.npz`. Numerically ordered files 0–15 form training, 16–17 validation and 18–19 testing. Equal split sizes in other papers do not guarantee identical events.

Given transverse momentum $p_T$, rapidity $y$, azimuth $\phi$ and particle ID, conversion uses the massless approximation

$$
p^\mu=(p_T\cosh y,\ p_T\cos\phi,\ p_T\sin\phi,\ p_T\sinh y).
$$

This does not reconstruct the exact momenta of massive hadrons. `QG_exp` here means five indicator channels (photon, charged hadron, neutral hadron, electron, muon) and charge. The [mapping](../src/collider_ml/data/datasets.py) follows this project’s interpretation of the coarse categories in [ParT, Table 2](https://arxiv.org/pdf/2202.03772) and [IAFormer, QG section](https://arxiv.org/pdf/2505.03258). We checked the observed [PDG identifiers](https://pdg.lbl.gov/2026/mcdata/mc_particle_id_contents.html) and charge signs against the conversion. These categories are derived from simulation. They are neither full species codes nor the output of a measured detector classifier. No evidence here establishes performance in real collisions.

## From file to model

The cache uses HDF5 arrays of flat constituent values, offsets and one label per jet. Positive-energy entries are kept. For overlength jets, the current dataset takes up to 128 constituents of highest transverse momentum. Earlier Top runs could take the file prefix. The archive comparison below checks the cap separately. Exact ties at the cap can depend on the ordering convention. The cap and upstream jet selection are frame-dependent. Pair computations exclude padding and the reference tokens.

The collator creates type indicators and optional particle features. The Top transformer receives four-momenta and reference tokens. The local PFN uses the seven detector-frame features described in [architecture](architecture.md). The QG transformer also receives identity and charge. Batch sorting for padding is separate from row identity. Validation prefixes are selected in original row order before sorting. The test scorer restores the original order. The feature-permutation control changes the jet *source* while retaining the target row.

## Full audit of the fitted datasets

<!-- BEGIN counts -->
| Task | Split | Class 0 | Class 1 | Over cap | Repeat rows | In train | In val | Retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | train | 605,523 | 605,477 | 134 | 7,363 | — | — | 1,203,637 |
| Top | val | 201,503 | 201,497 | 43 | 814 | 4,692 | — | 397,494 |
| Top | test | 201,914 | 202,086 | 48 | 795 | 4,727 | 1,569 | 396,909 |
| QG | train | 800,000 | 800,000 | 58 | 0 | — | — | 1,600,000 |
| QG | val | 100,000 | 100,000 | 9 | 0 | 0 | — | 200,000 |
| QG | test | 100,000 | 100,000 | 7 | 0 | 0 | 0 | 200,000 |
<!-- END counts -->

[Complete counts, source checksums and ordered digests](../results/_split_audit.json) · [Frozen masks and mass arrays](../results/frozen/README.md) · [Rebuild instructions](reproducibility.md)

A repeat is a later copy inside one split. “In train” and “In val” count rows in the later split matching any row in an earlier split. These counts can overlap. “Retained” keeps first occurrences outside earlier splits. It describes the sensitivity analysis only. The historical models still trained on the original samples.

[Matching](../src/collider_ml/evaluation/evidence.py) lexicographically sorts the full set of four-momenta without labels, charge or particle ID and uses the first 128 bits of a SHA-256 digest. We checked stored float32 values after normalizing signed zero, values rounded to $10^{-4}$ GeV and rounded values after the input cap. The three rules yield the same overlap counts for each task. Quantization is a bin comparison, not a continuous distance test. Distinct near-neighbors can occupy adjacent bins. No conflicting labels were found on matching keys. The C1b exclusion mask follows the actual source jet.

Top has exact train–validation, train–test and validation–test matches. A short fingerprint prefix missed these. Removing copies from test and recalibrating on unique, train-disjoint validation jets cannot reverse training or model selection. No QG matches were found by these rules. Common events, shared generation conditions, other representations and future pretraining overlap are outside the scope of the match. The [paired analysis](../reports/summary.md) reports both samples.

## Deferred JetClass branch

[JetClass](https://zenodo.org/records/6619768) is a separate ten-class task. The [plan](../reports/preregistration.md) calls for training part 0, a class-balanced validation subset and the full official test set. The converter reads ROOT arrays using Uproot and Awkward, derives a local class order from filenames and interleaves files. It does not randomly interleave individual events. A short prefix could represent only a single class. A nominal cap per file is insufficient proof of a class-balanced validation panel. No reported result uses this path. Verify file membership, label branches, class order, sample sizes, signed impact-parameter handling and pretrained preprocessing before use. [Published protocol](https://arxiv.org/abs/2202.03772) · [Original documentation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/docs/datasets.md)
