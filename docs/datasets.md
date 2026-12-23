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

### Beyond whole-jet matches

<!-- BEGIN truth -->
Among the 396,909 remaining Top test jets, 5,597 more signal jets share their exact stored generator-level top four-momentum with an earlier row. The first occurrence was in training for 3,721, validation for 1,277 and test for 599. There are also 4,420 additional validation matches. The stricter filter leaves 391,312 test jets. The leading one and three particles gave the same groups as complete inputs. Shared truth momentum suggests possible dependence. It cannot identify an event with certainty. The networks never received these truth fields. Removing only signal jets also changes class balance.

| Filter in order | Extra train | Extra val | Extra test | QCD kept (test) | Top kept (test) | Test total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole input | 0 | 0 | 0 | 198,384 | 198,525 | 396,909 |
| + Signal truth | 5,655 | 4,420 | 5,597 | 198,384 | 192,928 | 391,312 |
| + Leading three | 5,655 | 4,420 | 5,597 | 198,384 | 192,928 | 391,312 |
| + Leading one | 5,655 | 4,420 | 5,597 | 198,384 | 192,928 | 391,312 |
<!-- END truth -->

The second table adds criteria cumulatively to the whole-jet filter in the first table. It changes only the analysis of fixed outputs. See [the Top source comparison and assumptions](../reports/reviews/top-source-overlap.md). No unique event identifier was available for this check.

[Complete counts, source checksums and ordered digests](../results/_split_audit.json) · [Frozen masks and mass arrays](../results/frozen/README.md) · [Rebuild instructions](reproducibility.md)

A repeat is a later copy inside one split. “In train” and “In val” count rows in the later split matching any row in an earlier split. These counts can overlap. “Retained” keeps first occurrences outside earlier splits. It describes the sensitivity analysis only. The historical models still trained on the original samples.

[Matching](../src/collider_ml/evaluation/evidence.py) lexicographically sorts the full set of four-momenta without labels, charge or particle ID and uses the first 128 bits of a SHA-256 digest. We checked stored float32 values after normalizing signed zero, values rounded to $10^{-4}$ GeV and rounded values after the input cap. The three rules yield the same overlap counts for each task. Quantization is a bin comparison, not a continuous distance test. Distinct near-neighbors can occupy adjacent bins. No conflicting labels were found on matching keys. The C1b exclusion mask follows the actual source jet.

Top has exact train–validation, train–test and validation–test matches. A short fingerprint prefix missed these. Removing copies from test and recalibrating on unique, train-disjoint validation jets cannot reverse training or model selection. No QG matches were found by these rules. Common events, shared generation conditions, other representations and future pretraining overlap are outside the scope of the match. The [paired analysis](../reports/summary.md) reports both samples.

## JetClass validation data

[JetClass](https://zenodo.org/records/6619768) is a separate ten-class task. The [plan](../reports/preregistration.md) calls for training part 0, a class-balanced validation subset and the full official test set. **The validation data path has been checked on real data. The training and test archives, model training and transfer from pretrained weights remain unverified.** No score here comes from a JetClass tagger.

The [original reader](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/src/collider_ml/data/download.py) derived labels from filenames and concatenated file blocks. A short evaluation prefix could then include just one class. The [replacement](../src/collider_ml/data/jetclass.py) reads ROOT arrays with [Uproot](https://uproot.readthedocs.io/en/latest/uproot.reading.open.html) and [Awkward](https://awkward-array.org/doc/main/reference/generated/ak.num.html), checks exactly one active truth branch per row and groups files by that class. It sorts member names within class, takes the same prefix of every validation file, then interleaves one row per class in the official order. Every complete cycle is balanced. Prefix selection can retain order effects within each file. No truth label or row number is a model input.

<!-- BEGIN jetclass -->
On [the verified archive](https://zenodo.org/records/6619768), the [source check](../scripts/audit_jetclass.py) read labels for 5,000,000 jets in 50 files. It compared all 19,680,262 particles across 14 stored channels for 500,000 retained jets (10,000 per file). Each of QCD, Hbb, Hcc, Hgg, H4q, Hqql, Zqq, Wqq, Tbqq, Tbl contributed 50,000 jets, in that class order. The largest absolute deviation in the two tanh channels against float64 was 6.01e-08. The fingerprint counts were 0 exact and 0 rounded repeats. [Source record](../results/_jetclass_audit.json) · [Failure tests](../tests/test_jetclass_source.py)
<!-- END jetclass -->

The [official preprocessing](https://github.com/jet-universe/particle_transformer/blob/2925bdb249e8ef78560cc2b9b651eda3615da8c7/data/JetClass/JetClass_full.yaml) applies tanh to the signed transverse and longitudinal track displacements and clips their errors to [0, 1]. The cache keeps these transformed values, charge, particle identification indicators and four-momenta. It does not duplicate the full particle transformer architecture or certify that another model expects these inputs. A separate [NumPy reader](../src/collider_ml/evaluation/jetclass.py) scatters source values to the predicted positions in the cache using the raw particle counts. Other than the tanh comparison it requires exact equality after conversion to float32. The duplicate check examines only the retained validation rows, with all particles before capping, excluding particle identity from the match. It cannot test train–validation or train–test independence.

[Reproduce the source check](reproducibility.md#check-jetclass-validation-data) · [Metric definitions](../reports/standardized-methods-review.md#jetclass-metrics) · [Original documentation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/docs/datasets.md)


## Generator comparison on light-flavor jets

Use [Pythia 8.226](https://doi.org/10.5281/zenodo.3164691) and the separate [Herwig 7.1.4](https://doi.org/10.5281/zenodo.3066475) test sample. The records specify proton collisions at 14 TeV, quark or gluon recoil against a Z decaying to neutrinos, anti-$k_t$ radius 0.4, transverse momentum 500–550 GeV and absolute jet rapidity below 1.7. Neither sample includes the `withbc` files. These labels denote the hard parton, with u, d and s as the light flavors. They do not identify a unique flavor observable for detector data. See [Gras et al.](https://arxiv.org/pdf/1704.03878).

Both use the same [EnergyFlow format](https://energyflow.network/docs/datasets/) and [conversion](../src/collider_ml/data/download.py). Columns are transverse momentum, **rapidity**, azimuth and particle ID. The [external input check](../scripts/verify_generator_inputs.py) uses `QG_jets_herwig_18.npz` then `QG_jets_herwig_19.npz`. Neither the file number nor the generator reaches the network. The numerical source checks compare [every converted vector, flag and charge](../scripts/audit_splits.py). No additional PID mapping was required. The measured multiplicities and pT ranges below are from the [checked numerical release](../results/qg_followup/README.md).

<!-- BEGIN generators -->
| Test generator | All | Kept | >128 | Gluon mean / median | Quark mean / median | Count AUC | pT range (GeV) | Outside | Max abs(y) | At or above 1.7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia | 200,000 | 200,000 | 7 | 53.185 / 52 | 33.471 / 31 | 0.839723 | 500.0005 to 549.9999 | 0 | 1.700207 | 3 |
| Herwig | 200,000 | 200,000 | 7 | 48.634 / 47 | 33.398 / 31 | 0.789509 | 500.0001 to 549.9999 | 0 | 1.700367 | 1 |

Ranges and exceedances use all constituents in the massless reconstruction. A few reconstructed rapidities cross the nominal generator boundary. The reconstructed four-vectors need not equal the original massive inputs to clustering. We applied no further cuts. Counts describe particles before truncation. Count AUC ranks the retained jets by the negative count after truncation, breaking ties with half credit. This comparison alone cannot establish what features the classifiers use.

| Momentum check | Within Herwig | Train matches | Val matches | Test matches | Herwig retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| exact | 0 | 0 | 0 | 0 | 200,000 |
| rounded | 0 | 0 | 0 | 0 | 200,000 |
| capped_exact | 0 | 0 | 0 | 0 | 200,000 |
| capped_rounded | 0 | 0 | 0 | 0 | 200,000 |

Identity checks ignore particle IDs. The full rule takes the union of exclusions across these checks. No row match under these definitions would still leave possible correlations through shared events.
<!-- END generators -->

The [external analysis](../reports/reviews/qg-comparison.md) preserves the Pythia calibration. This design addresses simulated distribution shift. The Herwig recordings serve only for evaluation. All jet-derived material attribution and transformations are listed in the [evidence guide](../results/qg_followup/README.md).
