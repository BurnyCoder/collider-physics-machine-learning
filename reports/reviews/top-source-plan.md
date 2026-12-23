# Can distinct Top inputs still share recorded momenta?

**23 December 2026. Post hoc diagnostic of the original Top benchmark.** The [full-jet matches](../../results/_split_audit.json), model rankings, [filtered comparison](direct-comparisons.md) and source schema are known. Specify the following extra comparisons before deriving the new groups. They leave all fits, checkpoint choices, published masks and the separate validation-only experiments unchanged.

## Why look beyond exact input matches?

The [benchmark paper, section 2](https://arxiv.org/pdf/1902.09914) describes one leading jet per event. [The data record](https://zenodo.org/records/2603256) describes stored constituent four-momenta and the truth top four-momentum. The files include a split flag and a row index. Neither is documented as a unique generator-event identifier. [Group-aware validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data) requires the groups of concern to be known. Use partial matches to probe possible hidden dependence. Repeated detector measurements might also result from finite precision or a shared part of the inputs. No proposed key certifies common ancestry.

## Records and grouping

1. Read the three original HDF5 tables in train, validation, test order. Require the exact archived [source checksums and full-jet digests](../../results/_split_audit.json), expected columns, finite momenta, positive physical constituent energies after removing padding, and ordered labels matching the [control](../../results/controls/inputs.json) and [score](../../results/frozen/top.npz) files. Tabulate the saved split flags against file membership. Never send the index, flag or truth four-vector to a classifier.
2. Use exact float32 values, treating signed zeros as equal. Recover the unordered full-jet key used for the previous audit. Separately group by the full four-vector of the particle with highest transverse momentum and by the ordered four-vectors of the three leading particles. Recompute transverse momentum squared in float64. Use stable descending order and preserve source order at ties. Pad shorter jets with zeros. Count departures from the recorded order for the leading particle and leading three. Count cross-label matches.
3. Group signal jets by the exact stored tuple `truthE, truthPX, truthPY, truthPZ` when the energy is positive. Report availability and nonzero truth fields by class. Never group background jets by a common sentinel. Ignore missing keys for membership. Release integer group identities and coverage, without publishing truth momenta as model features.
4. For each key count later copies within each file, row matches between every pair of files, and matches that survive the old full-input exclusion. Record the first row in global order for every group. A row is retained under a key if it has no earlier copy, or if the key is unavailable. For multiple exclusions require every applicable first-copy condition, even if a matching earlier row would itself be excluded. These criteria deliberately err toward removing matches. They do not reconstruct event families.

## Estimation

Starting from the existing filtered test mask, compare these fixed policies in order. Include all policies even when they remove identical rows.

* Existing filtered inputs alone.
* Additionally exclude exact matches to the stored truth top momentum.
* Additionally exclude either truth or leading-three matches.
* Additionally exclude truth, leading-three or leading-particle matches.

Recompute **raw**, uncalibrated log loss, accuracy, ROC AUC, R50 and R30 on each shared panel from the [frozen predictions](../../results/frozen/manifest.json) for M2v3, M2v2, B1, B2 and the local PFN. Show both model values, paired raw loss differences and [class-stratified standard errors](ablation-plan.md) with pointwise normal 95% intervals for M2v3 minus each comparator, conditional on fixed models and row independence within class. Other metrics are descriptive. A sign reversal against either local transformer baseline on AUC or raw loss weakens the earlier result. No reversal does not exclude leakage. No comparison selects a mask, supports a new discovery, or replaces an original hypothesis. These are sensitivity checks, with no confirmatory p-values. If either class lacks two observations, report that the panel cannot support the analysis.
