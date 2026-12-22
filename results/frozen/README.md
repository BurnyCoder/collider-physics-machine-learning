# Frozen prediction archives

Each run NPZ is a byte-for-byte copy of the local prediction archive recovered
during the independent audit. It contains validation and test targets and two
unnormalized output scores per row, in restored dataset order. The model input in
C1b comes from a permuted row. See [manifest](manifest.json) for SHA-256, source
checkpoint ID and selected training step. These hashes date from the audit.
The originals lack per-row event IDs and checkpoint hashes. Matching every target,
every published example and summary statistic strengthens the ordering evidence
but cannot disprove arbitrary permutations within a class.

The two dataset NPZs store derived validation/test targets and masks plus test
multiplicity and reconstructed mass. The source checks, ordered constituent
digests and panel hashes are in [the split audit](../_split_audit.json).
Reproduce with `uv run --frozen python scripts/audit_splits.py` from the original
Zenodo files and converted data. Replay the archived predictions offline with
`uv run --frozen python scripts/audit_scores.py`. Use a separate output directory
for any new training or evaluation.

Labels and derived jet information are adapted under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) from
[Kasieczka, Plehn, Thompson and Russel](https://doi.org/10.5281/zenodo.2603256)
and [Komiske, Metodiev and Thaler](https://doi.org/10.5281/zenodo.3164691)
([Energy Flow Networks](https://arxiv.org/abs/1810.05165)). Derived here are
class predictions, membership indicators, masses and lengths. No constituent
tables, optimizer state or training weights are included.
