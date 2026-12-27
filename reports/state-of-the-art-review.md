# Published collider tagging results and comparability

These published reference points do not establish a current world record. Interpreting a benchmark requires the sample, training source, preprocessing, selection and resource budget. See the [literature review](literature-review.md) for architectures, the [dataset note](../docs/datasets.md) for our split and the [local comparisons](summary.md) for paired differences. The published rows below have no paired predictions against our checkpoints.

## References shown with the local plots

<!-- BEGIN references -->
| Task | Published method & credit | Training | Size | Acc. | AUC | R50 | R30 | Tables |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | `PFN-r.r.` · Komiske et al. | scratch | 86.1K | 0.932 | 0.9819 | 247 ± 3 | 888 ± 17 | [1810.05165 T5](https://arxiv.org/pdf/1810.05165) · [2411.00446 T2](https://arxiv.org/pdf/2411.00446) · [2505.03258 T1](https://arxiv.org/pdf/2505.03258) |
| Top | `ParticleNet` · Qu & Gouskos | scratch | 366K | 0.94 | 0.9858 | 397 ± 7 | 1615 ± 93 | [1902.08570 TII](https://arxiv.org/pdf/1902.08570) · [1902.08570 TIV](https://arxiv.org/pdf/1902.08570) |
| Top | `ParT (longer)` · Qu et al., longer run reported by Petitjean et al. | scratch | 2.1M | 0.9416 | 0.9865 | 485 ± 15 | 1808 ± 33 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `MIParT` · Wu et al. | scratch | 720.9K | 0.942 | 0.9868 | 505 ± 8 | 2010 ± 97 | [2407.08682 TII](https://arxiv.org/pdf/2407.08682) · [2407.08682 TIV](https://arxiv.org/pdf/2407.08682) |
| Top | `IAFormer*` · Esmail et al. | scratch | 211K | 0.942 | 0.987 | 510 ± 6 | 2012 ± 30 | [2505.03258 T1](https://arxiv.org/pdf/2505.03258) |
| Top | `LLoCa-Transformer*` · Favaro et al. | scratch | 2.0M | 0.9416 | 0.9866 | 492 ± 15 | 2150 ± 130 | [2508.14898 T8](https://arxiv.org/pdf/2508.14898) · [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `L-GATr*` · Brehmer et al. | scratch | 1.1M | 0.9423 | 0.987 | 540 ± 20 | 2240 ± 70 | [2411.00446 T2](https://arxiv.org/pdf/2411.00446) · [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `L-GATr-slim*` · Petitjean et al. | scratch | 2.0M | 0.942 | 0.9869 | 546 ± 7 | 2264 ± 93 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `PET v2-s` · Bhimji et al. | scratch | 3M | 0.9427 | 0.987 | 505 ± 14 | 2167 ± 153 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| Top | `OmniLearned-s` · Bhimji et al. | pretrained | 3M | 0.944 | 0.9875 | 565 ± 12 | 2637 ± 128 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| Top | `L-GATr-slim*-f.t.` · Petitjean et al., fine-tuning reported by Favaro et al. | pretrained | 48M | 0.9446 | 0.988 | 693 ± 17 | 3062 ± 84 | [2608.02735 T4](https://arxiv.org/pdf/2608.02735) |
| Top | `OmniLearned-m` · Bhimji et al. | pretrained | 58M | 0.944 | 0.988 | 656 ± 12 | 3208 ± 176 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| Top | `OmniLearned-l` · Bhimji et al. | pretrained | 423M | 0.944 | 0.988 | 688 ± 9 | 3486 ± 157 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| QG | `ParT exp` · Qu et al. | scratch | 2.14M | 0.84 | 0.9121 | 41.3 ± 0.3 | 101.2 ± 1.1 | [2202.03772 T6](https://arxiv.org/pdf/2202.03772) · [2505.03258 T2](https://arxiv.org/pdf/2505.03258) |
| QG | `PET v2-s` · Bhimji et al. | scratch | 3M | 0.842 | 0.9137 | 41.7 ± 0.4 | 104.4 ± 1.3 | [2510.24066 TIII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| QG | `IAFormer*` · Esmail et al. | scratch | 171K | 0.844 | 0.9172 | 42 ± 0.3 | 101 ± 1.1 | [2505.03258 T2](https://arxiv.org/pdf/2505.03258) |
| QG | `OmniLearned-m` · Bhimji et al. | pretrained | 58M | 0.845 | 0.9162 | 43.2 ± 0.1 | 111.2 ± 1.5 | [2510.24066 TIII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
<!-- END references -->

The last column links the performance table and any additional size or accuracy source. Values after ± follow each paper's reporting convention. They cannot be treated as the same confidence interval across rows or as an uncertainty estimate for our own seed. Stars follow the individual paper’s notation. The figure set contains both scratch and pretrained results with distinct labels.

- **PFN.** [Komiske et al., Appendix B and Table 5](https://arxiv.org/pdf/1810.05165#page=37) use “r.r.” for **rotation and reflection** in the rapidity–azimuth plane. That row supplies AUC and rejection. [L-GATr, Table 2](https://arxiv.org/pdf/2411.00446) supplies accuracy and [IAFormer, Table 1](https://arxiv.org/pdf/2505.03258) supplies size. Both label the row simply PFN, so those two quantities are family context. The [local detector-feature PFN](../src/collider_ml/models/baselines.py) is distinct.
- **Uncertainty.** The PFN paper gives half the interquartile range across trainings in [Table 5](https://arxiv.org/pdf/1810.05165#page=37). [ParticleNet, Table II](https://arxiv.org/pdf/1902.08570) reports the run with median accuracy and a standard deviation across initializations. [OmniLearned, Tables II–III](https://arxiv.org/pdf/2510.24066#page=6) also reports standard deviations for its fits, with different numbers of runs on the two tasks. Our [paired intervals](standardized-methods-review.md#3-uncertainty-sample-size-and-selection) resample jets at fixed weights. Overlap between these different error bars cannot test a difference between two algorithms.
- **Model sizes.** We use the [ParticleNet resource table](https://arxiv.org/pdf/1902.08570), [MIParT, Table IV](https://arxiv.org/pdf/2407.08682), and task-specific [IAFormer, Tables 1–2](https://arxiv.org/pdf/2505.03258). The [LLoCa performance table](https://arxiv.org/pdf/2508.14898) lacks a size column. The size above comes from the later [slim comparison](https://arxiv.org/pdf/2512.17011), rather than a count from a local adapter. [OmniLearned, Appendix A Table V](https://arxiv.org/pdf/2510.24066) and its rough prose estimate for the largest PET v2 disagree. We use the table.
- **Inputs.** The [QG comparison in ParT, Table 6](https://arxiv.org/pdf/2202.03772) distinguishes coarse particle categories from detailed species information. The PET values above come from [Bhimji et al., Table III](https://arxiv.org/pdf/2510.24066#page=6). We have no proof of identical files or raw input information. The [local QG comparison](../results/qg_followup/comparison.json) uses separately trained models. Published comparisons do not control for pretraining, tuning, file order or architecture.
- **No common optimization target.** A model leading at 30% signal efficiency need not lead at 50%, or on log loss or calibration. The [Top benchmark](https://arxiv.org/abs/1902.09914) and [scaling study](https://arxiv.org/abs/2608.02735) motivate reporting several operating points. Neither gives a universal performance ceiling for the local data.

<!-- BEGIN other -->
## Additional Top references

The original comparison did not support its BDT range from the cited table. TopoDNN and LoLa use the single-model rejection column there. Dashes indicate no transcribed value. References using different recipes should not be pooled.

| Method | Recipe | Acc. | AUC | R50 | R30 | Table |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TopoDNN | scratch | 0.916 | 0.972 | — | 295 ± 5 | [1902.09914 T1](https://arxiv.org/pdf/1902.09914) |
| LoLa | scratch | 0.929 | 0.98 | — | 722 ± 17 | [1902.09914 T1](https://arxiv.org/pdf/1902.09914) |
| ParT | scratch | 0.94 | 0.9858 | 413 ± 16 | 1602 ± 81 | [2202.03772 T5](https://arxiv.org/pdf/2202.03772) |
| Transformer | scratch | 0.9393 | 0.9855 | 389 ± 6 | 1613 ± 118 | [2508.14898 T8](https://arxiv.org/pdf/2508.14898) |
| LorentzNet | scratch | 0.942 | 0.9868 | 498 ± 18 | 2195 ± 173 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| CGENN | scratch | 0.942 | 0.9869 | 500 | 2172 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| PELICAN | scratch | 0.9426 | 0.987 | — | 2250 ± 75 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| ParticleNet | fine-tuned | 0.942 | 0.9866 | 487 ± 9 | 1771 ± 80 | [2202.03772 T5](https://arxiv.org/pdf/2202.03772) |
| OmniLearn | fine-tuned | 0.942 | 0.9872 | 568 ± 9 | 2647 ± 192 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| ParT | fine-tuned | 0.944 | 0.9877 | 691 ± 15 | 2766 ± 130 | [2202.03772 T5](https://arxiv.org/pdf/2202.03772) |
| MIParT-L | fine-tuned | 0.944 | 0.9878 | 640 ± 10 | 2789 ± 133 | [2407.08682 TII](https://arxiv.org/pdf/2407.08682) |
| L-GATr | fine-tuned | 0.9446 | 0.98793 | 651 ± 11 | 2894 ± 84 | [2411.00446 T2](https://arxiv.org/pdf/2411.00446) |
| L-GATr-slim (2M) | fine-tuned | 0.9442 | 0.9879 | 655 ± 5 | 2927 ± 70 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |

## Additional quark–gluon references

Full PID can convey particle species information suppressed by coarse detector categories. Groupings follow source descriptions. No paired jets or common training budget are assumed.

| Method | Recipe | Acc. | AUC | R50 | R30 | Table |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ParticleNet exp | scratch | 0.84 | 0.9116 | 39.8 ± 0.2 | 98.6 ± 1.3 | [2202.03772 T6](https://arxiv.org/pdf/2202.03772) |
| ParT exp | fine-tuned | 0.843 | 0.9151 | 42.4 ± 0.2 | 107.9 ± 0.5 | [2202.03772 T6](https://arxiv.org/pdf/2202.03772) |
| OmniLearn | fine-tuned | 0.844 | 0.9159 | 43.7 ± 0.3 | 107.7 ± 1.5 | [2510.24066 TIII](https://arxiv.org/pdf/2510.24066) |
| OmniLearned-s | fine-tuned | 0.844 | 0.9153 | 42.9 ± 0.2 | 108 ± 0.5 | [2510.24066 TIII](https://arxiv.org/pdf/2510.24066) |
| ParT full | scratch | 0.849 | 0.9203 | 47.9 ± 0.5 | 129.5 ± 0.9 | [2407.08682 TIII](https://arxiv.org/pdf/2407.08682) |
| MIParT full | scratch | 0.851 | 0.9215 | 49.3 ± 0.4 | 133.9 ± 1.4 | [2407.08682 TIII](https://arxiv.org/pdf/2407.08682) |
| PELICAN | scratch | 0.8551 | 0.9252 | 52.3 ± 0.3 | 149.8 ± 2.4 | [2505.03258 T2](https://arxiv.org/pdf/2505.03258) |
| MIParT-L full | fine-tuned | 0.853 | 0.9237 | 51.9 ± 0.5 | 141.4 ± 1.5 | [2407.08682 TIII](https://arxiv.org/pdf/2407.08682) |

## JetClass with 10M training jets

Background rejection against QCD at 50% signal efficiency for the listed hadronic channels. AUC follows each paper. IAFormer-L supplies the rejection columns without the two aggregate values in that table.

| Model | Acc. | AUC | H→bb | H→cc | H→4q | t→bqq′ | W→qq′ | Z→qq | Table |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ParticleNet | 0.837 | 0.9837 | 5848 | 2070 | 770 | 5495 | 307 | 253 | [2202.03772 T3](https://arxiv.org/pdf/2202.03772) |
| ParT | 0.85 | 0.986 | 8734 | 3040 | 1274 | 12579 | 431 | 324 | [2202.03772 T3](https://arxiv.org/pdf/2202.03772) |
| MIParT-L | 0.85 | 0.9861 | 8000 | 3003 | 1281 | 16529 | 440 | 336 | [2407.08682 TV](https://arxiv.org/pdf/2407.08682) |
| IAFormer-L | — | — | 8264 | 2968 | 1280 | 14314 | 423 | 345 | [2505.03258 T3](https://arxiv.org/pdf/2505.03258) |
| L-GATr | 0.859 | 0.9875 | 9804 | 3883 | 1791 | 24691 | 506 | 373 | [2411.00446 T5](https://arxiv.org/pdf/2411.00446) |

## JetClass with 100M training jets

The two rejection columns use 50% signal efficiency. H100 training hours, forward FLOPs, memory and learnable parameters are the first source’s reported costs. They do not predict laptop requirements.

| Model | Acc. | AUC | H→bb | t→bqq′ | Hours | FLOPs (M) | Memory (G) | Params (K) | Tables |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer | 0.855 | 0.9867 | 10753 | 24390 | 15 | 210 | 2.3 | 1979 | [2512.17011 T2–3](https://arxiv.org/pdf/2512.17011) |
| ParT | 0.861 | 0.9877 | 10638 | 32787 | 33 | 211 | 13.3 | 2141 | [2512.17011 T2–3](https://arxiv.org/pdf/2512.17011) |
| MIParT-L | 0.861 | 0.9878 | 10753 | 31250 | 43 | 225 | 53.6 | 2380 | [2512.17011 T2–3](https://arxiv.org/pdf/2512.17011) |
| LLoCa-Transformer | 0.864 | 0.9882 | 11628 | 39216 | 28 | 219 | 4.1 | 1980 | [2512.17011 T2–3](https://arxiv.org/pdf/2512.17011) |
| LLoCa-ParT | 0.864 | 0.9882 | 11561 | 41667 | 66 | 315 | 19.9 | 2160 | [2512.17011 T2–3](https://arxiv.org/pdf/2512.17011) |
| L-GATr | 0.866 | 0.9885 | 12987 | 47619 | 166 | 2060 | 19.0 | 1079 | [2512.17011 T2–3](https://arxiv.org/pdf/2512.17011) |
| L-GATr-slim | 0.866 | 0.9885 | 12121 | 40113 | 27 | 329 | 8.1 | 2031 | [2512.17011 T2–3](https://arxiv.org/pdf/2512.17011) |

## Separate JetClass implementation study

The arrows indicate changes reported after compiler, kernel and geometric-product optimizations. Keep these profiles distinct from the original rejection measurements. The table reports runs without automatic mixed precision.

| Model | Acc. | AUC | Time (h) | FLOPs (M) | Memory (G) | Table |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer | 0.855 | 0.9867 | 15 → 9 | 210 | 2.3 | [2608.02735 T2](https://arxiv.org/pdf/2608.02735) |
| ParT | 0.861 | 0.9878 | 33 → 19 | 211 | 13.3 → 7.2 | [2608.02735 T2](https://arxiv.org/pdf/2608.02735) |
| L-GATr sparse | 0.865 | 0.9885 | 166 → 63 | 2060 → 352 | 19.0 → 16.8 | [2608.02735 T2](https://arxiv.org/pdf/2608.02735) |
| L-GATr dense | 0.865 | 0.9885 | 166 → 57 | 2060 → 1999 | 19.0 → 14.3 | [2608.02735 T2](https://arxiv.org/pdf/2608.02735) |
| L-GATr-slim | 0.866 | 0.9885 | 27 → 16 | 329 | 8.1 | [2608.02735 T2](https://arxiv.org/pdf/2608.02735) |
| LLoCa-Transformer | 0.864 | 0.9882 | 28 → 12 | 219 | 4.1 | [2608.02735 T2](https://arxiv.org/pdf/2608.02735) |
<!-- END other -->

[Primary transcription](../results/_literature.json) · [Additional tables](../results/_comparison_tables.json) · [Pre-audit landscape with historical forecasts and interpretations](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/reports/state-of-the-art-review.md)

The local publication intentionally separates published examples, local test scores and future plans. Implied budgets, architecture speedups and rejection forecasts from other hardware have no status as local measurements.


## Comparability under a generator change

[Butter et al., Fig. 5](https://arxiv.org/pdf/2212.10493) give four combinations of training and testing simulation. The [local comparison](reviews/qg-comparison.md) fixes training to the light-flavor Pythia sample and changes only the test generator. Their Bayesian ParticleNet-Lite and our slim transformer differ in inputs, architecture, batching and learning procedure. The data sources [Pythia](https://zenodo.org/records/3164691) and [Herwig](https://zenodo.org/records/3066475) contain multiple flavor choices. Even using the same source does not establish row alignment. Keep the across-paper comparison qualitative. No leaderboard ranking or detector-performance bound follows.
