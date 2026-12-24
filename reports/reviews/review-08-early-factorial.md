# Independent NeurIPS-Style Adversarial Review · Early Top 2×2 Factorial Study (Review Pass 8)

- **Date:** 2026-12-24
- **Scope:** Independent audit of the completed 32-cell validation-only Early Top 2×2 factorial experiment (`results/early_top/cell-01..32.{json,npz}`, `analysis.json`, `truth_sensitivity.json`, `losses.tsv`, `results/resources/early-01..32.json.gz`, `src/collider_ml/training/factorial_fit.py`, `src/collider_ml/evaluation/factorial*.py`, `reports/reviews/early-factorial*.md`, `README.md`, `reports/paper.pdf`, `site/data.json`, and local exported weight checkpoints).
- **Overall Assessment:** **Scientifically sound as a post hoc, validation-only early-training factorial experiment.** No methodological, leakage, or implementation defect invalidates the primary sign-test conclusions at the fixed 2,500-update horizon on this development panel. **Do not** extrapolate these early-training contrasts to the 100,000-update benchmark horizon, to unseen test data, or to claims of resolved main effects.

---

## 1. Independent Quantitative & Invariant Verification

All 32 cells (8 independent seed blocks × 4 treatments `11`/`00`/`10`/`01`) were independently audited using (a) [`scripts/verify_factorial_inputs.py`](../../scripts/verify_factorial_inputs.py), (b) [`scripts/verify_factorial_truth.py`](../../scripts/verify_factorial_truth.py), (c) [`scripts/audit_factorial.py`](../../scripts/audit_factorial.py), (d) [`scripts/verify_factorial_scores.py`](../../scripts/verify_factorial_scores.py), (e) a zero-SciPy exact-combinatorics (`math.comb`) check of [`results/early_top/losses.tsv`](../../results/early_top/losses.tsv), and (f) a local CUDA FP32 weight-restoration replay across all 32 exported `model_weights.pt` files.

| Check | Result |
| --- | --- |
| Software & input invariance | Single `software_sha256` (`7977530e2971…`), single `inputs_sha256` (`c2cdfd99635a…`), single GPU (`NVIDIA GeForce RTX 5070 Laptop GPU`), `0` restarts across all `32/32` fits |
| Matched block starts & cross-block distinctness | Identical initial parameter hash, RNG hash, training order SHA-256, and first-batch FP32 logits across all 4 arms within each block; `8` distinct initial states and `8` distinct 320,000-row permutations across blocks |
| Disabled-path gradient isolation | Final Euclidean norms of zeroed projections: `00` (`sv=0, vs=0, pair=0`), `10` (`sv∈[3.512,3.571], vs∈[2.646,2.812], pair=0`), `01` (`sv=0, vs=0, pair∈[0.3445,0.4685]`), `11` (`sv∈[3.521,3.586], vs∈[2.641,2.790], pair∈[0.3434,0.5050]`) |
| Exact binomial sign tests + Holm step-down | Independently matched `analysis.json` within `1e-15` on `p_raw` and `p_holm`, and within `1e-12` on all contrast means and seed SDs |
| Local CUDA weight-restoration replay | **`1,024,000 / 1,024,000`** exact FP32 logit matches (`32` fits × `32,000` jets), `0` decision flips, max $\|\Delta \text{logit}\| = 0.0$, max $\|\Delta p\| = 0.0$ |
| Automated test suite & linter | `405/405` `pytest` tests passing, `ruff check src tests scripts` clean, `scripts/regenerate_all.py` builds `reports/paper.pdf` with zero LaTeX errors |

### Primary Contrasts (Raw Validation NLL in Nats/Jet, Step 2,500, 32,000 Deduplicated Top Validation Jets)

| Primary contrast | Negative / 8 | Mean | Seed SD | Jet SE (conditional) | Exact two-sided $p$ | Holm $p$ | Registered verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Coupling $D_C$ | `7/8` | `-0.002928` | `0.002742` | `0.000229` | `0.0703125` | `0.140625` | Unresolved |
| Pair bias $D_P$ | `1/8` | `+0.001666` | `0.003044` | `0.000190` | `0.0703125` | `0.140625` | Unresolved; positive mean contradicts predicted reduction |
| Interaction $D_{CP}$ | `8/8` | `-0.004325` | `0.002714` | `0.000405` | `0.0078125` | **`0.0234375`** | **Negative interaction ($p_{\text{Holm}} < 0.05$)** |

Descriptive arm means across the 8 seeds (32,000 validation jets):
- `11` Both: NLL `0.175872`, Acc `92.934%`, AUC `0.980508`, R50 `201.66`, R30 `635.45`, ECE `0.00804`
- `10` Coupling only: NLL `0.176368`, Acc `92.918%`, AUC `0.980508`, R50 `205.08`, R30 `570.18`, ECE `0.00958`
- `00` Neither (control): NLL `0.177133`, Acc `92.855%`, AUC `0.980348`, R50 `202.29`, R30 `624.47`, ECE `0.00699`
- `01` Pair bias only: NLL `0.180962`, Acc `92.722%`, AUC `0.979455`, R50 `185.91`, R30 `549.93`, ECE `0.00979`

Simple effects illuminate the mechanism behind the significant `8/8` negative interaction: enabling Pair Bias **without** Coupling (`P0 = 01 − 00`) worsened early loss in `7/8` seeds (mean `+0.003828`, SD `0.003806`) and degraded every secondary metric (Acc, AUC, R50, R30, ECE). Adding Coupling **with** Pair Bias active (`C1 = 11 − 01`) reduced loss in `8/8` seeds (mean `-0.005090`, SD `0.003519`), whereas enabling both together relative to neither (`11 − 00`) gave `4/8` negative seeds (mean `-0.001262`, SD `0.003547`).

---

## 2. Adversarial Red-Team Critique & Potential Confounders

1. **Major — Early Horizon (2,500 Updates) Cannot Decide Full-Horizon (100,000-Update) Superiority.**
   - These runs cover only the first `2.5%` of the 100,000-step M2v3 schedule (1,000-step linear warm-up + 1,500 cosine steps near peak learning rate `5e-4`, `320,000` jets = `~0.266` epochs). The pair encoder (`5 -> 32 -> 32 -> 8`) starts with zero-initialized `fc_out` (`W_out = 0, b_out = 0`), blocking gradient flow into upstream pair-encoder layers at step 0 (`docs/architecture.md`), whereas the backbone warms up immediately. At `2,500` updates, `Pair bias only` (`01`) may still be paying an early optimization/transience tax that could differ—or persist—at `100,000` updates.
2. **Major — Between-Seed Dispersion Dominates Conditional Jet Sampling Uncertainty (`6.7×–16×`).**
   - Across the three primary contrasts, between-seed SD (`0.00271–0.00304` nats/jet) is `6.7×` to `16.0×` larger than the conditional paired jet SE (`0.00019–0.00041` nats/jet). This confirms empirically that single-seed test-set bootstrap intervals severely underestimate true replication variance across initializations and training orders ([Bouthillier et al., 2021](https://arxiv.org/abs/2103.03098)).
3. **Major — Decoupled Weight Decay and Parameter-Count Asymmetry in Masked Arms.**
   - By design ([`early-factorial-plan.md`](early-factorial-plan.md)), zero multipliers keep tensor shapes and FLOPs matched across arms (`2,327,284` allocated params; `873–907 s` per cell) while sending zero forward signal and zero data gradient through disabled paths. However: (a) effective trainable capacity varies across arms (`11` > `10` > `01` > `00`), so a wider capacity-matched `00` control was not tested here; (b) `00` is our masked model, not an independent fit of upstream `L-GATr-slim`; (c) disabled non-zero-initialized layers inside `pair_encoder` (hidden layers before zeroed `fc_out`) still undergo decoupled AdamW weight decay, though `pair_encoder` outputs are strictly multiplied by `0` in `00`/`10`.
4. **Moderate — Development Panel Exposure & Remaining Overlap Caveats.**
   - The 32,000-jet panel (`rows 102,400–134,761`) sits outside earlier validation-selection prefixes and shuffled-label control panels and removes exact/rounded/capped matches to training and earlier validation copies. On the stricter truth-momentum-filtered subset (`31,675` jets, dropping `325` signal jets), `0/8` seed signs and `0/4` mean signs changed. Nevertheless, `val.csr.h5` was previously accessed for calibration and diagnostics in the main study, and background QCD jets lack a generator-truth momentum key, so independence of simulated events cannot be guaranteed. In addition, the historical shuffled-label control anomaly (`C1a` and [`validation-controls.md`](validation-controls.md)) remains unresolved.
5. **Moderate — Low Power of the 8-Seed Two-Sided Sign Test.**
   - With $n = 8$ blocks and 3-test Holm correction at $\alpha = 0.05$, only an `8/8` unanimous split ($p_{\text{raw}} = 0.0078125$, $p_{\text{Holm}} = 0.0234375$) can reject the null; `7/8` gives $p_{\text{raw}} = 0.0703125$ ($p_{\text{Holm}} = 0.140625$). Thus failing to reject $H_0$ for Coupling (`7/8` negative) or Pair Bias (`7/8` positive) is **not** evidence of null equivalence.
6. **Verified — Public Hub Mirror & Pinned Hub Replay.**
   - All 32 weight files are published to [`BurnyCoder/collider-ml-top-early-factorial`](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/93e3ed2d003ca22663f51c53bbda84fbd27ea893) (added to the study collection) and mirrored in [`BurnyCoder/collider-ml-reproduction`](https://huggingface.co/datasets/BurnyCoder/collider-ml-reproduction). Running [`scripts/replay_factorial.py`](../../scripts/replay_factorial.py) directly against pinned Hub revision `93e3ed2d003ca22663f51c53bbda84fbd27ea893` reproduced **`1,024,000 / 1,024,000`** validation logits bit-for-bit (`0` decision flips) and archived [`results/early_top/replay.json`](../../results/early_top/replay.json), [`results/early_top/replay.npz`](../../results/early_top/replay.npz), and [`results/resources/top-replay.json.gz`](../../results/resources/top-replay.json.gz).
7. **Minor — Execution-Order Balance Check.**
   - Wall times stayed stable across all 32 sequential GPU fits (`906.7 s` on cold Cell 1; `873.3–885.4 s` across Cells 2–32, `<1.4%` spread, zero thermal runaway). Mean loss by within-block position `{1: 0.178309, 2: 0.178590, 3: 0.177447, 4: 0.175989}` shows minor fluctuation well inside single-seed spread (`~0.005`), and the cyclic rotation balances every treatment arm twice in every position.

---

## 3. Claim & Artifact Audit

- Checked [`reports/reviews/early-factorial.md`](early-factorial.md), [`README.md`](../../README.md), [`reports/paper.pdf`](../paper.pdf), [`reports/model-cards/early-top.md`](../model-cards/early-top.md), [`assets/figures/early_top.png`](../../assets/figures/early_top.png), and [`site/data.json`](../../site/data.json).
- Every displayed number is programmatically regenerated by `scripts/regenerate_all.py` directly from `results/early_top/`.
- `README.md`, `early-factorial.md`, and `paper.pdf` explicitly report the negative/contradictory pair-bias main effect (`+0.001666`, `1/8` negative), the unresolved coupling main effect (`-0.002928`, `7/8` negative), the statistically significant negative interaction (`-0.004325`, `8/8` negative, Holm $p = 0.02344$), the `4/8` split for `11 − 00`, and the scope limit that early validation fits cannot establish full-horizon gains. No overclaiming or graph crimes found.
