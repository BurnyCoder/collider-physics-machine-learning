# Pre-Fit Protocol · Full-Horizon Single-Factor Top Ablations (`T1-A3-Reg` & `T1-A1-Reg`)

> **Reader’s note, 27 December 2026.** The [original text](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/e3ab899/reports/reviews/full-ablation-plan.md) follows unchanged. The configured horizon does not establish convergence. In the [early analysis](../../results/early_top/analysis.json), C1 compares both additions with pair bias alone. C0 compares coupling alone with neither. The ratio in the limitations compares across-seed **standard deviation** with conditional jet **standard error**, two different measures of spread. The [actual input mask](../../results/frozen/top.npz) is the `test_keep` array, not a standalone file. See [run status](../runs.md) before interpreting the future tense below.

**24 December 2026 · Exploratory single-seed follow-up specified before fitting either ablation.** The original Top benchmark evaluations (`M2v3`, `B1`, `B2`, seed 42), the [independent review](independent-review.md), the [QG follow-up](qg-comparison.md), and the 32-cell validation-only [Early Top 2×2 factorial study](early-factorial.md) (`2,500` updates) are already complete and visible. Therefore, these runs are **exploratory single-seed full-horizon comparisons** on the canonical Top benchmark—not blinded confirmatory multi-seed tests. All historical frozen results, paused checkpoints (`M1`, `B5a`), and preregistered decision rules remain untouched.

## Motivation from the 32-Cell Early Top Factorial Study

Across 8 independent seeds at `2,500` updates (`32,000` deduplicated Top validation jets), the [early factorial study](early-factorial.md) found:
- A statistically significant negative interaction $D_{CP}$ (`8/8` negative, mean `-0.004325` nats/jet, Holm $p = 0.02344$).
- `Pair bias only` (`01`) worsened early loss in `7/8` seeds (`01 − 00` mean `+0.003828` nats/jet) and trailed on every secondary metric.
- `Coupling only` (`10`) improved over `Neither` (`00`) on mean loss (`0.176368` vs `0.177133`) and achieved `8/8` negative conditional effect `C1 = 11 − 01` (mean `-0.005090`).

A central open question is whether those early-horizon component patterns persist after full convergence (`100,000` updates, `~10.6` epochs), or whether the zero-initialized rest-frame pair encoder catches up and provides an additive gain over `Coupling only` at full scale.

## Fixed Execution Order & Unchanged Recipes

Both runs reuse the pre-existing, unmodified YAML recipes from [`configs/`](../../configs/) at seed `42` in FP32 with CUDA graphs and live 2-second NVML/psutil resource observation (`scripts/sample_resources.py`):

1. **Run 1 — `T1-A3-Reg` (`t1_a3_reg_no_lund_bias_s42`)** via [`configs/t1_a3_reg_no_lund_bias.yaml`](../../configs/t1_a3_reg_no_lund_bias.yaml):
   - `use_coupled_glu: true`, `use_pair_bias: false` (Coupling ONLY; removes the rest-frame pair bias from `M2v3`).
   - Optimizer: split Muon (`lr=5e-4, wd=0.15`) + auxiliary AdamW (`lr=3e-4, wd=0.01`), `100,000` updates (`batch_size=32, grad_accum_steps=4`), `1,000` warm-up steps, cosine decay to `0.01`, dropout `0.05`, validation every `5,000` steps (`64,000`-jet prefix, selecting best checkpoint strictly by validation ROC AUC).
2. **Run 2 — `T1-A1-Reg` (`t1_a1_reg_no_coupled_glu_s42`)** via [`configs/t1_a1_reg_no_coupled_glu.yaml`](../../configs/t1_a1_reg_no_coupled_glu.yaml):
   - `use_coupled_glu: false`, `use_pair_bias: true`, `pair_bias_mode: lund_rest`, `pair_smooth_floors: true` (Pair bias ONLY; removes the bidirectional coupled GLU projections from `M2v3`).
   - Identical optimizer, batching, schedule, dropout, and validation-selection rule.

No hyperparameters, stopping rules, or architectures will be altered during or after fitting. After each fit completes:
1. Archive its 2-second hardware trace (`results/resources/t1-a3-reg.json.gz`, `results/resources/t1-a1-reg.json.gz`).
2. Independently recompute all validation and test metrics from saved `predictions.npz` using [`src/collider_ml/evaluation/evidence.py`](../../src/collider_ml/evaluation/evidence.py) on all three fixed Top test panels:
   - **Full canonical test** (`404,000` jets)
   - **Whole-input deduplicated filtered test** (`396,909` jets, matching `results/frozen/top_test_keep.npy` with validation temperature refit on unique non-training validation rows)
   - **Stricter truth-momentum-filtered test** (`391,312` jets, raw predictions)
3. Compute paired class-stratified bootstrap 95% intervals (`2,000` draws, RNG seed `42`, identical jet rows) against frozen `M2v3`, `B2`, and `B1` predictions archived in `results/frozen/`.
4. Publish weights, config, metrics, and example predictions to Hugging Face via `scripts/upload_hf.py` (added to the study collection), regenerate reports/paper/site, run an independent adversarial review, merge via PR to `main`, and sync `BurnyCoder/collider-ml-reproduction`.

## Primary Estimands, Predictions & Limitations

- **Primary metric:** Uncalibrated mean Top test negative log likelihood (`NLL`, nats/jet, lower is better) on both full and deduplicated filtered panels, paired jet-by-jet against `M2v3`, `B2`, and `B1`.
- **Secondary metrics:** Temperature-scaled `NLL(T)`, `Accuracy`, `ROC AUC`, `R50`, `R30`, `Brier`, `ECE`, `ECE(T)`, linear probe `R²`, QCD mass sculpting (`dCor`, `JSD`, mass-windowed `R50`), and FP32 joint/fixed-lab Lorentz boost drift ($\gamma \in \{1, 1.5, 2, 3, 5\}$).
- **Directional checks (exploratory, single seed 42):**
  - Under $H_2$, `M2v3` (`11`) is predicted to have lower test `NLL` than `T1-A3-Reg` (`10`). Observing `M2v3 − T1-A3-Reg >= 0` contradicts a full-horizon pair-bias gain on this seed.
  - Under $H_{1a}$, `M2v3` (`11`) is predicted to have lower test `NLL` than `T1-A1-Reg` (`01`), and we test whether `T1-A1-Reg` (`01`) still lags same-width `B1` (`00`) after `100,000` updates.
  - Once both runs finish, we report the single-seed full-horizon 2×2 contrasts ($D_C, D_P, D_{CP}$) across `M2v3` (`11`), `T1-A3-Reg` (`10`), `T1-A1-Reg` (`01`), and `B1` (`00`) alongside the 8-seed early factorial results.
- **Explicit confounders & limits (disclosed upfront):**
  1. **Single training seed (`42`)**: Paired jet bootstrap intervals condition on fixed trained checkpoints and do **not** capture training-seed variance (which was `6.7×–16×` larger than conditional jet SE in our early study).
  2. **Code & restart differences vs historical `M2v3`/`B1`/`B2`**: Historical `M2v3` had a mid-pass restart at step `80,000`, and historical runs predated the CUDA-graph warm-up RNG isolation fix (`docs/reproducibility.md#training-evaluation-and-restart`). `T1-A3-Reg` and `T1-A1-Reg` run under the current deterministic warm-up implementation.
  3. **Top split overlap & historical `C1a` control failure**: All Top test comparisons inherit the documented split overlaps and prior benchmark exposure; reporting both full and strictly filtered panels quantifies direct test-row impact without removing training exposure.

## Run-ID Preservation Addendum (28 December 2026)

An initial attempt of `T1-A3-Reg` (`t1_a3_reg_no_lund_bias_s42`) on 24 December 2026 was interrupted externally at training step `15,000` (`last_validation_step = 10,000`; archived in [`results/_partial_top.json`](../../results/_partial_top.json) and verified in the [CPU audit](cpu-audit.md)). To honor the preservation rule in [`AGENTS.md`](../../AGENTS.md) ("Preserve partial records and the existing checkpoint IDs"), the partial checkpoint directory, raw JSONL trace (`logs/t1_a3_reg_no_lund_bias_s42_metrics.jsonl`), and `results/_partial_top.json` remain strictly untouched.

Before launching any new GPU fit, we fix the execution identifiers and scope:
1. **Run 1 (`T1-A3-Reg`, Coupling only):** Executes unmodified [`configs/t1_a3_reg_no_lund_bias.yaml`](../../configs/t1_a3_reg_no_lund_bias.yaml) from scratch via [`scripts/train.py`](../../scripts/train.py) under the distinct run ID `t1_a3_reg_followup_s42` (`--run-id t1_a3_reg_followup_s42`), wrapped in [`scripts/sample_resources.py`](../../scripts/sample_resources.py) and archived under tag `t1-a3-reg-followup`.
2. **Run 2 (`T1-A1-Reg`, Pair bias only):** Executes unmodified [`configs/t1_a1_reg_no_coupled_glu.yaml`](../../configs/t1_a1_reg_no_coupled_glu.yaml) from scratch under `t1_a1_reg_no_coupled_glu_s42` (which has no prior partial checkpoint or log), wrapped in [`scripts/sample_resources.py`](../../scripts/sample_resources.py) and archived under tag `t1-a1-reg`.
3. **Evaluation & Scope Clarifications:**
   - The `100,000`-update limit is a fixed scheduled update budget (matching `M2v3`, `B1`, and `B2`); it does not establish empirical convergence.
   - Filtered-panel evaluation uses the `test_keep` and `val_keep` arrays inside [`results/frozen/top.npz`](../../results/frozen/top.npz) (`396,909` deduplicated test jets, with validation temperature refit on unique non-training validation rows) alongside the full canonical panel (`404,000` jets) and truth-filtered panel (`391,312` jets).
   - Every completed model will be independently verified, reviewed in `reports/reviews/`, uploaded with weights and example outputs to the study Hugging Face collection, merged via pull request to `main`, and mirrored to `BurnyCoder/collider-ml-reproduction` before starting the next fit.
