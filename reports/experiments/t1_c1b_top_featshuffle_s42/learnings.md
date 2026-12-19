# Learnings: `T1-C1b` (`t1_c1b_top_featshuffle_s42`)

1. **Zero Evaluation Leakage Confirmed**: Evaluating frozen `T1-M2v2` (`step 75,000`, which achieves `AUC = 0.98674` on real test jets) on across-jet feature-shuffled test jets yields exact random chance (`AUC = 0.49857 [0.49673, 0.50015]`, `R50 = 1.992`, `R30 = 3.324`, `DCorr = 0.0`).
2. **Metadata Propagation Verified**: Review Pass 3 C4's checkpoint-metadata propagation cleanly persisted `best_step = 75000` and `best_checkpoint` into the standalone `eval_only=True` result JSON.
3. **Timing Note**: Full 403k val + 404k test FP32 evaluation + mass sculpting + 500-bootstrap on RTX 5070 takes `8m 23s` (`~3m 30s` per 400k split with bucketed CUDA Graphs at `eval_batch_size=64`).
