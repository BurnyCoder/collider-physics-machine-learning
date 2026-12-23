# Interruption before the first QG checkpoint

**23 December 2026. Recorded before replay.** During an application update the training process exited. The [incomplete history](../../results/qg_followup/precheckpoint.json) preserves the observations, configuration, initial tensor digest and digest of the first epoch's saved sampler state. No validation had taken place. Neither a latest nor a best trainer file existed. The exact final update before exit is unknown. The last logged update is a lower bound.

The [plan](qg-comparison-plan.md) allowed continuation from this run's own latest checkpoint. It did not specify how to reconstruct the prefix before any checkpoint exists. This is a procedural amendment. Keep the original trace directory and its checks for identical code, initial state, GPU, software, first sampler state, configuration and inputs. Archive the unfinished log separately. Replay from initialization under the [same public revision](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/bc10096241620177e6103325a7f476c589f97310) and the [published evidence snapshot](https://huggingface.co/datasets/BurnyCoder/collider-ml-reproduction/tree/42aa7531007a45630a19544666a5080486df14d6). Compare all available step numbers, epochs, rates, losses, gradient norms and gradient diagnostics at stored precision. Report any mismatch and investigate it before interpreting results.

This reconstructs a prefix, without treating it as a new seed, validation event, further updates to an existing model or a second choice of model. Device loads, timestamps and elapsed times may differ. The final history and training timer concern the reconstructed run. Report the cost of the interrupted prefix separately. Preserve the planned horizon and selection rule. No historical checkpoint is involved.

## Reconciliation

<!-- BEGIN replay -->
An app restart interrupted training before the first validation. The last logged step was 2,400 after 392.91 training seconds. Replaying from initialization matched all 9 checked fields in all 13 log entries at recorded precision. The interrupted time is additional. This is one initialization.
<!-- END replay -->

The [replayed log](../../results/qg_followup/replayed_prefix.json) carries the same source binding. The [first sampler state](../../results/qg_followup/epoch-1.npz) is the original saved array. The [verification](../../src/collider_ml/evaluation/prefix.py) checks update, epoch, applied learning rate, classification loss, total loss, pre-clipping gradient norm, the two medians of post-clipping gradient spectral norms and their ratio. See the [gradient diagnostic](../../src/collider_ml/training/optimizers.py). The two loss fields coincide under this objective. The gradient summaries are linked mathematically. They are redundant checks of reporting consistency. Matching summaries cannot establish equality of every unlogged parameter or every individual gradient.

Once training completes, [regeneration](../../scripts/regenerate_all.py) also compares the first sampler state and logged values with the final training archive. It excludes execution-specific fields from equality checks.
