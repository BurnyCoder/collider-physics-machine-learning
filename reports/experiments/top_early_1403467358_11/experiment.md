# Early Top fit 17 · Both

[Fixed design](../../reviews/early-factorial-plan.md) · [Matched analysis and definitions](../../reviews/early-factorial.md) · [Learnings](learnings.md)

Seed 1403467358, code 11 (both). 159,984 QCD and 160,016 top training rows. 2,327,284 parameters, 2,310,900 flagged trainable. A disabled projection can retain its trainable flag but its gradient signal is zero. The binary multipliers must also be applied when restoring the weights.

| Updates | Raw validation NLL | Accuracy | AUC | R50 | R30 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2500 | 0.176364 | 0.929312 | 0.981299 | 230.15 | 601.92 | 0.004003 |

[Execution record](../../../results/early_top/cell-17.json) · [Both logits](../../../results/early_top/cell-17.npz) · [Code](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/8bc480376886e81c452b05fb25651d0ea1f3723d) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/main/top_early_1403467358_11)

Wall time to capture 880.6 s on NVIDIA GeForce RTX 5070 Laptop GPU. Peak allocated 2.31 GiB. Whole GPU at 14/14 training logs had median activity 33.5% and maximum sampled memory use 4.47 GiB. Sampled maxima for host CPU and RAM were 21.5% and 17.74 GiB. Retained 0 interrupted training logs. No cloud billing.

## Examples from the same validation panel

First four jets per class in panel order, interleaved by label. The columns give the raw probability of a top jet. The two digits enable coupling and pair bias, in that order. Dashes mark unmeasured cells. Counts and kinematics use the capped input.

| Val row | Label | Particles | pT (GeV) | Mass (GeV) | 11 | 00 | 10 | 01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 102400 | QCD | 22 | 593.79 | 43.41 | 0.00003 | 0.00000 | 0.00002 | 0.00000 |
| 102430 | Top | 64 | 555.92 | 177.48 | 0.97421 | 0.98398 | 0.96557 | 0.98692 |
| 102401 | QCD | 33 | 649.20 | 69.26 | 0.00030 | 0.00037 | 0.00022 | 0.00015 |
| 102431 | Top | 48 | 581.72 | 102.53 | 0.02511 | 0.06896 | 0.02159 | 0.07127 |
| 102402 | QCD | 42 | 622.84 | 78.12 | 0.00036 | 0.00026 | 0.00017 | 0.00013 |
| 102432 | Top | 52 | 619.64 | 148.91 | 0.68908 | 0.66398 | 0.60629 | 0.54003 |
| 102403 | QCD | 75 | 576.53 | 264.56 | 0.14414 | 0.21446 | 0.25349 | 0.21101 |
| 102433 | Top | 48 | 579.66 | 163.83 | 0.98486 | 0.97975 | 0.98149 | 0.95177 |
