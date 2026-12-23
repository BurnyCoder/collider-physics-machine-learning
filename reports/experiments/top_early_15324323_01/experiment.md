# Early Top fit 10 · Pair bias only

[Fixed design](../../reviews/early-factorial-plan.md) · [Matched analysis and definitions](../../reviews/early-factorial.md) · [Learnings](learnings.md)

Seed 15324323, code 01 (pair bias only). 160,067 QCD and 159,933 top training rows. 2,327,284 parameters, 2,310,900 flagged trainable. A disabled projection can retain its trainable flag but its gradient signal is zero. The binary multipliers must also be applied when restoring the weights.

| Updates | Raw validation NLL | Accuracy | AUC | R50 | R30 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2500 | 0.188807 | 0.924844 | 0.977225 | 142.27 | 411.84 | 0.015185 |

[Execution record](../../../results/early_top/cell-10.json) · [Both logits](../../../results/early_top/cell-10.npz) · [Code](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/c4d0c21a97da40f19237d2b892481a6813af7146) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/main/top_early_15324323_01)

Wall time to capture 878.9 s on NVIDIA GeForce RTX 5070 Laptop GPU. Peak allocated 2.31 GiB. Whole GPU at 14/14 training logs had median activity 33% and maximum sampled memory use 4.47 GiB. Sampled maxima for host CPU and RAM were 25.1% and 18.17 GiB. Retained 0 interrupted training logs. No cloud billing.

## Examples from the same validation panel

First four jets per class in panel order, interleaved by label. The columns give the raw probability of a top jet. The two digits enable coupling and pair bias, in that order. Dashes mark unmeasured cells. Counts and kinematics use the capped input.

| Val row | Label | Particles | pT (GeV) | Mass (GeV) | 11 | 00 | 10 | 01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 102400 | QCD | 22 | 593.79 | 43.41 | 0.00003 | 0.00000 | 0.00001 | 0.00001 |
| 102430 | Top | 64 | 555.92 | 177.48 | 0.99261 | 0.99232 | 0.99290 | 0.98010 |
| 102401 | QCD | 33 | 649.20 | 69.26 | 0.00083 | 0.00026 | 0.00012 | 0.00038 |
| 102431 | Top | 48 | 581.72 | 102.53 | 0.07601 | 0.06392 | 0.02727 | 0.03940 |
| 102402 | QCD | 42 | 622.84 | 78.12 | 0.00100 | 0.00032 | 0.00013 | 0.00111 |
| 102432 | Top | 52 | 619.64 | 148.91 | 0.90399 | 0.92084 | 0.84850 | 0.80747 |
| 102403 | QCD | 75 | 576.53 | 264.56 | 0.63524 | 0.67920 | 0.65535 | 0.62616 |
| 102433 | Top | 48 | 579.66 | 163.83 | 0.99266 | 0.99473 | 0.98969 | 0.98286 |
