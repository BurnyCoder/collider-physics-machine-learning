# Early Top fit 19 · Coupling only

[Fixed design](../../reviews/early-factorial-plan.md) · [Matched analysis and definitions](../../reviews/early-factorial.md) · [Learnings](learnings.md)

Seed 1403467358, code 10 (coupling only). 159,984 QCD and 160,016 top training rows. 2,327,284 parameters, 2,310,900 flagged trainable. A disabled projection can retain its trainable flag but its gradient signal is zero. The binary multipliers must also be applied when restoring the weights.

| Updates | Raw validation NLL | Accuracy | AUC | R50 | R30 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2500 | 0.176254 | 0.928906 | 0.981185 | 223.57 | 601.92 | 0.005369 |

[Execution record](../../../results/early_top/cell-19.json) · [Both logits](../../../results/early_top/cell-19.npz) · [Code](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/0ae51961de5f7d5fbaa928e66bd6ab2dde002a45) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/main/top_early_1403467358_10)

Wall time to capture 883.5 s on NVIDIA GeForce RTX 5070 Laptop GPU. Peak allocated 2.31 GiB. Whole GPU at 14/14 training logs had median activity 34% and maximum sampled memory use 4.48 GiB. Sampled maxima for host CPU and RAM were 21.6% and 18.09 GiB. Retained 0 interrupted training logs. No cloud billing.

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
