# Early Top fit 16 · Coupling only

[Fixed design](../../reviews/early-factorial-plan.md) · [Matched analysis and definitions](../../reviews/early-factorial.md) · [Learnings](learnings.md)

Seed 2147167773, code 10 (coupling only). 159,751 QCD and 160,249 top training rows. 2,327,284 parameters, 2,310,900 flagged trainable. A disabled projection can retain its trainable flag but its gradient signal is zero. The binary multipliers must also be applied when restoring the weights.

| Updates | Raw validation NLL | Accuracy | AUC | R50 | R30 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2500 | 0.172432 | 0.930656 | 0.981369 | 214.38 | 601.92 | 0.014524 |

[Execution record](../../../results/early_top/cell-16.json) · [Both logits](../../../results/early_top/cell-16.npz) · [Code](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/3ad49e54971d7d9705064e1beddde6486f3f639d) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/main/top_early_2147167773_10)

Wall time to capture 880.5 s on NVIDIA GeForce RTX 5070 Laptop GPU. Peak allocated 2.31 GiB. Whole GPU at 14/14 training logs had median activity 33.5% and maximum sampled memory use 4.48 GiB. Sampled maxima for host CPU and RAM were 19.4% and 17.74 GiB. Retained 0 interrupted training logs. No cloud billing.

## Examples from the same validation panel

First four jets per class in panel order, interleaved by label. The columns give the raw probability of a top jet. The two digits enable coupling and pair bias, in that order. Dashes mark unmeasured cells. Counts and kinematics use the capped input.

| Val row | Label | Particles | pT (GeV) | Mass (GeV) | 11 | 00 | 10 | 01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 102400 | QCD | 22 | 593.79 | 43.41 | 0.00008 | 0.00007 | 0.00007 | 0.00005 |
| 102430 | Top | 64 | 555.92 | 177.48 | 0.98054 | 0.96965 | 0.98744 | 0.98533 |
| 102401 | QCD | 33 | 649.20 | 69.26 | 0.00050 | 0.00207 | 0.00062 | 0.00165 |
| 102431 | Top | 48 | 581.72 | 102.53 | 0.05411 | 0.14995 | 0.08834 | 0.07160 |
| 102402 | QCD | 42 | 622.84 | 78.12 | 0.00068 | 0.00152 | 0.00054 | 0.00161 |
| 102432 | Top | 52 | 619.64 | 148.91 | 0.87030 | 0.93467 | 0.90407 | 0.90974 |
| 102403 | QCD | 75 | 576.53 | 264.56 | 0.62769 | 0.64397 | 0.53850 | 0.65998 |
| 102433 | Top | 48 | 579.66 | 163.83 | 0.99126 | 0.98746 | 0.99411 | 0.99154 |
