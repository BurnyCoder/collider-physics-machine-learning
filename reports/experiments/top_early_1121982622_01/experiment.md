# Early Top fit 26 · Pair bias only

[Fixed design](../../reviews/early-factorial-plan.md) · [Matched analysis and definitions](../../reviews/early-factorial.md) · [Learnings](learnings.md)

Seed 1121982622, code 01 (pair bias only). 160,564 QCD and 159,436 top training rows. 2,327,284 parameters, 2,310,900 flagged trainable. A disabled projection can retain its trainable flag but its gradient signal is zero. The binary multipliers must also be applied when restoring the weights.

| Updates | Raw validation NLL | Accuracy | AUC | R50 | R30 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2500 | 0.184685 | 0.927875 | 0.978212 | 150.48 | 422.97 | 0.009767 |

[Execution record](../../../results/early_top/cell-26.json) · [Both logits](../../../results/early_top/cell-26.npz) · [Code](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/d84f6f4a72ca87ea8daf2999fbcecb7ffe6caeff) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/main/top_early_1121982622_01)

Wall time to capture 882.7 s on NVIDIA GeForce RTX 5070 Laptop GPU. Peak allocated 2.31 GiB. Whole GPU at 14/14 training logs had median activity 33.5% and maximum sampled memory use 4.46 GiB. Sampled maxima for host CPU and RAM were 17.3% and 18.07 GiB. Retained 0 interrupted training logs. No cloud billing.

## Examples from the same validation panel

First four jets per class in panel order, interleaved by label. The columns give the raw probability of a top jet. The two digits enable coupling and pair bias, in that order. Dashes mark unmeasured cells. Counts and kinematics use the capped input.

| Val row | Label | Particles | pT (GeV) | Mass (GeV) | 11 | 00 | 10 | 01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 102400 | QCD | 22 | 593.79 | 43.41 | 0.00017 | 0.00003 | 0.00009 | 0.00006 |
| 102430 | Top | 64 | 555.92 | 177.48 | 0.98524 | 0.97649 | 0.98357 | 0.98856 |
| 102401 | QCD | 33 | 649.20 | 69.26 | 0.00267 | 0.00064 | 0.00150 | 0.00226 |
| 102431 | Top | 48 | 581.72 | 102.53 | 0.24572 | 0.12061 | 0.15737 | 0.11941 |
| 102402 | QCD | 42 | 622.84 | 78.12 | 0.00185 | 0.00020 | 0.00243 | 0.00139 |
| 102432 | Top | 52 | 619.64 | 148.91 | 0.94026 | 0.92264 | 0.90763 | 0.96622 |
| 102403 | QCD | 75 | 576.53 | 264.56 | 0.09159 | 0.12761 | 0.09456 | 0.28670 |
| 102433 | Top | 48 | 579.66 | 163.83 | 0.99329 | 0.99276 | 0.99120 | 0.99845 |
