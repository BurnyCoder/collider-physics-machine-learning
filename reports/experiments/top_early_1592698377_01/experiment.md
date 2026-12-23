# Early Top fit 7 · Pair bias only

[Fixed design](../../reviews/early-factorial-plan.md) · [Matched analysis and definitions](../../reviews/early-factorial.md) · [Learnings](learnings.md)

Seed 1592698377, code 01 (pair bias only). 160,081 QCD and 159,919 top training rows. 2,327,284 parameters, 2,310,900 flagged trainable. A disabled projection can retain its trainable flag but its gradient signal is zero. The binary multipliers must also be applied when restoring the weights.

| Updates | Raw validation NLL | Accuracy | AUC | R50 | R30 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2500 | 0.179012 | 0.927813 | 0.980586 | 211.49 | 680.43 | 0.008541 |

[Execution record](../../../results/early_top/cell-07.json) · [Both logits](../../../results/early_top/cell-07.npz) · [Code](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/cc69908ce43cb4b0020bcb8725500f78c07b5115) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/main/top_early_1592698377_01)

Wall time to capture 882.6 s on NVIDIA GeForce RTX 5070 Laptop GPU. Peak allocated 2.31 GiB. Whole GPU at 14/14 training logs had median activity 33% and maximum sampled memory use 4.48 GiB. Sampled maxima for host CPU and RAM were 22.3% and 17.78 GiB. Retained 0 interrupted training logs. No cloud billing.

## Examples from the same validation panel

First four jets per class in panel order, interleaved by label. The columns give the raw probability of a top jet. The two digits enable coupling and pair bias, in that order. Dashes mark unmeasured cells. Counts and kinematics use the capped input.

| Val row | Label | Particles | pT (GeV) | Mass (GeV) | 11 | 00 | 10 | 01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 102400 | QCD | 22 | 593.79 | 43.41 | 0.00026 | 0.00015 | 0.00020 | 0.00026 |
| 102430 | Top | 64 | 555.92 | 177.48 | 0.98861 | 0.99244 | 0.98534 | 0.97868 |
| 102401 | QCD | 33 | 649.20 | 69.26 | 0.00499 | 0.00416 | 0.00271 | 0.00406 |
| 102431 | Top | 48 | 581.72 | 102.53 | 0.19406 | 0.19321 | 0.19595 | 0.15647 |
| 102402 | QCD | 42 | 622.84 | 78.12 | 0.00770 | 0.00755 | 0.00296 | 0.00532 |
| 102432 | Top | 52 | 619.64 | 148.91 | 0.88792 | 0.95985 | 0.93783 | 0.92788 |
| 102403 | QCD | 75 | 576.53 | 264.56 | 0.44373 | 0.56304 | 0.75714 | 0.71157 |
| 102433 | Top | 48 | 579.66 | 163.83 | 0.98611 | 0.99389 | 0.99234 | 0.98573 |
