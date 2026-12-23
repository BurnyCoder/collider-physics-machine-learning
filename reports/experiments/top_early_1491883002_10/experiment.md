# Early Top fit 3 · Coupling only

[Fixed design](../../reviews/early-factorial-plan.md) · [Matched analysis and definitions](../../reviews/early-factorial.md) · [Learnings](learnings.md)

Seed 1491883002, code 10 (coupling only). 160,152 QCD and 159,848 top training rows. 2,327,284 parameters, 2,310,900 flagged trainable. A disabled projection can retain its trainable flag but its gradient signal is zero. The binary multipliers must also be applied when restoring the weights.

| Updates | Raw validation NLL | Accuracy | AUC | R50 | R30 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2500 | 0.176587 | 0.928344 | 0.979933 | 188.55 | 521.67 | 0.007596 |

[Execution record](../../../results/early_top/cell-03.json) · [Both logits](../../../results/early_top/cell-03.npz) · [Code](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/551d29b524072f24ef53e1ecaff7eda6ba9db8f7) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/main/top_early_1491883002_10)

Wall time to capture 881.7 s on NVIDIA GeForce RTX 5070 Laptop GPU. Peak allocated 2.31 GiB. Whole GPU at 14/14 training logs had median activity 35.5% and maximum sampled memory use 4.56 GiB. Sampled maxima for host CPU and RAM were 16.0% and 17.78 GiB. Retained 0 interrupted training logs. No cloud billing.

## Examples from the same validation panel

First four jets per class in panel order, interleaved by label. The columns give the raw probability of a top jet. The two digits enable coupling and pair bias, in that order. Dashes mark unmeasured cells. Counts and kinematics use the capped input.

| Val row | Label | Particles | pT (GeV) | Mass (GeV) | 11 | 00 | 10 | 01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 102400 | QCD | 22 | 593.79 | 43.41 | 0.00002 | 0.00002 | 0.00001 | 0.00003 |
| 102430 | Top | 64 | 555.92 | 177.48 | 0.97969 | 0.98450 | 0.98651 | 0.98700 |
| 102401 | QCD | 33 | 649.20 | 69.26 | 0.00016 | 0.00034 | 0.00031 | 0.00046 |
| 102431 | Top | 48 | 581.72 | 102.53 | 0.04641 | 0.03396 | 0.06004 | 0.03622 |
| 102402 | QCD | 42 | 622.84 | 78.12 | 0.00024 | 0.00028 | 0.00035 | 0.00026 |
| 102432 | Top | 52 | 619.64 | 148.91 | 0.84121 | 0.88842 | 0.89310 | 0.64658 |
| 102403 | QCD | 75 | 576.53 | 264.56 | 0.28125 | 0.26797 | 0.34421 | 0.30202 |
| 102433 | Top | 48 | 579.66 | 163.83 | 0.98838 | 0.98868 | 0.98930 | 0.98668 |
