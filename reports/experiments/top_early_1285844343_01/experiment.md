# Early Top fit 29 · Pair bias only

[Fixed design](../../reviews/early-factorial-plan.md) · [Matched analysis and definitions](../../reviews/early-factorial.md) · [Learnings](learnings.md)

Seed 1285844343, code 01 (pair bias only). 160,203 QCD and 159,797 top training rows. 2,327,284 parameters, 2,310,900 flagged trainable. A disabled projection can retain its trainable flag but its gradient signal is zero. The binary multipliers must also be applied when restoring the weights.

| Updates | Raw validation NLL | Accuracy | AUC | R50 | R30 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2500 | 0.182299 | 0.926063 | 0.979294 | 193.21 | 579.63 | 0.014893 |

[Execution record](../../../results/early_top/cell-29.json) · [Both logits](../../../results/early_top/cell-29.npz) · [Code](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/0dacff540c332d2d79b9f1de1f5c14470c8223c5) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/main/top_early_1285844343_01)

Wall time to capture 878.4 s on NVIDIA GeForce RTX 5070 Laptop GPU. Peak allocated 2.31 GiB. Whole GPU at 14/14 training logs had median activity 33% and maximum sampled memory use 4.46 GiB. Sampled maxima for host CPU and RAM were 21.2% and 18.12 GiB. Retained 0 interrupted training logs. No cloud billing.

## Examples from the same validation panel

First four jets per class in panel order, interleaved by label. The columns give the raw probability of a top jet. The two digits enable coupling and pair bias, in that order. Dashes mark unmeasured cells. Counts and kinematics use the capped input.

| Val row | Label | Particles | pT (GeV) | Mass (GeV) | 11 | 00 | 10 | 01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 102400 | QCD | 22 | 593.79 | 43.41 | 0.00006 | 0.00004 | 0.00002 | 0.00005 |
| 102430 | Top | 64 | 555.92 | 177.48 | 0.99058 | 0.98596 | 0.99050 | 0.99234 |
| 102401 | QCD | 33 | 649.20 | 69.26 | 0.00082 | 0.00103 | 0.00053 | 0.00079 |
| 102431 | Top | 48 | 581.72 | 102.53 | 0.08987 | 0.05812 | 0.11156 | 0.04008 |
| 102402 | QCD | 42 | 622.84 | 78.12 | 0.00077 | 0.00042 | 0.00051 | 0.00074 |
| 102432 | Top | 52 | 619.64 | 148.91 | 0.69809 | 0.51771 | 0.68612 | 0.63134 |
| 102403 | QCD | 75 | 576.53 | 264.56 | 0.39658 | 0.34509 | 0.41484 | 0.53061 |
| 102433 | Top | 48 | 579.66 | 163.83 | 0.99109 | 0.99531 | 0.98931 | 0.99257 |
