# Early Top fit 24 · Both

[Fixed design](../../reviews/early-factorial-plan.md) · [Matched analysis and definitions](../../reviews/early-factorial.md) · [Learnings](learnings.md)

Seed 1785332468, code 11 (both). 160,173 QCD and 159,827 top training rows. 2,327,284 parameters, 2,310,900 flagged trainable. A disabled projection can retain its trainable flag but its gradient signal is zero. The binary multipliers must also be applied when restoring the weights.

| Updates | Raw validation NLL | Accuracy | AUC | R50 | R30 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2500 | 0.175290 | 0.929500 | 0.980239 | 184.12 | 680.43 | 0.005215 |

[Execution record](../../../results/early_top/cell-24.json) · [Both logits](../../../results/early_top/cell-24.npz) · [Code](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/f5b3f9a6a8293ee59082c9a89e4ed852c916d2e0) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/main/top_early_1785332468_11)

Wall time to capture 883.8 s on NVIDIA GeForce RTX 5070 Laptop GPU. Peak allocated 2.31 GiB. Whole GPU at 14/14 training logs had median activity 36% and maximum sampled memory use 4.47 GiB. Sampled maxima for host CPU and RAM were 19.1% and 17.98 GiB. Retained 0 interrupted training logs. No cloud billing.

## Examples from the same validation panel

First four jets per class in panel order, interleaved by label. The columns give the raw probability of a top jet. The two digits enable coupling and pair bias, in that order. Dashes mark unmeasured cells. Counts and kinematics use the capped input.

| Val row | Label | Particles | pT (GeV) | Mass (GeV) | 11 | 00 | 10 | 01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 102400 | QCD | 22 | 593.79 | 43.41 | 0.00015 | 0.00006 | 0.00012 | 0.00006 |
| 102430 | Top | 64 | 555.92 | 177.48 | 0.97922 | 0.97308 | 0.98129 | 0.97731 |
| 102401 | QCD | 33 | 649.20 | 69.26 | 0.00293 | 0.00314 | 0.00291 | 0.00354 |
| 102431 | Top | 48 | 581.72 | 102.53 | 0.11791 | 0.12804 | 0.16861 | 0.19208 |
| 102402 | QCD | 42 | 622.84 | 78.12 | 0.00253 | 0.00153 | 0.00118 | 0.00190 |
| 102432 | Top | 52 | 619.64 | 148.91 | 0.97163 | 0.96017 | 0.95682 | 0.97065 |
| 102403 | QCD | 75 | 576.53 | 264.56 | 0.50934 | 0.46705 | 0.48261 | 0.53258 |
| 102433 | Top | 48 | 579.66 | 163.83 | 0.99128 | 0.99174 | 0.99167 | 0.99374 |
