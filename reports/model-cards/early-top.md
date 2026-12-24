---
library_name: pytorch
tags:
- jet-tagging
- collider-physics
- ablation-study
---

# Top tagging · early training checkpoints

**Early Top training.** 32/32 fits at 2,500 updates, 8 complete seed blocks. The design varies two components during training. The endpoint is validation loss in nats per jet. Lower is better. Our coupling (−0.002928 mean, 7/8 negative among non-ties, Holm p = 0.1406) — direction unresolved. Our pair bias (+0.001666 mean, 1/8 negative among non-ties, Holm p = 0.1406) — direction unresolved, and the mean contradicts the predicted reduction. Interaction (−0.004325 mean, 8/8 negative among non-ties, Holm p = 0.02344) — negative interaction. No mean changes sign on the stricter panel. This does not establish equivalence. The sign tests address consistency across seeds on fixed data. These short fits cannot establish a gain after full training or settle the original hypotheses.

Replaying 32 released Top fits reproduced both logits exactly for 1,024,000 of 1,024,000 predictions on the same 32,000 validation jets. 0 decisions changed.

The models classify simulated jets as QCD background (0) or hadronic top (1) on the [Top Tagging Reference Dataset](https://doi.org/10.5281/zenodo.2603256). Use these weights to study optimization at the fixed early endpoint. They are unsuitable for detector data, discovery claims or choosing hyperparameters on this panel. Earlier validation access, the short horizon, the original training-label control failure and dependence between related jets limit generalization.

[Protocol](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/early-factorial-plan.md) · [Results and conditions](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/early-factorial.md) · [Data and usage](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md)

Original panel 32,000 jets (15,650 QCD, 16,350 top). Stricter panel 31,675 jets (15,650 QCD, 16,025 top). We drop 299 signal jets matching a stored top four-momentum in training and 26 first seen in earlier validation rows. Only signal has this key. Difficulty and class balance can change. We calculate the stricter losses from recorded logits. [Both panels for every model](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/early-factorial.md#repeated-signal-momenta)

The first digit controls both additional scalar–vector projections. The second controls the extra attention bias. The model builder installs the prescribed multipliers, which are not part of the tensor state. Keep each config with its own weight file. The first column below is the folder containing `config.json`, `fit.json`, `model_weights.pt` and `examples.json`. Examples interleave the first four jets in each class on the filtered panel. Example indices are panel-local. Use the indices in the linked logits file for source rows.

| Folder | Cell | CP | Validation NLL | AUC | Logits |
| --- | ---: | ---: | ---: | ---: | ---: |
| `top_early_1491883002_11` | 1 | 11 | 0.175161 | 0.980491 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-01.npz) |
| `top_early_1491883002_00` | 2 | 00 | 0.175074 | 0.980504 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-02.npz) |
| `top_early_1491883002_10` | 3 | 10 | 0.176587 | 0.979933 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-03.npz) |
| `top_early_1491883002_01` | 4 | 01 | 0.177830 | 0.979657 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-04.npz) |
| `top_early_1592698377_00` | 5 | 00 | 0.181666 | 0.980846 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-05.npz) |
| `top_early_1592698377_10` | 6 | 10 | 0.179425 | 0.980689 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-06.npz) |
| `top_early_1592698377_01` | 7 | 01 | 0.179012 | 0.980586 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-07.npz) |
| `top_early_1592698377_11` | 8 | 11 | 0.173259 | 0.981270 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-08.npz) |
| `top_early_15324323_10` | 9 | 10 | 0.186511 | 0.979151 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-09.npz) |
| `top_early_15324323_01` | 10 | 01 | 0.188807 | 0.977225 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-10.npz) |
| `top_early_15324323_11` | 11 | 11 | 0.185734 | 0.979075 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-11.npz) |
| `top_early_15324323_00` | 12 | 00 | 0.182774 | 0.980651 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-12.npz) |
| `top_early_2147167773_01` | 13 | 01 | 0.177749 | 0.979746 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-13.npz) |
| `top_early_2147167773_11` | 14 | 11 | 0.175214 | 0.980529 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-14.npz) |
| `top_early_2147167773_00` | 15 | 00 | 0.173682 | 0.980242 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-15.npz) |
| `top_early_2147167773_10` | 16 | 10 | 0.172432 | 0.981369 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-16.npz) |
| `top_early_1403467358_11` | 17 | 11 | 0.176364 | 0.981299 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-17.npz) |
| `top_early_1403467358_00` | 18 | 00 | 0.178399 | 0.979634 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-18.npz) |
| `top_early_1403467358_10` | 19 | 10 | 0.176254 | 0.981185 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-19.npz) |
| `top_early_1403467358_01` | 20 | 01 | 0.178686 | 0.979990 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-20.npz) |
| `top_early_1785332468_00` | 21 | 00 | 0.174894 | 0.980157 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-21.npz) |
| `top_early_1785332468_10` | 22 | 10 | 0.175624 | 0.980147 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-22.npz) |
| `top_early_1785332468_01` | 23 | 01 | 0.178626 | 0.980929 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-23.npz) |
| `top_early_1785332468_11` | 24 | 11 | 0.175290 | 0.980239 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-24.npz) |
| `top_early_1121982622_10` | 25 | 10 | 0.171832 | 0.980774 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-25.npz) |
| `top_early_1121982622_01` | 26 | 01 | 0.184685 | 0.978212 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-26.npz) |
| `top_early_1121982622_11` | 27 | 11 | 0.174464 | 0.980220 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-27.npz) |
| `top_early_1121982622_00` | 28 | 00 | 0.175360 | 0.980041 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-28.npz) |
| `top_early_1285844343_01` | 29 | 01 | 0.182299 | 0.979294 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-29.npz) |
| `top_early_1285844343_11` | 30 | 11 | 0.171490 | 0.980940 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-30.npz) |
| `top_early_1285844343_00` | 31 | 00 | 0.175220 | 0.980706 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-31.npz) |
| `top_early_1285844343_10` | 32 | 10 | 0.172281 | 0.980817 | [NPZ](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/early_top/cell-32.npz) |

To restore, use the [project environment](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md) and a local download of one run folder. The SHA-256 of every tensor archive appears in its fit record.

```python
import hashlib, json, logging, torch
from pathlib import Path
from collider_ml.pipeline import build_model_phase
from collider_ml.release import release_inputs

folder = Path('top_early_1491883002_11')
cfg = json.loads((folder/'config.json').read_bytes())
fit = json.loads((folder/'fit.json').read_bytes())
weights = folder/'model_weights.pt'
assert cfg == fit['config'] and hashlib.sha256(weights.read_bytes()).hexdigest() == fit['weights_sha256']
spec, collate = release_inputs(cfg)
model = build_model_phase(cfg, spec, {}, logging.getLogger())
model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
model.eval()
```
