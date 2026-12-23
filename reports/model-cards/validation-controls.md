---
library_name: pytorch
tags:
- collider-physics
- negative-control
- jet-tagging
---

# Validation-only shuffled-label models

These deliberately corrupted training assignments are for studying evaluation methodology. They are unsuitable for scientific tagging or deployment. Author of the study is Libor “Burny” Burian, Hypercurious Lab.

Validation-only controls have 9 of 9 fits frozen and 9 assessments complete. At training seed 42, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.4212 to 0.6489). At permutation seed 1337, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.3166 to 0.5810). A selected the earlier state in 6/9 fits. Among these, selection raised B AUC in 6, lowered it in 0 and left it unchanged in 0. Out-of-band ranking recurred with a different shuffled target assignment and the same initialization and input order. The two groups share the first fit. The original C1a failure stands.

Panel A contains the first 32,000 original validation jets. Its filtered sensitivity keeps 31,615. Panel B consists of the next 32,000 eligible jets through original zero-based index 64,418. A rounded four-momentum match with training or any earlier validation row disqualifies a jet from B. Underlying events could still be shared. This is a new analysis of an existing development split.

On the first optimizer batch, only the shuffled labels matched both logged loss and gradient norm within tolerance in 9/9 fits. Both assignments matched in 0, and the shuffled targets missed at least one tolerance in 0. Replaying the released states on A and B reproduced both logits exactly for 1,728,000 of 1,728,000 predictions with 0 class changes. Jets recur across states. This check cannot certify the targets of every update or the historical fit.

Use the [protocol](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/validation-control-protocol.md), [results and intervals](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/validation-controls.md), [data and evidence guide](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/results/controls/README.md) and [code](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/src/collider_ml/training/control_fit.py). The starting and fitted tensor states use a local coupled L-GATr-slim classifier on simulated [Top jets](https://zenodo.org/records/2603256) with no extra particle identifiers. [Architecture and precision caveats](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/architecture.md) · [Original study](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb)

## Example raw top probabilities

Each row shows the first eligible jet on the indicated validation panel. The A panel supplies examples only until B is available. The B AUC column uses all its jets at the final fixed step.

| Cell | Training seed | Permutation seed | Panel | Row | Truth | P(top) at 0 | P(top) at 1000 | P(top) at 2000 | B AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1337) | 42 | 1337 | B | 32000 | Top | 0.31981 | 0.51132 | 0.50152 | 0.432102 |
| [2](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1338) | 42 | 1338 | B | 32000 | Top | 0.31981 | 0.49574 | 0.49990 | 0.648589 |
| [3](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1339) | 42 | 1339 | B | 32000 | Top | 0.31981 | 0.49048 | 0.50205 | 0.648858 |
| [4](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1340) | 42 | 1340 | B | 32000 | Top | 0.31981 | 0.50095 | 0.50514 | 0.612589 |
| [5](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1341) | 42 | 1341 | B | 32000 | Top | 0.31981 | 0.49104 | 0.50175 | 0.421187 |
| [6](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s0_p1337) | 0 | 1337 | B | 32000 | Top | 0.52184 | 0.49148 | 0.50013 | 0.353346 |
| [7](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s1_p1337) | 1 | 1337 | B | 32000 | Top | 0.57113 | 0.50473 | 0.49997 | 0.581017 |
| [8](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s2_p1337) | 2 | 1337 | B | 32000 | Top | 0.47616 | 0.50477 | 0.49542 | 0.316607 |
| [9](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s3_p1337) | 3 | 1337 | B | 32000 | Top | 0.42113 | 0.49313 | 0.50054 | 0.407009 |

## Loading a tensor state

Use the [locked environment](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/docs/reproducibility.md). Each subdirectory includes the configuration, full measurement record, example predictions and tensor-only states. The CPU example below loads the first available cell and checks the chosen weight file. Choose an immutable Hub revision for archival work. The training scripts expect the data paths and the original source files described in the linked guide.

```python
import json
import logging
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from collider_ml.evaluation.evidence import digest
from collider_ml.pipeline import build_model_phase
from collider_ml.release import release_inputs

repo = "BurnyCoder/collider-ml-validation-controls"
folder = "validation_c1a_s42_p1337"
record = json.loads(Path(hf_hub_download(repo, folder + "/record.json")).read_bytes())
cfg = record["config"]
spec, collate = release_inputs(cfg)
model = build_model_phase(cfg, spec, {}, logging.getLogger("control"))
step = "2000"
path = Path(hf_hub_download(repo, f"{folder}/step-{step}.pt"))
assert digest(path) == record["weights_sha256"][step]
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
model.eval()
```

The saved scores use the fixed GPU batching. No calibration or test fine-tuning is performed. A fresh CPU forward pass can differ by roundoff. For the class-one probability apply a softmax over the two logits and take column one.

The [fixed-score analysis](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/control-ranking.md) compares pooled validation AUC with its expected value when evaluation labels are reassigned only among jets of similar mass and multiplicity. This is a separate descriptive analysis of the same predictions.
