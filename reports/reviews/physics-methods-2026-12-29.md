# Independent review of the physics, model definitions and optimization

29 December 2026 · [Reviewed revision](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/73ccc0738529510cd69e357d37e60db6f7854b27) · [Original hypotheses and controls](../preregistration.md) · [Equations and implementation details](../../docs/architecture.md)

**Recommendation — major revision for a claim of mechanism or exact symmetry.** Retain the checkpoint comparisons as exploratory observations. The model has a defensible invariant construction on a restricted physical domain. Its numerical behavior contradicts a uniform small-error guarantee. The completed comparisons do not isolate the proposed mechanisms. I found no reason to discard the stored classifier scores on architecture grounds alone. Training the missing controls would be necessary to claim an effect of an individual component.

## What matches the source

I compared the following installed files with the linked revisions, ignoring carriage returns and surrounding whitespace. Each comparison matched. The [lockfile](../../uv.lock) describes the environment. This checks selected sources in this checkout. It cannot certify the imported code, inputs or optimizer state of a historical run.

| Upstream source | Files checked under the package root |
|---|---|
| [lgatr](https://github.com/heidelberg-hepml/lgatr/tree/fb82a0e68061bd4a493fcb1312a70c093e5197df/lgatr) | `layers/slim_layers.py`, `nets/slim.py` |
| [lloca](https://github.com/heidelberg-hepml/lloca/tree/27e3db1cd696e5daca15a7338a762a894c9591e5/lloca) | `equivectors/mlp.py`, `backbone/particletransformer.py` |
| [OmniLearned](https://github.com/ViniciusMikuni/OmniLearned/tree/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned) | `network.py`, `layers.py`, `attention.py`, `checkpoint.py`, `dataloader.py`, `utils.py` |

### H1a, H1b and H3

* **Backbone.** [Eqs. (2) and (3) of the slim paper](https://arxiv.org/html/2512.17011v2#S2.E2) and [released layers](https://github.com/heidelberg-hepml/lgatr/blob/fb82a0e68061bd4a493fcb1312a70c093e5197df/lgatr/layers/slim_layers.py) differ. The code gates vectors with a sigmoid of half a contraction and averages absolute vector self-products and squared scalars over the combined channel count. The printed gate uses GELU and the printed normalization squares the absolute self-products and divides both sums by the vector count. Both [local baselines](../../src/collider_ml/models/baselines.py) and the [extension](../../src/collider_ml/models/coupled_slim.py) follow the released functions for the common operations. The expansion follows [Table 7](https://arxiv.org/pdf/2512.17011#page=18). Local reference flags and optimization differ from [tagging-guide](https://github.com/heidelberg-hepml/tagging-guide/blob/6f0898cb85254b9d118d1e5839a840389d779ab8/experiments/tagging/embedding.py#L58-L85) and the published training recipe.
* **Interpretation.** Even before adding the directed projections, scalar outputs can depend on vectors through joint normalization and shared attention weights. A single metric insertion on the query implements the Minkowski contraction. The attention temperature uses the flattened head dimension. Comparing [M2v3](../../configs/t1_m2_c3_top_muon_reg.yaml) with [B2](../../configs/t1_b2_c2_matched_muon_reg.yaml) changes scalar width, couplings and pair bias together. Equal parameter count would still leave unequal active capacity. The final global query receives no pair bias and subsequent layers do not mix particles back into it. Hence the final pair gates have zero loss gradient. The last vector value slice also lacks a path to the scalar output. The other vector slices can affect it through the contraction. See the [intervention tests](../../tests/test_fixed_ablation.py).
* **Screened designs.** Separating scalar and vector scales at block inputs leaves the joint attention projection norms intact. Treat this as a local adaptation of [separate normalization, Eq. (31)](https://arxiv.org/pdf/2611.05463#page=8). The class-attention implementation starts vector queries from scaled masked means including references, unlike the zero vectors specified in the protocol. [Screening](../experiments/t1_stage1_screening/experiment.md) cannot resolve the planned final comparisons. M2v3 uses the global token.

### H2 and the domain of the symmetry

For retained particles with future timelike sum $P$ and mass $M$, let $B(P)$ take $P$ to rest. Under an orthochronous Lorentz transformation $L$, $B(LP)LB(P)^{-1}$ fixes $(M,\mathbf 0)$ and is orthogonal on its spatial complement. Thus rest energies $p_i\cdot P/M$ and chords between defined unit directions are invariant. This argument uses the [PDG kinematic conventions](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-kinematics.pdf). It requires transforming all reference vectors for the full classifier. With the labeled beams and time axis fixed, the surviving group is transverse $O(2)$. Beam exchange, time reversal and reranking constituents after a boost are outside the guarantee.

The [implementation](../../src/collider_ml/models/lund_bias.py) directly computes the chord, equal to twice the sine of the half angle for regular directions. It uses double precision for the [boost](../../src/collider_ml/data/lorentz.py) and single-particle quantities, then single precision for pairs with single-precision inputs. Clamping unphysical squared masses, a speed cap, the null-total fallback and log offsets qualify the proposed exact computation. For positive massless pairs before offsets, $m_{ij}^2=(k_T^*)^2(1-z)/z$ and $k_T^*=z f_E M\Delta$. At fixed $M$, only three of those five observables can be independent. The energy times chord is a pair scale. There is no [Lund-plane declustering](https://arxiv.org/abs/1807.04758).

**Initialization counterexample.** With pair contribution $g(Wh+c)$ and $W=c=0$, the derivatives with respect to $h$ and $g$ vanish. Only the output projection can initially receive a loss gradient within this branch. This contradicts the immediate multilayer gradient guarantee in §2.2 of the protocol. It does not prevent learning on subsequent steps.

**Numerical counterexample.** I recomputed the protocol's relative logit error from [archived sweeps](../../results/replay/) using the identity row as the reference, consistent with the [boost order](../../src/collider_ml/evaluation/reproduction.py). Every available joint single-precision sweep exceeds the §4 unit-test tolerance somewhere. Only M2v3 stays below the double-precision tolerance throughout its archived sweep. The rule counting a jet once if either logit at any sampled nonidentity boost breaches the bound is a retrospective stress test. The protocol did not specify this aggregation for empirical sweeps. It cannot decide superiority over the missing detector-frame comparison or estimate failure probability for arbitrary boosts.

Run this calculation in `uv run --frozen python` from the repository root. It needs no model or device backend.

```python
from pathlib import Path
import numpy as np

for path in sorted(Path("results/replay").glob("*.npz")):
    with np.load(path, allow_pickle=False) as data:
        if "joint_double" not in data:
            continue
        for key, limit in [("joint_spurions", 1e-4), ("joint_double", 1e-9)]:
            y = data[key]
            assert np.isfinite(y).all()
            rel = np.abs(y[1:] - y[0]) / (np.abs(y[0]) + 1e-8)
            bad = (rel >= limit).any(axis=(0, 2))
            print(path.stem, key, rel.max(), bad.sum(), bad.size)
```

Near-zero reference logits amplify this relative error. A common shift of both logits leaves softmax unchanged. Report absolute changes in the logit difference and decision flips alongside this diagnostic. Double precision cannot recover input digits already lost in storage.

### H4 and H5

The [optimizer](../../src/collider_ml/training/optimizers.py) splits fused matrices along output rows and applies a finite polynomial approximation to a polar update. The [Muon reference](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py#L4-L38) uses a moving average and BF16. Local FP32 momentum differs by a common scale before normalization given the same gradients and zero initial buffers. The additive floor prevents perfect cancellation. The [trainer](../../src/collider_ml/training/trainer.py) measures clipped gradient spectral norms before the step, omitting cross-projections in the ratio. This does not measure the within-layer **update** comparison in [Fig. 7](https://arxiv.org/pdf/2609.08381#page=19). The planned matched optimizer comparison remains necessary.

The [loss](../../src/collider_ml/training/losses.py) selects the hardest fraction of negatives within a microbatch. The margin penalty is smooth for fixed selection, while changes of order at the boundary can introduce kinks. A one-class microbatch contributes no pair penalty. This local [one-way partial-AUC surrogate](https://proceedings.mlr.press/v162/zhu22g.html) gives no direct calibration guarantee. Match microbatch size, accumulation and validation cadence between [M1](../../configs/t1_m1_top.yaml) and [M3](../../configs/t1_m3_top_pauc.yaml) before attributing an effect to the loss.

### H6 and controls for future runs

* [PET2](https://arxiv.org/pdf/2510.24066#page=5) describes a slower rate outside the output. The released [parameter groups](https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned/utils.py#L375-L405) also accelerate selected input and interaction layers. The [local optimizer builder](../../src/collider_ml/training/optimizers.py) calls this grouping function. The [source recipe](https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/configs/top_small_finetune.yaml) and [local download](../../src/collider_ml/data/download.py) specify different checkpoint names. The [wrapper's coverage check](../../src/collider_ml/models/omnilearned_wrapper.py) alone cannot identify training events. Verify origin, species indexing where used, and overlap before any transfer claim. Local masking and class weighting also differ as [documented](../../docs/architecture.md#what-transfers-from-pet2).
* The deterministic four-view mean is invariant to sign changes of the two supplied coordinates because they permute the views, holding other inputs fixed. This is insufficient to infer a detector symmetry or a performance gain. Demand the same trained states for standalone, stacking and fusion comparisons, with stacking fitted on separate validation predictions. [No benchmark evidence](../runs.md) settles H6.
* In the [original B3 wrapper](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/73ccc0738529510cd69e357d37e60db6f7854b27/src/collider_ml/models/baselines.py), the first forward pass could initialize missing standardization buffers in evaluation mode. The [corrected wrapper](../../src/collider_ml/models/baselines.py) rejects this case. Initialize exclusively on training data and restore before inference. B1, B2 and M2v3 use different model classes. B4 uses [LLoCa's modified Particle Transformer](https://github.com/heidelberg-hepml/lloca/blob/27e3db1cd696e5daca15a7338a762a894c9591e5/lloca/backbone/particletransformer.py#L1-L28) with identity frames. Neither wrapper reproduces the full published recipe.

This section covers source inspection, algebra and frozen-array calculations. It makes no claim to a fresh fit, an independent recovery of the original optimization path or exclusion of all leakage and selective reporting.
