# Architecture, symmetry and optimization

![Model and evaluation diagram](../assets/figures/architecture_diagram.png)

The [experiment](../reports/preregistration.md) asks whether explicit pair features and extra connections between scalar and vector channels help distinguish [simulated jets](datasets.md). The baseline already compares particles through attention. The classifier returns scores called logits. [Softmax](../src/collider_ml/evaluation/metrics.py) converts these to class probabilities, whose agreement with observed frequencies must be checked separately. **Invariance** means a prediction stays the same under a specified transformation. **Equivariance** means a vector output transforms with its inputs. Neither property ensures robustness to detector or generator changes.

## Inputs and comparison models

See the [dataset definitions](datasets.md), [collator](../src/collider_ml/data/datasets.py), [model builder](../src/collider_ml/pipeline.py), [run matrix](../reports/runs.md) and [width control](../configs/t1_b2_c2_matched_muon_reg.yaml). With the [Particle Data Group convention, §49.1](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-kinematics.pdf), the Minkowski inner product is $a\cdot b=a^0 b^0-\mathbf a\cdot\mathbf b$. A physical four-vector is $(E,p_x,p_y,p_z)$ in GeV. We use units with $c=1$.

* B1 uses the upstream [L-GATr-slim](https://arxiv.org/abs/2512.17011) network with a local input wrapper. B2 widens the scalar channels from 96 to 104 for similar parameter count. B1 and B2 here use the same local optimizer family as M2v3. This differs from reproducing the upstream training run. See [baselines](../src/collider_ml/models/baselines.py), [lgatr](https://github.com/heidelberg-hepml/lgatr) and [tagging-guide](https://github.com/heidelberg-hepml/tagging-guide).
* [M2v3](../configs/t1_m2_c3_top_muon_reg.yaml) embeds physical vectors divided by 20 GeV. Labeled reference vectors $n_\pm=(1,0,0,\pm1)$ and $t=(1,0,0,0)$ encode detector axes and stay unscaled. A global token starts with a zero vector. Four input flags mark a physical particle, each beam or the time vector. The model appends an additional scalar flag for the global token. QG adds five particle identity flags and charge. Padding has no vote. Truncation happens **before** the boost check.
* The [particle flow network](https://arxiv.org/abs/1810.05165) control C2 sums learned particle embeddings and classifies the sum. Its seven detector features are pseudorapidity and wrapped azimuth relative to the jet, log transverse momentum and log energy in GeV, logs of their fractions relative to jet transverse momentum and energy, and $\Delta R=\sqrt{\Delta\eta^2+\Delta\phi^2}$. The jet axis and denominators come from the summed retained four-vector. The [collator](../src/collider_ml/data/datasets.py) floors small arguments and masks padding. The letter C2 also appears as an old transformer configuration label. The [run IDs](../reports/experiments/experiments.md) disambiguate them. C1a changes training labels. C1b changes the row mapping of test features for M2v2.

### Scope of the upstream comparisons

The [tagging-guide global token and scaling](https://github.com/heidelberg-hepml/tagging-guide/blob/6f0898cb85254b9d118d1e5839a840389d779ab8/experiments/tagging/wrappers.py#L604-L653) are useful references for B1 and B2. Its [input builder](https://github.com/heidelberg-hepml/tagging-guide/blob/6f0898cb85254b9d118d1e5839a840389d779ab8/experiments/tagging/embedding.py#L58-L85) prepends references with zero entries in the incoming scalar columns. The local collator appends references after the particle slots and gives each a distinct flag. Those labels allow the network to distinguish beams even when interchanging two otherwise identical token types would leave a pooled prediction unchanged.

The [B3 and B4 wrappers](../src/collider_ml/models/baselines.py) are proposed local baselines. B3 uses learned local frames, keeps reference tokens through masked mean pooling and initializes [edge statistics](https://github.com/heidelberg-hepml/lloca/blob/27e3db1cd696e5daca15a7338a762a894c9591e5/lloca/equivectors/mlp.py#L93-L105) from the first training batch. Evaluation now [requires stored statistics](../tests/test_audit_regressions.py). Restore them with the checkpoint. The [tagging-guide wrapper](https://github.com/heidelberg-hepml/tagging-guide/blob/6f0898cb85254b9d118d1e5839a840389d779ab8/experiments/tagging/wrappers.py#L46-L115) removes references after frame construction. B4 uses [LLoCa's modified Particle Transformer](https://github.com/heidelberg-hepml/lloca/blob/27e3db1cd696e5daca15a7338a762a894c9591e5/lloca/backbone/particletransformer.py#L1-L28) with identity frames. The published comparisons in the [README](../README.md#published-baseline-landscape) are external results.

## From vector channels to logits

The [M2v3 configuration](../configs/t1_m2_c3_top_muon_reg.yaml) of the [extended network](../src/collider_ml/models/coupled_slim.py) keeps a global token throughout 12 pre-normalized residual blocks with 32 vector channels, 96 scalar channels and eight attention heads. A vector channel has four components. Normalization uses a joint invariant scale in the block and the attention projections, following [SlimRMSNorm](https://github.com/heidelberg-hepml/lgatr/blob/fb82a0e68061bd4a493fcb1312a70c093e5197df/lgatr/layers/slim_layers.py#L105-L177) in the [locked release](../uv.lock). For vector channels $v_a$ and scalar channels $s_b$ the squared scale takes the form

$$
D^2 = \frac{\sum_a |v_a\cdot v_a|+\sum_b s_b^2}{C_v+C_s}+\epsilon .
$$

This is the [released implementation](https://github.com/heidelberg-hepml/lgatr/blob/fb82a0e68061bd4a493fcb1312a70c093e5197df/lgatr/layers/slim_layers.py#L123-L177) used by both local arms. The printed [Eq. (3) in Petitjean et al., v2](https://arxiv.org/html/2512.17011v2#S2.E3) instead squares the absolute self-product and divides both sums by $C_v$. The distinction changes the function. For a common rescaling of the inputs, the code's vector contribution to $D^2$ scales quadratically, while the printed term scales quartically. In either case a lightlike vector has zero self-product even with large components.

Per-grade normalization and end-only class attention are **screened alternatives** in [the search record](../reports/experiments/t1_stage1_screening/experiment.md). Neither has the planned final comparison. The [class attention path](../src/collider_ml/models/coupled_slim.py) initializes its vector queries from the mean of the final hidden vectors of valid tokens, including the references, with learned scales per class token and channel. The [original proposal](../reports/preregistration.md) specified zero vectors. The zero vector in M2v3 belongs to a different design, the global token at the input.

The [baseline and extended attention](https://github.com/heidelberg-hepml/lgatr/blob/fb82a0e68061bd4a493fcb1312a70c093e5197df/lgatr/layers/slim_layers.py#L423-L489) normalize each query, key and value separately within each head. For a head with $d_v$ vector channels and $d_s$ scalar channels, the score for query $i$ and key $j$ is

$$
a_{ij}=\frac{\sum_a q^v_{ia}\cdot k^v_{ja}+\sum_b q^s_{ib}k^s_{jb}}{\sqrt{4d_v+d_s}}+g\,b_{ij}.
$$

The [local extension](../src/collider_ml/models/coupled_slim.py) adds the shared pair bias $b_{ij}$ with a gate $g$ specific to the block and head. The baseline omits this term. [Scaled dot product attention](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html) masks padded keys before softmax over $j$. The same weights mix both kinds of values.

The gated linear unit (GLU) expands by a factor of four. Denote expanded vector slices by $v_0,v_1,v_2$, scalar slices by $s_0,s_1$, and normalized input scalars by $s$. Suppressing channel indices, dropout, projection biases and the outer residual, the local update is

$$
u=\tfrac12 v_1\cdot v_2,\qquad
v'=D_v[v_0\,\sigma(u+W_{sv}s)],\qquad
s'=D_s[s_0\,\mathrm{GELU}(s_1)]+W_{vs}\,\mathrm{sign}(u)\log(1+|u|).
$$

Here $\sigma$ is the logistic sigmoid. The [published Eq. (2)](https://arxiv.org/pdf/2512.17011#page=3) shows GELU for the vector gate. The [released SlimGLU](https://github.com/heidelberg-hepml/lgatr/blob/fb82a0e68061bd4a493fcb1312a70c093e5197df/lgatr/layers/slim_layers.py#L291-L370) instead defaults to a sigmoid of half the inner product. The local experiments follow that implementation. The expansion matches [Table 7](https://arxiv.org/pdf/2512.17011#page=18), overriding the [library default](https://github.com/heidelberg-hepml/lgatr/blob/fb82a0e68061bd4a493fcb1312a70c093e5197df/lgatr/nets/slim.py#L75-L96). The [paper's Top training](https://arxiv.org/pdf/2512.17011#page=17) used Lion, whereas [local B1](../configs/t1_b1_top_muon_reg.yaml) uses the Muon variant described below.

$D_v,D_s$ are down projections. Both new matrices start at zero. With common weights copied, no extra branches active and dropout disabled, the extension starts at the upstream map. This does not imply identically seeded independent runs share initial weights, masks or training trajectories. The signed logarithm has derivative one at zero. The [historical implementation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/src/collider_ml/data/lorentz.py) returned a zero autograd derivative there. [Regression tests](../tests/test_derivatives.py) check the repair. Forward evaluation is unchanged. No historical training effect is inferred.

The classifier reads the global token's final scalars. The last vector down projection and scalar-to-vector gate are frozen. The original inner product $u$ still feeds the scalar output via $W_{vs}$. The final rows producing $v_0$ have zero data gradient even though the fused matrix is trainable.

The last block's pair gates also have zero data gradient in this architecture. The global query has an identically zero row in the additive pair bias. No operation after this attention layer mixes the other tokens back into that query. The [parameter table](../reports/summary.md) counts tensor entries and optimizer flags. It includes these gates. The [gradient and intervention checks](../tests/test_fixed_ablation.py) use nonzero pair features. The [class-attention test](../tests/test_zero_init.py) exercises a different pooling scheme where later class queries can still read the other tokens. See the [validation interventions](../reports/reviews/ablations.md) for what this distinction implies.

## Pair features and domain of validity

[Implementation](../src/collider_ml/models/lund_bias.py) · [boost](../src/collider_ml/data/lorentz.py) · [Particle Transformer](https://arxiv.org/abs/2202.03772) · [IAFormer](https://arxiv.org/abs/2505.03258) · [Lund jet plane](https://arxiv.org/abs/1807.04758)

Sum the retained physical constituents $P=\sum_i p_i$ in GeV, with $M=\sqrt{P\cdot P}$. For a future timelike total, the pure boost with velocity $\mathbf P/P^0$ into its rest frame sends $P$ to $(M,0,0,0)$. Write $p_i^*=(E_i,\mathbf q_i)$ there, $q_i=|\mathbf q_i|$, $e=\min(E_i,E_j)$ and $S=E_i+E_j$. For nonzero directions the five pair variables before logarithms and numerical safeguards are

$$
m_{ij}^2=(p_i+p_j)^2,\quad
\Delta=\|\hat{\mathbf q}_i-\hat{\mathbf q}_j\|=2\sin(\theta_{ij}/2),\quad
k_T^*=e\Delta,\quad z=e/S,\quad f_E=S/M .
$$

The chord is dimensionless. The scale $k_T^*$ is energy times chord, distinct from momentum transverse to the beam. These are all pairs without clustering or declustering. For massless particles $m_{ij}^2=E_i E_j\Delta^2=(k_T^*)^2(1-z)/z$. They are therefore not five independent observables. For physical massive constituents one can rationalize $E_iE_j-q_iq_j$ to evaluate

$$
m_i^2+m_j^2+
2\frac{m_i^2 q_j^2+m_j^2 q_i^2+m_i^2m_j^2}{E_iE_j+q_iq_j}
+q_i q_j \Delta^2 .
$$

The implementation computes the total, boost and single-particle quantities in FP64, clamps negative constituent mass squared to zero and forms the pair stage at least in FP32. Extremely small directions get zero chord. M2v3 takes natural logs of the five numerical values in GeV-based units after adding $(1,10^{-3},10^{-3},10^{-3},10^{-3})$ respectively, with the first in GeV squared and the third in GeV. M2v2 uses hard minima of $10^{-10}$ for squared mass and $10^{-5}$ for the others, using the clamped chord for the scale. These choices regularize collinear inputs. They change the observables. A detector-frame option uses rapidity–azimuth distance, transverse momenta and lab energy sharing features. It changes several variables together.

The [implemented boost](../src/collider_ml/data/lorentz.py) falls back to the identity when $P^0\leq 10^{-5}$ GeV or $P^2\leq 10^{-10}$ GeV². It caps the speed at $1-10^{-11}$. The [pair calculation](../src/collider_ml/models/lund_bias.py) floors jet mass and constituent rest energies at $10^{-5}$ GeV. It sets the raw chord to zero if either rest momentum magnitude is at most $10^{-7}$ GeV. A finite output under these safeguards need not describe a physical rest frame.

A shared 5 → 32 → 32 → 8 network supplies a bias for each attention head, gated separately in each block. [The pair encoder](../src/collider_ml/models/lund_bias.py) computes input features without tracking gradients, then normalizes them and uses layer normalization and GELU after each hidden projection. Diagonal, reference, global and padded pairs have zero bias. The final projection starts at zero and the gates at one. Thus only the final projection of this branch can receive a data gradient on the initial backward pass. [Analytic and transfer tests](../tests/test_scientific_contract.py) check special cases independently of training.

### Which transformations count?

For a time-orientation-preserving Lorentz transformation $L$, $B(LP)L B(P)^{-1}$ fixes $(M,\mathbf 0)$ and hence acts as an orthogonal transformation on spatial directions. Energies, chord distances and the ideal pair features are unchanged, including under spatial reflections. Contractions, scalar nonlinearities and channel mixing respect the joint transformation of **all** vectors including reference tokens. With the three labeled reference vectors fixed, rotations and reflections in the transverse plane preserve them. A longitudinal boost or a beam exchange need not. The argument assumes a fixed retained set, invariant scalar annotations and real arithmetic on the physical domain. Time reversal, lightlike totals with no rest frame, reselecting the highest transverse momenta, speed caps, thresholds and rounding preclude an unconditional numerical guarantee. The [boost tests](../src/collider_ml/pipeline.py) probe finite samples and selected transformations. [Numerical results](../reports/summary.md) require the precision and denominator to be specified.

## Optimization and alternatives

[Code](../src/collider_ml/training/optimizers.py) · [Muon reference](https://github.com/KellerJordan/Muon) · [PyTorch Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) · [AdamW](https://arxiv.org/abs/1711.05101) · [Lion](https://arxiv.org/abs/2302.06675)

For each eligible hidden matrix, the local Muon variant updates $b\gets 0.95b+g$ and uses $G=g+0.95b$. Fused query/key/value and GLU slices are split along output rows. For each original shape $m\times n$ transpose if tall, divide by the Frobenius norm plus $10^{-7}$, and iterate five times with $A=XX^\top$,

$$
X\gets 3.4445 X+(-4.7750 A+2.0315 A^2)X .
$$

Undo the transpose, scale by $\sqrt{\max(1,m/n)}$, concatenate, and apply the learning rate with decoupled weight decay. This finite FP32 polynomial approximates a polar update. It need not give unit singular values, equal spectral norms or a training advantage. Vector and scalar channel weights are already separate. Splitting fused projections is an additional design choice. Embeddings, readout, pair encoder and other excluded parameters use AdamW with separate decay groups. See [tests](../tests/test_optimizers.py) and [recipe](../configs/t1_m2_c3_top_muon_reg.yaml). The separate BlockNorm-AdamW path is experimental. No matched optimizer effect was established.

The [Muon reference code](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py#L4-L38) uses a moving average and casts to BF16. For the same gradients, zero initial buffers and momentum $\mu$, its matrix before normalization is $(1-\mu)G$ in exact arithmetic. The additive denominator and different working precision prevent exact equivalence. In the [local BlockNorm variant](../src/collider_ml/training/optimizers.py), the spectral norm is the [largest singular value](https://docs.pytorch.org/docs/2.11/generated/torch.linalg.matrix_norm.html), subject to a floor. The old `power_iters` argument has no effect. The shape factor remains, so the resulting steps can differ in size.

The [trainer](../src/collider_ml/training/trainer.py) records a ratio of median spectral norms of **gradients** after clipping and before the optimizer step. The [statistic](../src/collider_ml/training/optimizers.py) compares vector projections to scalar projections and omits the two new cross-projection matrices. The trainable cross-projections themselves use Muon in M2v3, while the pair gates use AdamW without decay. [Manolache and Niepert, Fig. 7](https://arxiv.org/pdf/2609.08381#page=19) compare **updates** within layers at the first Adam step on a rotation-equivariant task. The logged ratio cannot demonstrate that the local optimizer equalizes update sizes.

The [proposed M3 loss](../src/collider_ml/training/losses.py) ranks backgrounds in each microbatch by the difference between the signal and background logits. It applies a softplus penalty to signal pairs with the highest-scoring backgrounds. This is a local surrogate for [one-way partial AUC](https://proceedings.mlr.press/v162/zhu22g.html). Selection can change at score ties. The loss does not directly optimize rejection at a specified signal efficiency. Comparing [M3](../configs/t1_m3_top_pauc.yaml) with [M1](../configs/t1_m1_top.yaml) as written would also change the microbatch size, number of accumulation steps and validation cadence. Those recipes would confound a claim about the loss alone.

## Pretrained track and scope

[OmniLearned](https://github.com/ViniciusMikuni/OmniLearned) · [PET v2 paper](https://arxiv.org/abs/2510.24066) · [wrapper](../src/collider_ml/models/omnilearned_wrapper.py) · [LoRA](https://arxiv.org/abs/2106.09685)

Track 2 has **no completed benchmark result** here. During evaluation a proposed augmentation averages logits over four sign choices for relative pseudorapidity and azimuth. This is a symmetry of the view average on those features. Detector response, signed observables and an unchanged auxiliary branch can break the intended physical transformation. JetClass is explicitly guarded. The [side branch](../src/collider_ml/models/omnilearned_wrapper.py) adds $\tanh(\alpha)[W\,\mathrm{LayerNorm}(h_{\rm eq})+b]$ to the hidden classifier representation before the output layer. The same residual is used for all views of a batch. Both $\alpha$ and $b$ start at zero and $W$ uses Xavier initialization. A gate gradient is possible, never guaranteed. The optional low-rank updates use a scaled product of two learned matrices on packed attention projections and eligible linear layers. The fusion class is a building block. There is no completed fusion versus logistic stacking study or demonstrated large-model memory budget.

### What transfers from PET2

The [upstream fine-tuning loader](https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned/checkpoint.py) skips incompatible tensors. An empty source could therefore pass through the original wrapper. The revised wrapper requires complete coverage of the target body and hidden classifier. Only the output weight and bias are reset. This checks coverage, without proving the source's provenance. [Reference comparisons](../tests/test_pet_contract.py) use native PET2 inference on the same synthetic inputs and weights, with an explicit four-view mean. They also compare dense and packed attention before and after a low-rank perturbation. The wrapper substitutes the fused projection via [functional_call](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html) so [upstream attention](https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned/attention.py) retains responsibility for masks, backend selection and errors. The low-rank initialization follows the [LoRA implementation](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py).

The [local Top recipe](../configs/t2_b1_top_omni_s.yaml) uses the [upstream parameter groups](https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned/utils.py) for PET2. The fast rate applies to the output and specified input and interaction layers. The other hidden classifier blocks train at the slow rate. The proposed side branch uses the fast rate. An earlier body-versus-classifier split gave several layers the wrong rate. The [upstream recipe](https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/configs/top_small_finetune.yaml) names a different pretraining tag and batch schedule. Local training uses gradient accumulation, step-based validation and unweighted cross-entropy, while upstream [classification loss](https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned/utils.py) includes within-batch inverse-frequency weights. This is a local adaptation.

The local [detector features](../src/collider_ml/data/datasets.py) use an explicit constituent mask. The [upstream loader](https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned/dataloader.py) initially masks zero entries in the log transverse momentum column. The difference matters for genuine particles with unit transverse momentum in the chosen units. Exact alignment of the collapsed species indices for pretrained particle identification remains unverified. Establish that alignment before using those embeddings. The upstream [pretraining dataset list](https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned/data_spec.py) includes JetClass. A transfer claim on JetClass would require source-level exclusion checks for the specific checkpoint and evaluation events.


The [checkpoint downloader](../src/collider_ml/data/download.py) supplies a NERSC filename without an expected checksum and can reuse a cached file. Architecture compatibility alone cannot establish the exact pretraining source. A transfer experiment needs the source revision and checkpoint digest. For the original descriptions and rejected engineering claims see the [dated source](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/docs/architecture.md). Performance and precision multipliers there require controlled measurements that are missing from the release.

The [independent methods review](../reports/reviews/physics-methods-2026-12-29.md) identifies which upstream definitions agree with the code and how to check the relative logit tolerances from archived arrays.


## Frozen QG comparisons

The [follow-up](../reports/reviews/qg-comparison.md) tests the two architectures with the same input definition. `qg_slim_followup_s42` uses the [upstream slim wrapper](../src/collider_ml/pipeline.py) with the archived [B5a recipe](../configs/t1_b5a_qg_exp.yaml) and a newly initialized state. M4a has the two directed couplings and the smooth rest-frame pair bias. It uses [its own selected state](../results/replay/M4a.json). The [configuration checks](../src/collider_ml/evaluation/qg_followup.py) enforce common data, widths, training and evaluation settings. The parameter tensors, number of coefficients and time per step can differ.

Changing the simulation is an inference-only intervention. The [evaluation script](../scripts/audit_generator.py) restores both states independently, checks that prediction leaves the weights unchanged, and verifies Pythia outputs before scoring an external sample. [The forward path](../src/collider_ml/evaluation/reproduction.py) excludes targets and row numbers. It uses the same feature-extraction prefix and CUDA graph batching as in Pythia. Particle counts, masses, labels and numerical threshold decisions used for the reports are computed outside the classifier.

## Matched early training

The [fixed-weight interventions](../reports/reviews/ablations.md) edit already learned functions. The [early training design](../reports/reviews/early-factorial-plan.md) instead varies availability throughout fitting. Each arm uses the M2v3 module with two constants. The coupling multiplier scales the outputs of both `s_to_v_gate` and `v_to_s_out` in each block. The pair multiplier scales `pair_encoder` before the attention padding mask is applied. The remaining block operations and original Lorentz-equivariant attention are shared. Enabling only the pair bias still allows the ordinary slim model's scalar and vector operations.

[PyTorch forward hooks](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook) implement these multiplications [before CUDA graph capture](../src/collider_ml/models/coupled_slim.py). For a finite projection output $f_\theta(x)$ and constant $a$, the derivative of $a f_\theta(x)$ with respect to $\theta$ is $a\,\partial f_\theta(x)/\partial\theta$. Zero suppresses this data gradient. Decoupled weight decay may still affect nonzero weights. Keeping tensor dimensions, initialization and optimizer groups constant does not make the number of active degrees of freedom equal.

Restore a cell through [`build_model_phase`](../src/collider_ml/pipeline.py) with its exact `config.json` and a strict tensor load. The two constants are carried by the configuration. A bare `state_dict` cannot reconstruct the hooks. The [training code](../src/collider_ml/training/factorial_fit.py) verifies the initial state, first predictions and consumed indices within each block. [The endpoint verifier](../src/collider_ml/evaluation/factorial_records.py) checks the recorded norms of the disabled zero-initialized weights as well as predictions, labels and optimizer schedule.
