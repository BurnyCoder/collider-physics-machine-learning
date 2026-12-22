"""Irrep-block-aware optimizers (Split-Block FP32 Muon, BlockNorm-AdamW, Lion, AdamW).

Global context:
    A local variant motivated by https://arxiv.org/abs/2609.08381 and
    https://github.com/KellerJordan/Muon. It is not a replication of either study.
      1. Fused QKV (`attention.linear_in`) and GLU (`mlp.linear_up`) projections concatenate
         independent linear maps along `dim=0`. We split them into their true constituent
         blocks (`3` for QKV, `3` for `weight_v` in GLU, `2` for `weight_s` in GLU) BEFORE
         applying the Newton-Schulz polynomial or spectral block normalization.
      2. Newton-Schulz runs strictly in FP32 with aspect scaling `sqrt(max(1, m / n))`
         (Keller Jordan 2024 standard Muon rectangular scaling; cf. Moonlight arXiv:2502.16982
         Eq. 2 uses a different `0.2 * sqrt(max(m, n))` rule). This does not guarantee
         equal RMS updates across channel widths.
      3. Input embedding (`linear_in`), output readout (`linear_out`/`head`), pairwise bias
         MLP (`pair_encoder`), class tokens, norms, biases, and 1D params route to AdamW.
      4. Logs the ratio of median gradient spectral norms before the optimizer step.

References:
    - arXiv:2609.08381 (Equivariance Breaks the Learning Rate, 2026)
    - Jordan et al. (2024), Muon: An optimizer for hidden layers in neural networks
    - Liu et al. (2025), Muon is Scalable for LLM Training (Moonlight), arXiv:2502.16982
    - Chen et al. (2023), Symbolic Discovery of Optimization Algorithms (Lion), arXiv:2302.06675
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from pytorch_optimizer import Lion
from torch import nn
from torch.optim import AdamW, Optimizer


def zeropower_via_newtonschulz5_batched_fp32(grads: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz orthogonalization in strict FP32 over `(K, m, n)`.

    Groups identically shaped blocks to reduce kernel calls. The finite polynomial
    approximates a polar factor. See https://github.com/KellerJordan/Muon.
    """
    if grads.ndim != 3:
        raise ValueError(f"Expected 3D batched matrix tensor `(K, m, n)`, got shape {tuple(grads.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grads.float()
    orig_m, orig_n = x.size(1), x.size(2)
    transposed = orig_m > orig_n
    if transposed:
        x = x.transpose(-1, -2).contiguous()
    norms = x.flatten(1).norm(dim=1).view(-1, 1, 1)
    x = x / (norms + eps)
    for _ in range(steps):
        aa = torch.bmm(x, x.transpose(-1, -2))
        bb = b * aa + c * torch.bmm(aa, aa)
        x = a * x + torch.bmm(bb, x)
    if transposed:
        x = x.transpose(-1, -2).contiguous()
    scale = math.sqrt(max(1.0, float(orig_m) / float(orig_n)))
    return (x * scale).to(grads.dtype)


def zeropower_via_newtonschulz5_fp32(grad: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Orthogonalize a 2D matrix via 5-step quintic Newton-Schulz strictly in FP32.

    Local explanation:
        Computes `U V^T` approximation of the SVD `G = U S V^T` using Keller Jordan's quintic
        coefficients `(a=3.4445, b=-4.7750, c=2.0315)`, then rescales by `sqrt(max(1, m/n))`
        (Keller Jordan 2024 Muon rectangular scaling; cf. Moonlight arXiv:2502.16982 Eq. 2
        `0.2 * sqrt(max(m, n))`). This variant uses FP32 and does not guarantee
        equal update norms. Compare https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html.
    """
    if grad.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {tuple(grad.shape)}")
    return zeropower_via_newtonschulz5_batched_fp32(grad.unsqueeze(0), steps=steps, eps=eps).squeeze(0)


def infer_split_chunks(param_name: str, shape: tuple[int, ...]) -> int:
    """Determine how many logical sub-blocks are fused along `dim=0` of a 2D parameter.

    Global context (Review Pass 1 C7):
        - `attention.linear_in.weight_v` / `weight_s`: fused Q, K, V -> `3` chunks
        - `mlp.linear_up.weight_v`: fused `(v_pre, v_g1, v_g2)` -> `3` chunks
        - `mlp.linear_up.weight_s`: fused `(s_pre, s_gates)` -> `2` chunks
        - `cross_attn.linear_in_kv.weight_v` / `weight_s`: fused K, V -> `2` chunks
    """
    if len(shape) != 2:
        return 1
    out_dim = shape[0]
    if ("attention.linear_in." in param_name or ".in_proj_weight" in param_name) and out_dim % 3 == 0:
        return 3
    if ("mlp.linear_up.weight_v" in param_name or "mlp.layers.0.linear.weight_v" in param_name) and out_dim % 3 == 0:
        return 3
    if ("mlp.linear_up.linear_s.weight" in param_name or "mlp.layers.0.linear.linear_s.weight" in param_name) and out_dim % 2 == 0:
        return 2
    if "cross_attn.linear_in_kv." in param_name and out_dim % 2 == 0:
        return 2
    return 1


def is_hidden_irrep_matrix(param_name: str, param: torch.Tensor) -> bool:
    """Return True iff `param` is an internal transformer 2D weight eligible for Muon/BlockNorm.

    Excludes top-level `linear_in` (embedding), `linear_out`/`head` (readout), `pair_encoder`,
    `local_knn`, norms, biases, and 1D scalars (routing all of those cleanly to AdamW).
    """
    if param.ndim != 2 or not param.requires_grad:
        return False
    excluded_prefixes = ("linear_in.", "linear_out.", "head.", "pair_encoder.", "local_knn.")
    if param_name.startswith(excluded_prefixes):
        return False
    # Only apply to hidden transformer & class-attention block 2D linear weights
    return (".blocks." in f".{param_name}" or ".cls_blocks." in f".{param_name}") and "weight" in param_name


class SplitBlockMuon(Optimizer):
    """Split-block FP32 Muon optimizer for hidden 2D irrep matrices + decoupled AdamW for others.

    Global context:
        Split fused QKV and GLU projections into logical blocks before applying the
        polynomial. Scalar and vector projections already have separate weights.
        The architecture constrains the symmetry, not this update rule.
    """

    def __init__(
        self,
        param_groups: Iterable[dict],
        lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adamw_lr: float = 3e-4,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_wd: float = 0.01,
        adamw_eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_wd=adamw_wd,
            adamw_eps=adamw_eps,
            use_muon=False,
            split_chunks=1,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        """Apply one shape-batched split-block FP32 Muon / foreach AdamW update step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("use_muon", False):
                lr = float(group["lr"])
                mu = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                wd = float(group["weight_decay"])
                chunks = int(group.get("split_chunks", 1))

                params: list[torch.Tensor] = []
                grads: list[torch.Tensor] = []
                bufs: list[torch.Tensor] = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p.grad)
                    params.append(p)
                    grads.append(p.grad)
                    bufs.append(state["momentum_buffer"])
                if not params:
                    continue

                # Batched momentum update across all parameters in the group
                torch._foreach_mul_(bufs, mu)
                torch._foreach_add_(bufs, grads)
                update_ins = torch._foreach_add(grads, bufs, alpha=mu) if nesterov else bufs

                # Split fused QKV / GLU matrices into logical sub-blocks and batch by exact shape
                shape_buckets: dict[tuple[int, int, torch.device, torch.dtype], list[tuple[int, int, torch.Tensor]]] = {}
                param_chunk_counts: list[int] = []
                for p_idx, u_in in enumerate(update_ins):
                    if chunks > 1 and u_in.shape[0] % chunks == 0:
                        subs = u_in.chunk(chunks, dim=0)
                    else:
                        subs = (u_in,)
                    param_chunk_counts.append(len(subs))
                    for c_idx, sub in enumerate(subs):
                        key = (int(sub.shape[0]), int(sub.shape[1]), sub.device, sub.dtype)
                        shape_buckets.setdefault(key, []).append((p_idx, c_idx, sub))

                # Orthogonalize each unique matrix shape in ONE batched FP32 bmm kernel sequence
                assembled: list[list[torch.Tensor | None]] = [[None] * c for c in param_chunk_counts]
                for entries in shape_buckets.values():
                    stacked = torch.stack([e[2] for e in entries], dim=0)
                    orth_batched = zeropower_via_newtonschulz5_batched_fp32(stacked, steps=ns_steps)
                    for idx, (p_idx, c_idx, _) in enumerate(entries):
                        assembled[p_idx][c_idx] = orth_batched[idx]

                orth_updates = [
                    chunks_list[0] if len(chunks_list) == 1 else torch.cat(chunks_list, dim=0)  # type: ignore[arg-type]
                    for chunks_list in assembled
                ]
                if wd != 0.0:
                    torch._foreach_mul_(params, 1.0 - lr * wd)
                torch._foreach_add_(params, orth_updates, alpha=-lr)
            else:
                # Foreach decoupled AdamW step reading `group["lr"]` so PyTorch schedulers decay all groups
                lr = float(group["lr"])
                beta1, beta2 = group["adamw_betas"]
                wd = float(group["weight_decay"])
                eps = float(group["adamw_eps"])

                params_a: list[torch.Tensor] = []
                grads_a: list[torch.Tensor] = []
                exp_avgs: list[torch.Tensor] = []
                exp_avg_sqs: list[torch.Tensor] = []
                steps: list[int] = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p.grad)
                        state["exp_avg_sq"] = torch.zeros_like(p.grad)
                    state["step"] += 1
                    steps.append(int(state["step"]))
                    params_a.append(p)
                    grads_a.append(p.grad)
                    exp_avgs.append(state["exp_avg"])
                    exp_avg_sqs.append(state["exp_avg_sq"])
                if not params_a:
                    continue

                torch._foreach_mul_(exp_avgs, beta1)
                torch._foreach_add_(exp_avgs, grads_a, alpha=1.0 - beta1)
                torch._foreach_mul_(exp_avg_sqs, beta2)
                torch._foreach_addcmul_(exp_avg_sqs, grads_a, grads_a, value=1.0 - beta2)
                # Each state advances only when its gradient exists. Keep the dense
                # fast path, with scalar lists for conditionally used parameters.
                # https://github.com/pytorch/pytorch/blob/main/torch/optim/adam.py
                if steps.count(steps[0]) == len(steps):
                    bc2_sqrt = math.sqrt(1.0 - beta2**steps[0])
                    correction = -lr / (1.0 - beta1**steps[0])
                else:
                    bc2_sqrt = [math.sqrt(1.0 - beta2**s) for s in steps]
                    correction = [-lr / (1.0 - beta1**s) for s in steps]
                denoms = torch._foreach_sqrt(exp_avg_sqs)
                torch._foreach_div_(denoms, bc2_sqrt)
                torch._foreach_add_(denoms, eps)
                if wd != 0.0:
                    torch._foreach_mul_(params_a, 1.0 - lr * wd)
                torch._foreach_addcdiv_(params_a, exp_avgs, denoms, correction)
        return loss


class BlockNormAdamW(Optimizer):
    """Per-irrep-block spectrally normalized AdamW (`arXiv:2609.08381`).

    Global context:
        Computes standard AdamW direction `u` per parameter, splits fused QKV / GLU matrices
        into their true constituent blocks along `dim=0`, and normalizes each hidden 2D irrep
        block by its spectral norm (via 3-iter power iteration) scaled by `sqrt(max(1, m/n))`
        so vector and scalar blocks move with matched operator-norm step sizes.
    """

    def __init__(
        self,
        param_groups: Iterable[dict],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        power_iters: int = 3,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            eps=eps,
            power_iters=power_iters,
            use_block_norm=False,
            split_chunks=1,
        )
        super().__init__(param_groups, defaults)

    @staticmethod
    def _spectral_norm(mat: torch.Tensor, iters: int = 3, eps: float = 1e-7) -> torch.Tensor:
        """Compute exact top singular value `sigma_max(mat)` in FP32 (Review Pass 2 M2).

        Uses `torch.linalg.matrix_norm(..., ord=2)` so zero-row-sum or degenerate matrices
        never collapse power iteration to `eps` and explode the step size.
        """
        return torch.linalg.matrix_norm(mat.float(), ord=2).clamp(min=eps)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        """Apply one irrep-block spectrally normalized AdamW step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            eps = group["eps"]
            use_bn = bool(group.get("use_block_norm", False))
            chunks = int(group.get("split_chunks", 1))
            power_iters = int(group.get("power_iters", 3))

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(g)
                    state["exp_avg_sq"] = torch.zeros_like(g)
                state["step"] += 1
                step_t = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                bc1 = 1.0 - beta1**step_t
                bc2 = 1.0 - beta2**step_t
                raw_update = (exp_avg / bc1) / ((exp_avg_sq.sqrt() / math.sqrt(bc2)) + eps)

                if use_bn and raw_update.ndim == 2:
                    sub_list = raw_update.chunk(chunks, dim=0) if (chunks > 1 and raw_update.shape[0] % chunks == 0) else (raw_update,)
                    normed = []
                    for sub in sub_list:
                        sigma = self._spectral_norm(sub, iters=power_iters)
                        scale = math.sqrt(max(1.0, float(sub.shape[0]) / float(sub.shape[1])))
                        normed.append(sub * (scale / sigma).to(sub.dtype))
                    update = torch.cat(normed, dim=0)
                else:
                    update = raw_update

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss


def _is_no_decay_param(name: str, param: torch.Tensor, extra_no_decay: set[str]) -> bool:
    """Return True for biases, norms, tokens, gates, and 1D params excluded from weight decay (M3)."""
    if param.ndim < 2:
        return True
    low = name.lower()
    tokens = {"bias", "norm", "token", "cls_v_scales", "bias_gate", "adapter_alpha", "res_gate"} | extra_no_decay
    return any(tok in low for tok in tokens)


def build_optimizer(
    model: nn.Module,
    name: str = "lion",
    lr: float = 3e-5,
    weight_decay: float = 2.0,
    adamw_lr: float | None = None,
    adamw_wd: float = 0.01,
    betas: tuple[float, float] | None = None,
    body_lr_factor: float = 1.0,
) -> Optimizer:
    """Construct preregistered optimizer (`lion`, `adamw`, `muon`, or `blocknorm_adamw`).

    Global context:
        - `lion`: Exact `L-GATr-slim` baseline (`lr=3e-5, wd=2.0, betas=(0.9, 0.99)`) OR
          official `OmniLearned` differential fine-tuning (`body_lr_factor=0.2` or `lr_body=lr/5`,
          `betas=(0.95, 0.98), wd=0.0`, Review Pass 2 M5).
        - `muon`: Split-block FP32 Muon on hidden 2D irrep blocks + AdamW on embedding/head/1D.
        - `blocknorm_adamw`: Per-block spectrally normalized AdamW (`arXiv:2609.08381`).
        Excludes tokens, gates, norms, and biases from weight decay (Review Pass 2 M3).
    """
    opt_name = name.lower()
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    extra_nd: set[str] = set()
    if hasattr(model, "no_weight_decay") and callable(model.no_weight_decay):
        extra_nd = {str(x).lower() for x in model.no_weight_decay()}

    if opt_name == "lion":
        lion_betas = tuple(betas) if betas is not None else (0.9, 0.99)
        if body_lr_factor != 1.0:
            body_decay, body_nd, head_decay, head_nd = [], [], [], []
            for pname, p in trainable:
                is_body = pname.startswith("pet.body.")
                is_nd = _is_no_decay_param(pname, p, extra_nd)
                if is_body and not is_nd:
                    body_decay.append(p)
                elif is_body and is_nd:
                    body_nd.append(p)
                elif not is_nd:
                    head_decay.append(p)
                else:
                    head_nd.append(p)
            groups = []
            if body_decay:
                groups.append({"params": body_decay, "lr": lr * body_lr_factor, "weight_decay": weight_decay})
            if body_nd:
                groups.append({"params": body_nd, "lr": lr * body_lr_factor, "weight_decay": 0.0})
            if head_decay:
                groups.append({"params": head_decay, "lr": lr, "weight_decay": weight_decay})
            if head_nd:
                groups.append({"params": head_nd, "lr": lr, "weight_decay": 0.0})
            return Lion(groups, lr=lr, weight_decay=weight_decay, betas=lion_betas)
        decay = [p for n, p in trainable if not _is_no_decay_param(n, p, extra_nd)]
        no_decay = [p for n, p in trainable if _is_no_decay_param(n, p, extra_nd)]
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return Lion(groups, lr=lr, weight_decay=weight_decay, betas=lion_betas)

    if opt_name == "adamw":
        aw_betas = tuple(betas) if betas is not None else (0.9, 0.95)
        decay = [p for n, p in trainable if not _is_no_decay_param(n, p, extra_nd)]
        no_decay = [p for n, p in trainable if _is_no_decay_param(n, p, extra_nd)]
        return AdamW(
            [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr,
            betas=aw_betas,
        )

    if opt_name in ("muon", "blocknorm_adamw"):
        # Partition hidden 2D matrices by their logical fused chunk count (1, 2, or 3)
        chunk_buckets: dict[int, list[torch.Tensor]] = {1: [], 2: [], 3: []}
        other_decay: list[torch.Tensor] = []
        other_no_decay: list[torch.Tensor] = []

        for pname, p in trainable:
            if is_hidden_irrep_matrix(pname, p):
                k = infer_split_chunks(pname, tuple(p.shape))
                chunk_buckets[k].append(p)
            elif not _is_no_decay_param(pname, p, extra_nd):
                other_decay.append(p)
            else:
                other_no_decay.append(p)

        groups: list[dict] = []
        if opt_name == "muon":
            aux_lr = adamw_lr if adamw_lr is not None else min(lr, 3e-4)
            for k, params in chunk_buckets.items():
                if params:
                    groups.append({"params": params, "use_muon": True, "split_chunks": k, "lr": lr, "weight_decay": weight_decay})
            if other_decay:
                groups.append({"params": other_decay, "use_muon": False, "lr": aux_lr, "weight_decay": adamw_wd})
            if other_no_decay:
                groups.append({"params": other_no_decay, "use_muon": False, "lr": aux_lr, "weight_decay": 0.0})
            return SplitBlockMuon(groups, lr=lr, weight_decay=weight_decay, adamw_lr=aux_lr, adamw_wd=adamw_wd)

        # blocknorm_adamw
        for k, params in chunk_buckets.items():
            if params:
                groups.append({"params": params, "use_block_norm": True, "split_chunks": k, "lr": lr, "weight_decay": weight_decay})
        if other_decay:
            groups.append({"params": other_decay, "use_block_norm": False, "lr": adamw_lr or lr, "weight_decay": adamw_wd})
        if other_no_decay:
            groups.append({"params": other_no_decay, "use_block_norm": False, "lr": adamw_lr or lr, "weight_decay": 0.0})
        return BlockNormAdamW(groups, lr=lr, weight_decay=weight_decay)

    raise ValueError(f"Unknown optimizer '{name}'. Supported: lion, adamw, muon, blocknorm_adamw.")


@torch.no_grad()
def compute_irrep_spectral_ratio(model: nn.Module) -> dict[str, float]:
    """Measure median vector vs. scalar gradient spectral norm ratio `R = sigma_v / sigma_s`.

    Global context (`arXiv:2609.08381`):
        Compare vector and scalar hidden projections after clipping. For even counts
        torch.median chooses the lower central value. No ratio exists for a plain PFN.
        https://docs.pytorch.org/docs/main/generated/torch.median.html
    """
    v_norms: list[float] = []
    s_norms: list[float] = []
    for pname, p in model.named_parameters():
        if p.grad is None or p.ndim != 2 or not is_hidden_irrep_matrix(pname, p):
            continue
        chunks = infer_split_chunks(pname, tuple(p.shape))
        subs = p.grad.chunk(chunks, dim=0) if (chunks > 1 and p.grad.shape[0] % chunks == 0) else (p.grad,)
        for sub in subs:
            # Top singular value in FP32
            smax = float(torch.linalg.matrix_norm(sub.float(), ord=2).item())
            if pname.endswith("weight_v"):
                v_norms.append(smax)
            elif pname.endswith("linear_s.weight"):
                s_norms.append(smax)
    if not v_norms or not s_norms:
        return {}
    med_v = float(torch.tensor(v_norms).median().item())
    med_s = float(torch.tensor(s_norms).median().item())
    stats = {"sigma_v_median": med_v, "sigma_s_median": med_s}
    if med_s > 0:
        stats["irrep_spectral_ratio"] = med_v / med_s
    return stats
