"""Shared-pool bucketed CUDA Graph runners to reduce CUDA kernel-launch overhead.

Global context:
    Capture fixed sequence lengths to reduce launch overhead. Use only serial
    replays and consume or clone outputs before changing buckets. Numerical
    regression checks live in tests/test_cuda_graphs.py.
    https://docs.pytorch.org/docs/stable/notes/cuda.html#sharing-memory-across-captures

    Constraints enforced automatically:
      - Requires `set_to_none=False` on `optimizer.zero_grad()` so `AccumulateGrad` always
        accumulates into fixed `p.grad` GPU addresses across replays.
      - Pre-captures all length buckets on a side stream BEFORE step 0 (using synthetic valid
        inputs, then zeroing all grads) so gradient accumulation is never disturbed mid-step.
      - Falls back cleanly to eager mode for any batch whose size or sequence length does not
        fit the captured buckets (e.g., partial final batch in evaluation).
"""

from __future__ import annotations

import logging

import torch
from torch import nn

from collider_ml.training.losses import CompositeJetLoss

DEFAULT_TRAIN_BUCKETS: tuple[int, ...] = (48, 64, 80, 96, 112, 136)
DEFAULT_EVAL_BUCKETS: tuple[int, ...] = (32, 48, 64, 80, 96, 112, 136)


def model_supports_cuda_graphs(model: nn.Module, loss_fn: CompositeJetLoss | None = None) -> bool:
    """Check declared graph support for tensor-input models.

    This filter cannot prove that arbitrary code is capture-safe. The current
    tail surrogate uses a fixed-size topk. Check the actual model and loss on
    the target device before enabling graph capture for a new recipe.
    """
    _ = loss_fn
    if getattr(model, "expects_batch_dict", False):
        return False
    if not getattr(model, "supports_cuda_graphs", True):
        return False
    return True


def _copy_into_static_inputs(
    static_bufs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    include_labels: bool = True,
) -> None:
    """Copy exactly one full batch, checking metadata before changing any captured buffer."""
    keys = ("fourmomenta", "scalars", "mask", "is_spurion")
    # Tensor.copy_ broadcasts and casts by default. A single target must never silently
    # become the label for the whole batch. Shape and dtype checks do not read device data.
    # https://docs.pytorch.org/docs/main/generated/torch.Tensor.copy_.html
    if batch.get("fourmomenta") is None or batch["fourmomenta"].ndim != 3:
        raise ValueError("Missing or malformed graph batch")
    seq_n = batch["fourmomenta"].shape[1]
    bucket_n = static_bufs["fourmomenta"].shape[1]
    if not 0 < seq_n <= bucket_n:
        raise ValueError("Invalid graph sequence length")
    for key in (*keys, "labels") if include_labels else keys:
        src, dst = batch.get(key), static_bufs.get(key)
        if src is None or dst is None or src.dtype != dst.dtype or src.device != dst.device:
            raise ValueError(f"Missing graph input or incompatible type or device for {key}")
        shape = dst.shape if key == "labels" else (dst.shape[0], seq_n, *dst.shape[2:])
        if src.shape != shape:
            raise ValueError(f"Wrong graph input shape for {key}")

    for key in keys:
        dst = static_bufs[key]
        src = batch[key]
        dst[:, :seq_n].copy_(src, non_blocking=True)
        if seq_n < bucket_n:
            # Trailing padding slots must stay strictly masked False and zeroed
            dst[:, seq_n:].zero_()

    if include_labels:
        static_bufs["labels"].copy_(batch["labels"], non_blocking=True)


def _make_dummy_static_inputs(
    batch_size: int,
    bucket_n: int,
    in_s_channels: int,
    device: torch.device,
    include_labels: bool = True,
) -> dict[str, torch.Tensor]:
    """Allocate realistic non-degenerate static input buffers for safe graph warmup & capture."""
    # Realistic timelike 4-momenta `(E, px, py, pz)` so rest-frame boost has non-zero jet mass
    # A cold validation bucket (including after a restart) must not advance
    # the training dropout stream. Use a private generator for synthetic jets.
    # https://docs.pytorch.org/docs/2.11/generated/torch.Generator.html
    rng = torch.Generator(device=device).manual_seed(0)
    p3 = torch.randn(batch_size, bucket_n, 3, device=device, dtype=torch.float32, generator=rng) * 10.0
    p3[..., 0] += 50.0  # Align the synthetic particles roughly along the positive x-axis.
    e = torch.sqrt((p3 * p3).sum(dim=-1, keepdim=True) + 1.0)
    p4 = torch.cat([e, p3], dim=-1).contiguous()

    scalars = torch.zeros(batch_size, bucket_n, in_s_channels, device=device, dtype=torch.float32)
    scalars[:, :-3, 0] = 1.0
    mask = torch.ones(batch_size, bucket_n, device=device, dtype=torch.bool)
    is_spurion = torch.zeros(batch_size, bucket_n, device=device, dtype=torch.bool)
    if bucket_n >= 4 and in_s_channels >= 4:
        is_spurion[:, -3:] = True
        scalars[:, -3, 1] = 1.0
        scalars[:, -2, 2] = 1.0
        scalars[:, -1, 3] = 1.0

    bufs: dict[str, torch.Tensor] = {
        "fourmomenta": p4,
        "scalars": scalars,
        "mask": mask,
        "is_spurion": is_spurion,
    }
    if include_labels:
        # Alternating 0/1 labels ensure balanced positive & negative pairs during PartialAUC graph warmup/capture
        bufs["labels"] = torch.arange(batch_size, device=device, dtype=torch.long) % 2
    return bufs


class BucketedCUDAGraphTrainRunner:
    """Shared-pool CUDA Graphs for forward and backward microbatches.

    Local explanation:
        Maintains one `torch.cuda.CUDAGraph` per bucket length `N_b in buckets`, all sharing
        one `graph_pool_handle()`. Measure allocation and reservation separately.
        Each replay runs `forward -> scaled_loss = loss / grad_accum -> scaled_loss.backward()`,
        accumulating directly into fixed `p.grad` tensors (`set_to_none=False`).
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: CompositeJetLoss,
        batch_size: int,
        grad_accum_steps: int,
        in_s_channels: int,
        device: torch.device,
        buckets: tuple[int, ...] = DEFAULT_TRAIN_BUCKETS,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.bfloat16,
        logger: logging.Logger | None = None,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.batch_size = int(batch_size)
        self.grad_accum_steps = int(grad_accum_steps)
        self.in_s_channels = int(in_s_channels)
        self.device = device
        self.buckets = tuple(sorted(buckets))
        self.use_amp = bool(use_amp)
        self.amp_dtype = amp_dtype
        self.pool = torch.cuda.graph_pool_handle()
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._static_inputs: dict[int, dict[str, torch.Tensor]] = {}
        self._static_ce: dict[int, torch.Tensor] = {}
        self._static_total: dict[int, torch.Tensor] = {}

        # For small batches retain pair activations to avoid backward recomputation.
        pair_enc = getattr(model, "pair_encoder", None)
        if pair_enc is not None and getattr(pair_enc, "checkpoint_mlp", False) and self.batch_size <= 32:
            pair_enc.checkpoint_mlp = False

        self._precapture_all(logger=logger)

    def _precapture_all(self, logger: logging.Logger | None = None) -> None:
        """Warm up and capture all length buckets on a side stream before step 0."""
        was_training = self.model.training
        self.model.train()
        amp_ctx = torch.amp.autocast(
            device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp
        )

        # Ensure every trainable parameter owns a permanent `.grad` tensor BEFORE graph capture
        for p in self.model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)

        side_stream = torch.cuda.Stream(device=self.device)

        # Save and restore generator state around synthetic warmup and capture.
        with torch.random.fork_rng(devices=[self.device]):
            # Capture largest bucket first so shared pool pre-allocates peak workspace cleanly
            for bucket_n in reversed(self.buckets):
                bufs = _make_dummy_static_inputs(
                    self.batch_size, bucket_n, self.in_s_channels, self.device, include_labels=True
                )
                # Wait after producing every bucket. An earlier wait only covers
                # work already submitted when the producer event was recorded.
                # https://github.com/pytorch/pytorch/blob/v2.11.0/torch/cuda/streams.py#L58-L74
                side_stream.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(side_stream):
                    for _ in range(3):
                        self.model.zero_grad(set_to_none=False)
                        with amp_ctx:
                            lg = self.model(
                                fourmomenta=bufs["fourmomenta"],
                                scalars=bufs["scalars"],
                                mask=bufs["mask"],
                                is_spurion=bufs["is_spurion"],
                                return_features=False,
                            )
                            tot_l, _ = self.loss_fn.compute_tensors(lg, bufs["labels"])
                            scaled = tot_l / float(self.grad_accum_steps)
                        scaled.backward()
                    del lg, tot_l, scaled
                torch.cuda.current_stream(device=self.device).wait_stream(side_stream)

                g = torch.cuda.CUDAGraph()
                self.model.zero_grad(set_to_none=False)
                with torch.cuda.graph(g, pool=self.pool, stream=side_stream):
                    with amp_ctx:
                        s_lg = self.model(
                            fourmomenta=bufs["fourmomenta"],
                            scalars=bufs["scalars"],
                            mask=bufs["mask"],
                            is_spurion=bufs["is_spurion"],
                            return_features=False,
                        )
                        s_tot, s_ce = self.loss_fn.compute_tensors(s_lg, bufs["labels"])
                        s_scaled = s_tot / float(self.grad_accum_steps)
                    s_scaled.backward()

                self._graphs[bucket_n] = g
                self._static_inputs[bucket_n] = bufs
                self._static_total[bucket_n] = s_tot
                self._static_ce[bucket_n] = s_ce

        # Zero gradients completely so step 0 starts spotless
        self.model.zero_grad(set_to_none=False)
        torch.cuda.synchronize(self.device)
        if not was_training:
            self.model.eval()
        if logger is not None:
            resv_gb = torch.cuda.memory_reserved(self.device) / (1024**3)
            logger.info(
                "Captured %d shared-pool CUDA Graphs (bs=%d, buckets=%s) | reserved=%.2f GiB",
                len(self._graphs),
                self.batch_size,
                self.buckets,
                resv_gb,
            )

    def _select_bucket(self, seq_n: int) -> int | None:
        for b_n in self.buckets:
            if seq_n <= b_n:
                return b_n
        return None

    def step_microbatch(self, batch_dev: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Replay captured forward+backward graph into `p.grad`, returning `(loss_total, loss_ce)` GPU scalars.

        Returns `None` if batch shape does not match captured buckets (caller falls back to eager).
        """
        bs, seq_n = int(batch_dev["fourmomenta"].shape[0]), int(batch_dev["fourmomenta"].shape[1])
        if bs != self.batch_size:
            return None
        bucket_n = self._select_bucket(seq_n)
        if bucket_n is None:
            return None
        _copy_into_static_inputs(self._static_inputs[bucket_n], batch_dev, include_labels=True)
        self._graphs[bucket_n].replay()
        return self._static_total[bucket_n], self._static_ce[bucket_n]

    def clear(self) -> None:
        """Release all captured training graphs and static buffers cleanly."""
        self._graphs.clear()
        self._static_inputs.clear()
        self._static_ce.clear()
        self._static_total.clear()


class BucketedCUDAGraphEvalRunner:
    """Replay forward graphs serially, copying each result out of the shared pool.

    The speed depends on shapes, capture overhead and GPU. The reported training
    timings do not measure a controlled speedup over eager evaluation.
    https://docs.pytorch.org/docs/stable/notes/cuda.html#sharing-memory-across-captures
    """

    def __init__(
        self,
        model: nn.Module,
        batch_size: int,
        in_s_channels: int,
        device: torch.device,
        buckets: tuple[int, ...] = DEFAULT_EVAL_BUCKETS,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model = model
        self.batch_size = int(batch_size)
        self.in_s_channels = int(in_s_channels)
        self.device = device
        self.buckets = tuple(sorted(buckets))
        self.use_amp = bool(use_amp)
        self.amp_dtype = amp_dtype
        self.pool = torch.cuda.graph_pool_handle()
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._static_inputs: dict[int, dict[str, torch.Tensor]] = {}
        self._static_logits: dict[int, torch.Tensor] = {}

    def _ensure_bucket(self, bucket_n: int) -> None:
        if bucket_n in self._graphs:
            return
        was_training = self.model.training
        self.model.eval()
        amp_ctx = torch.amp.autocast(
            device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp
        )
        bufs = _make_dummy_static_inputs(
            self.batch_size, bucket_n, self.in_s_channels, self.device, include_labels=False
        )
        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.no_grad(), torch.cuda.stream(side_stream):
            for _ in range(2):
                with amp_ctx:
                    _ = self.model(
                        fourmomenta=bufs["fourmomenta"],
                        scalars=bufs["scalars"],
                        mask=bufs["mask"],
                        is_spurion=bufs["is_spurion"],
                        return_features=False,
                    )
        torch.cuda.current_stream(device=self.device).wait_stream(side_stream)

        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g, pool=self.pool, stream=side_stream):
            with amp_ctx:
                s_lg = self.model(
                    fourmomenta=bufs["fourmomenta"],
                    scalars=bufs["scalars"],
                    mask=bufs["mask"],
                    is_spurion=bufs["is_spurion"],
                    return_features=False,
                )
        self._graphs[bucket_n] = g
        self._static_inputs[bucket_n] = bufs
        self._static_logits[bucket_n] = s_lg
        if was_training:
            self.model.train()

    def forward(self, batch_dev: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """Run forward-only replay and return cloned logits, or `None` for eager fallback."""
        bs, seq_n = int(batch_dev["fourmomenta"].shape[0]), int(batch_dev["fourmomenta"].shape[1])
        if bs != self.batch_size:
            return None
        bucket_n = next((b_n for b_n in self.buckets if seq_n <= b_n), None)
        if bucket_n is None:
            return None
        self._ensure_bucket(bucket_n)
        _copy_into_static_inputs(self._static_inputs[bucket_n], batch_dev, include_labels=False)
        self._graphs[bucket_n].replay()
        return self._static_logits[bucket_n].clone()

    def clear(self) -> None:
        """Release captured evaluation graphs cleanly."""
        self._graphs.clear()
        self._static_inputs.clear()
        self._static_logits.clear()
