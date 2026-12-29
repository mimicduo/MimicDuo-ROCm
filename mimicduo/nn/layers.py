"""FlashSAC / MimicDuo network primitives and fused Triton RowRenormalizer."""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_RENORM_EPS = 1e-8
_MAX_TRITON_ROW = 4096
_TRITON_WARPS = {64: 2, 128: 2, 256: 2, 512: 4, 1024: 4, 2048: 8, 4096: 16}


def safe_tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    """Stable, C-infinity log|det J_tanh(x)| = 2 * (log 2 - x - softplus(-2x))."""
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


def apply_activation(x: torch.Tensor, act: str) -> torch.Tensor:
    """Apply configurable activation: 'relu' (vanilla FlashSAC), 'silu', or 'elu' (GSAC smooth)."""
    if act == "relu":
        return F.relu(x)
    if act == "silu":
        return F.silu(x)
    if act == "elu":
        return F.elu(x)
    raise ValueError(f"Unsupported activation {act!r}; expected 'relu', 'silu', or 'elu'")


# ---------------------------------------------------------------------------
# Single-stream (Actor) Unit-Norm Layers
# ---------------------------------------------------------------------------


class UnitLinear(nn.Module):
    """Bias-free linear layer with orthogonal init (gain=1) and row L2 projection."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.w = nn.Linear(input_dim, output_dim, bias=False)
        nn.init.orthogonal_(self.w.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.w(x))

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            self.w.weight.copy_(F.normalize(self.w.weight, dim=-1, eps=_RENORM_EPS))


class UnitLayerNorm(nn.Module):
    """Pure-PyTorch LayerNorm with joint affine renorm (create_graph=True safe, batch-independent)."""

    def __init__(self, input_dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.bias = nn.Parameter(torch.zeros(input_dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        del training
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        xc = xf - mean
        var = (xc * xc).mean(dim=-1, keepdim=True)
        out = xc * torch.rsqrt(var + self.eps) * self.weight.float() + self.bias.float()
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(self.weight * self.weight + self.bias * self.bias, dim=-1)
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + _RENORM_EPS)
            self.weight.mul_(norm_factor)
            self.bias.mul_(norm_factor)


class UnitRMSNorm(nn.Module):
    """Pure-PyTorch RMSNorm with unit-length scale vector (create_graph=True safe)."""

    def __init__(self, input_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        del training
        xf = x.float()
        rrms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)
        out = xf * rrms * self.weight.float()
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(self.weight * self.weight, dim=-1)
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + _RENORM_EPS)
            self.weight.mul_(norm_factor)


def make_unit_norm(input_dim: int, norm_type: str = "ln") -> nn.Module:
    if norm_type == "ln":
        return UnitLayerNorm(input_dim)
    if norm_type == "rms":
        return UnitRMSNorm(input_dim)
    raise ValueError(f"Unsupported norm_type {norm_type!r}; expected 'ln' or 'rms'")


class FlashSACEmbedder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, norm_type: str = "bn"):
        super().__init__()
        self.norm = make_unit_norm(input_dim, norm_type=norm_type)
        self.w = UnitLinear(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        return cast(torch.Tensor, self.w(self.norm(x, training=training)))


class FlashSACBlock(nn.Module):
    """SimBaV2 / FlashSAC residual block: x + act(Norm(W2(act(Norm(W1(x))))))."""

    def __init__(
        self,
        hidden_dim: int,
        expansion: int = 4,
        norm_type: str = "bn",
        act: str = "relu",
    ):
        super().__init__()
        self.act = act
        self.w1 = UnitLinear(hidden_dim, hidden_dim * expansion)
        self.norm1 = make_unit_norm(hidden_dim * expansion, norm_type=norm_type)
        self.w2 = UnitLinear(hidden_dim * expansion, hidden_dim)
        self.norm2 = make_unit_norm(hidden_dim, norm_type=norm_type)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        residual = x
        h = self.w1(x)
        h = self.norm1(h, training=training)
        h = apply_activation(h, self.act)
        h = self.w2(h)
        h = self.norm2(h, training=training)
        h = apply_activation(h, self.act)
        return h + residual


class NormalTanhPolicy(nn.Module):
    """Squashed Gaussian policy head with bounded tanh log_std and deterministic eps sampling."""

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
        mean_scale: float = 0.25,
        std_scale: float = 0.25,
        std_bias_init: float = 0.4,
    ):
        super().__init__()
        self.mean_w = UnitLinear(hidden_dim, action_dim)
        self.mean_bias = nn.Parameter(torch.zeros(action_dim))
        self.std_w = UnitLinear(hidden_dim, action_dim)
        self.std_bias = nn.Parameter(torch.full((action_dim,), float(std_bias_init)))
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mean_scale = float(mean_scale)
        self.std_scale = float(std_scale)

    def get_mean_and_log_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean_scale * F.linear(x, self.mean_w.w.weight.to(x.dtype)) + self.mean_bias.to(x.dtype)
        raw_log_std = self.std_scale * F.linear(x, self.std_w.w.weight.to(x.dtype)) + self.std_bias.to(x.dtype)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (
            1.0 + torch.tanh(raw_log_std)
        )
        return mean, log_std

    def get_mean_and_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.get_mean_and_log_std(x)
        return mean, torch.exp(log_std)

    def sample_with_eps(
        self, x: torch.Tensor, eps: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Reparameterized sampling with caller-provided noise ``eps`` (exact for Sobolev VJP)."""
        mean, log_std = self.get_mean_and_log_std(x)
        mean_f = mean.float()
        log_std_f = log_std.float()
        std_f = torch.exp(log_std_f)
        eps_f = eps.float()
        raw_action = mean_f + std_f * eps_f
        tanh_action = torch.tanh(raw_action)
        # Note: (raw_action - mean) / std == eps identically, so avoiding subtraction
        # eliminates 0/0 cancellation while preserving exact pathwise derivatives!
        log_prob = (
            -0.5 * (eps_f * eps_f + math.log(2.0 * math.pi))
            - log_std_f
            - safe_tanh_log_det_jacobian(raw_action)
        ).sum(dim=-1)
        return tanh_action, {
            "log_prob": log_prob,
            "mean": mean_f,
            "std": std_f,
            "raw_action": raw_action,
        }

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mean, log_std = self.get_mean_and_log_std(x)
        eps = torch.randn_like(mean, dtype=torch.float32)
        mean_f = mean.float()
        log_std_f = log_std.float()
        std_f = torch.exp(log_std_f)
        raw_action = mean_f + std_f * eps
        tanh_action = torch.tanh(raw_action)
        log_prob = (
            -0.5 * (eps * eps + math.log(2.0 * math.pi))
            - log_std_f
            - safe_tanh_log_det_jacobian(raw_action)
        ).sum(dim=-1)
        return tanh_action, {"log_prob": log_prob, "mean": mean_f, "std": std_f}


# ---------------------------------------------------------------------------
# Ensemble (Double Critic) Unit-Norm Layers
# ---------------------------------------------------------------------------


class EnsembleUnitLinear(nn.Module):
    """Bias-free batched ensemble linear layer (bmm, orthogonal init gain=1, double-bwd safe)."""

    def __init__(self, num_ensemble: int, input_dim: int, output_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_ensemble, output_dim, input_dim))
        for idx in range(num_ensemble):
            nn.init.orthogonal_(self.weight[idx], gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype) if self.weight.dtype != x.dtype else self.weight
        return torch.bmm(x, w.transpose(1, 2))

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            self.weight.copy_(F.normalize(self.weight, dim=-1, eps=_RENORM_EPS))


class EnsembleUnitLayerNorm(nn.Module):
    """Pure-PyTorch 3D [E, B, D] LayerNorm with joint affine renorm (create_graph=True safe)."""

    def __init__(self, num_ensemble: int, input_dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim))
        self.bias = nn.Parameter(torch.zeros(num_ensemble, input_dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        del training
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        xc = xf - mean
        var = (xc * xc).mean(dim=-1, keepdim=True)
        out = (
            xc * torch.rsqrt(var + self.eps) * self.weight.float().unsqueeze(1)
            + self.bias.float().unsqueeze(1)
        )
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(
                self.weight * self.weight + self.bias * self.bias, dim=-1, keepdim=True
            )
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + _RENORM_EPS)
            self.weight.mul_(norm_factor)
            self.bias.mul_(norm_factor)


class EnsembleUnitRMSNorm(nn.Module):
    """Pure-PyTorch 3D [E, B, D] RMSNorm with unit-length scale vector."""

    def __init__(self, num_ensemble: int, input_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        del training
        xf = x.float()
        rrms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)
        out = xf * rrms * self.weight.float().unsqueeze(1)
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(self.weight * self.weight, dim=-1, keepdim=True)
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + _RENORM_EPS)
            self.weight.mul_(norm_factor)


def make_ensemble_unit_norm(num_ensemble: int, input_dim: int, norm_type: str = "ln") -> nn.Module:
    if norm_type == "ln":
        return EnsembleUnitLayerNorm(num_ensemble, input_dim)
    if norm_type == "rms":
        return EnsembleUnitRMSNorm(num_ensemble, input_dim)
    raise ValueError(f"Unsupported norm_type {norm_type!r}; expected 'ln' or 'rms'")


class EnsembleEmbedder(nn.Module):
    def __init__(
        self,
        num_ensemble: int,
        input_dim: int,
        hidden_dim: int,
        norm_type: str = "bn",
    ):
        super().__init__()
        self.norm = make_ensemble_unit_norm(num_ensemble, input_dim, norm_type=norm_type)
        self.w = EnsembleUnitLinear(num_ensemble, input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        return cast(torch.Tensor, self.w(self.norm(x, training=training)))


class EnsembleBlock(nn.Module):
    """Ensemble SimBaV2 / FlashSAC residual block with configurable norm and activation."""

    def __init__(
        self,
        num_ensemble: int,
        hidden_dim: int,
        expansion: int = 4,
        norm_type: str = "bn",
        act: str = "relu",
    ):
        super().__init__()
        self.act = act
        self.w1 = EnsembleUnitLinear(num_ensemble, hidden_dim, hidden_dim * expansion)
        self.norm1 = make_ensemble_unit_norm(num_ensemble, hidden_dim * expansion, norm_type=norm_type)
        self.w2 = EnsembleUnitLinear(num_ensemble, hidden_dim * expansion, hidden_dim)
        self.norm2 = make_ensemble_unit_norm(num_ensemble, hidden_dim, norm_type=norm_type)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        residual = x
        h = self.w1(x)
        h = self.norm1(h, training=training)
        h = apply_activation(h, self.act)
        h = self.w2(h)
        h = self.norm2(h, training=training)
        h = apply_activation(h, self.act)
        return h + residual


class EnsembleCategoricalValue(nn.Module):
    """Distributional Q-value head (C51 or HL-Gauss, smooth & twice-differentiable)."""

    support: torch.Tensor

    def __init__(
        self,
        num_ensemble: int,
        hidden_dim: int,
        num_bins: int = 101,
        min_v: float = -5.0,
        max_v: float = 5.0,
        *,
        dist_type: str = "c51",
        zero_init: bool = False,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.min_v = float(min_v)
        self.max_v = float(max_v)
        self.dist_type = str(dist_type)
        self.zero_init = bool(zero_init)
        self.logit_w = EnsembleUnitLinear(num_ensemble, hidden_dim, self.num_bins)
        self.logit_bias = nn.Parameter(torch.zeros(num_ensemble, self.num_bins))
        if self.zero_init:
            with torch.no_grad():
                self.logit_w.weight.zero_()
                self.logit_bias.zero_()
            self.logit_w._skip_renorm = True  # type: ignore[attr-defined]
        if self.dist_type == "hlg":
            bin_w = (self.max_v - self.min_v) / float(self.num_bins)
            centers = self.min_v + (torch.arange(self.num_bins, dtype=torch.float32) + 0.5) * bin_w
            self.register_buffer("support", centers)
        else:
            self.register_buffer("support", torch.linspace(self.min_v, self.max_v, self.num_bins))

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.logit_w(x) + self.logit_bias.to(x.dtype).unsqueeze(1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits = self.forward_logits(x).float()
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        support = self.support.float().view(1, 1, -1)
        values = torch.sum(probs * support, dim=-1)
        return values, {"log_prob": log_probs}

    def forward_values(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(x).float()
        probs = F.softmax(logits, dim=-1)
        support = self.support.float().view(1, 1, -1)
        return torch.sum(probs * support, dim=-1)


# ---------------------------------------------------------------------------
# Fused Triton RowRenormalizer (Zero-Sync, CUDA-Graph-Safe)
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    _CLAMP_MODE = tl.constexpr(1)
    _JOINT_MODE = 0

    @triton.jit
    def _renorm_rows_kernel(
        base,
        joint,
        len_a,
        len_b,
        gain,
        eps,
        mode,
        group,
        row,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = tl.load(group + pid)
        r = tl.load(row + pid)
        la = tl.load(len_a + g)
        lb = tl.load(len_b + g)
        total_len = la + lb
        a_ptr = tl.load(base + g).to(tl.pointer_type(tl.float32)) + r * la
        b_ptr = tl.load(joint + g).to(tl.pointer_type(tl.float32)) + r * lb
        e = tl.load(eps + g)
        gain_val = tl.load(gain + g)
        is_clamp = tl.load(mode + g) == _CLAMP_MODE
        tile = tl.arange(0, BLOCK)

        if total_len <= BLOCK:
            in_a = tile < la
            in_b = (tile >= la) & (tile < total_len)
            a = tl.load(a_ptr + tile, mask=in_a, other=0.0)
            b = tl.load(b_ptr + tile - la, mask=in_b, other=0.0)
            total = tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)
            denom = tl.maximum(tl.sqrt_rn(total), e)
            factor = gain_val * tl.rsqrt(total + e)
            tl.store(
                a_ptr + tile,
                tl.where(is_clamp, tl.math.div_rn(a, denom), a * factor),
                mask=in_a,
            )
            tl.store(
                b_ptr + tile - la,
                tl.where(is_clamp, tl.math.div_rn(b, denom), b * factor),
                mask=in_b,
            )
        else:
            total = tl.zeros((), dtype=tl.float32)
            off = 0
            while off < total_len:
                offs = off + tile
                in_a = offs < la
                in_b = (offs >= la) & (offs < total_len)
                a = tl.load(a_ptr + offs, mask=in_a, other=0.0)
                b = tl.load(b_ptr + offs - la, mask=in_b, other=0.0)
                total += tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)
                off += BLOCK
            denom = tl.maximum(tl.sqrt_rn(total), e)
            factor = gain_val * tl.rsqrt(total + e)
            off = 0
            while off < total_len:
                offs = off + tile
                in_a = offs < la
                in_b = (offs >= la) & (offs < total_len)
                a = tl.load(a_ptr + offs, mask=in_a, other=0.0)
                b = tl.load(b_ptr + offs - la, mask=in_b, other=0.0)
                tl.store(
                    a_ptr + offs,
                    tl.where(is_clamp, tl.math.div_rn(a, denom), a * factor),
                    mask=in_a,
                )
                tl.store(
                    b_ptr + offs - la,
                    tl.where(is_clamp, tl.math.div_rn(b, denom), b * factor),
                    mask=in_b,
                )
                off += BLOCK


def _collect_renorm_groups(
    module: nn.Module,
) -> list[tuple[torch.Tensor, torch.Tensor | None, int, float]]:
    out: list[tuple[torch.Tensor, torch.Tensor | None, int, float]] = []
    for child in module.modules():
        if child is module or not callable(getattr(child, "normalize_parameters", None)):
            continue
        if getattr(child, "_skip_renorm", False):
            continue
        if isinstance(child, UnitLinear):
            out.append((child.w.weight, None, 1, 1.0))
        elif isinstance(child, EnsembleUnitLinear):
            out.append((child.weight, None, 1, 1.0))
        elif isinstance(child, (UnitLayerNorm, EnsembleUnitLayerNorm)):
            out.append((child.weight, child.bias, 0, math.sqrt(float(child.weight.shape[-1]))))
        elif isinstance(child, (UnitRMSNorm, EnsembleUnitRMSNorm)):
            out.append((child.weight, None, 0, math.sqrt(float(child.weight.shape[-1]))))
    return out


class RowRenormalizer:
    """Single-kernel batched post-step weight projection (zero-sync, CUDA-graph-safe).

    Falls back automatically to eager module-tree walk on CPU or when Triton is unavailable.
    """

    def __init__(self, module: nn.Module):
        self._module = module
        self._use_triton = False
        groups = _collect_renorm_groups(module)
        if not groups or not _HAS_TRITON:
            return
        device = groups[0][0].device
        if device.type != "cuda":
            return
        for first, joint, _m, _g in groups:
            width = first.shape[-1] + (joint.shape[-1] if joint is not None else 0)
            if (
                first.device != device
                or first.dtype != torch.float32
                or not first.is_contiguous()
                or int(triton.next_power_of_2(width)) > _MAX_TRITON_ROW
            ):
                return
            if joint is not None and (
                joint.device != device
                or joint.dtype != torch.float32
                or joint.shape != first.shape
                or not joint.is_contiguous()
            ):
                return

        def _col(vals: list[Any], dtype: torch.dtype) -> torch.Tensor:
            return torch.tensor(vals, dtype=dtype, device=device)

        self._tables = (
            _col([f.data_ptr() for f, _j, _m, _g in groups], torch.int64),
            _col([(j if j is not None else f).data_ptr() for f, j, _m, _g in groups], torch.int64),
            _col([f.shape[-1] for f, _j, _m, _g in groups], torch.int32),
            _col([j.shape[-1] if j is not None else 0 for _f, j, _m, _g in groups], torch.int32),
            _col([g for _f, _j, _m, g in groups], torch.float32),
            _col([_RENORM_EPS] * len(groups), torch.float32),
            _col([m for _f, _j, m, _g in groups], torch.int32),
        )
        items: list[tuple[int, int]] = []
        max_width = 0
        for idx, (first, joint, _m, _g) in enumerate(groups):
            width = first.shape[-1] + (joint.shape[-1] if joint is not None else 0)
            max_width = max(max_width, width)
            rows = first.numel() // first.shape[-1]
            items.extend((idx, r) for r in range(rows))
        block = min(512, max(64, int(triton.next_power_of_2(max_width))))
        self._group_ids = _col([g for g, _r in items], torch.int32)
        self._row_ids = _col([r for _g, r in items], torch.int32)
        self._block = block
        self._num_rows = int(self._row_ids.numel())
        self._use_triton = True

    @torch.no_grad()
    def __call__(self) -> None:
        if self._use_triton:
            base, joint, len_a, len_b, gain, eps, mode = self._tables
            _renorm_rows_kernel[(self._num_rows,)](
                base,
                joint,
                len_a,
                len_b,
                gain,
                eps,
                mode,
                self._group_ids,
                self._row_ids,
                BLOCK=self._block,
                num_warps=_TRITON_WARPS.get(self._block, 4),
            )
            return
        for child in self._module.modules():
            if child is self._module:
                continue
            fn = getattr(child, "normalize_parameters", None)
            if callable(fn):
                fn()
