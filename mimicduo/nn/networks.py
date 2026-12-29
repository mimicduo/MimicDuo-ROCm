"""MimicDuo Actor, Critic, and BONES-SEED G1 Tracking Task definitions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mimicduo.nn.layers import (
    EnsembleBlock,
    EnsembleCategoricalValue,
    EnsembleEmbedder,
    EnsembleUnitRMSNorm,
    FlashSACBlock,
    FlashSACEmbedder,
    NormalTanhPolicy,
    RowRenormalizer,
    UnitLinear,
    UnitRMSNorm,
    apply_activation,
    make_unit_norm,
)


def _hybrid_squash_fwd(raw: torch.Tensor, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Odd policy head squash ``f_beta(u) = (1 - beta) * tanh(u) + beta * u`` and ``log f'_beta(u)``."""
    if beta == 1.0:
        return raw, torch.zeros_like(raw)
    one_m_b = 1.0 - beta
    t = torch.tanh(raw)
    act = one_m_b * t + beta * raw
    e = torch.exp(-2.0 * raw.abs())
    sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
    ldj = torch.log((one_m_b * sech2 + beta).clamp_min(1e-30))
    return act, ldj

from mimicduo.engine.task_ops import DEFAULT_NABLA_BAKED as DEFAULT_BAKED_NABLA

REPO_ROOT = Path(__file__).resolve().parents[2]

# Exact NablaMimic / BeyondMimic G1 tracking constants
BM_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
ANCHOR_BODY = "torso_link"
ANCHOR_K = BM_BODIES.index(ANCHOR_BODY)  # 7
DT = 0.02
PROPRIO_DIM = 93
GOAL_FRAME_DIM = 68
GOAL_FRAME_DIM_73 = 73
ANCHOR_DIM = 9
ANCHOR_ORI_DIM = 6
ROOT_ERR_DIM = 4
XI_DIM = 33
OMEGA = 10.0 * 2.0 * math.pi
Q0_MAP = {
    "hip_pitch": -0.312,
    "knee": 0.669,
    "ankle_pitch": -0.363,
    "elbow": 0.6,
    "left_shoulder_roll": 0.2,
    "right_shoulder_roll": -0.2,
    "shoulder_pitch": 0.2,
}
REW_STD = {
    "body_pos": 0.3,
    "body_ori": 0.4,
    "body_lin_vel": 1.0,
    "body_ang_vel": 3.14,
    "root_pos": 0.3,
    "root_ori": 0.4,
}
REW_W = {
    "body_pos": 1.0,
    "body_ori": 1.0,
    "body_lin_vel": 1.0,
    "body_ang_vel": 1.0,
    "root_pos": 0.5,
    "root_ori": 0.5,
    "action_rate": -0.1,
    "joint_limit": -2.0,
}
REW_TERMS = tuple(REW_W.keys())
MAX_REWARD = DT * (
    REW_W["body_pos"]
    + REW_W["body_ori"]
    + REW_W["body_lin_vel"]
    + REW_W["body_ang_vel"]
    + REW_W["root_pos"]
    + REW_W["root_ori"]
)  # 0.10
NOISE_LIM = {
    "joint_pos": 0.01,
    "joint_vel": 0.5,
    "ang_vel": 0.2,
    "gravity": 0.05,
}
OBS_SCALE = {"joint_vel": 1.0 / 5.0, "ang_vel": 1.0 / 2.0}


# ---------------------------------------------------------------------------
# FlashSAC / GSAC Networks
# ---------------------------------------------------------------------------


def _normalize_int_tuple(val: int | Sequence[int] | str | None) -> tuple[int, ...]:
    if val is None:
        return ()
    if isinstance(val, int):
        return (int(val),) if int(val) > 0 else ()
    if isinstance(val, str):
        return tuple(int(tok.strip()) for tok in val.split(",") if tok.strip() and int(tok.strip()) > 0)
    return tuple(int(v) for v in val if int(v) > 0)


class GoalBottleneckEncoder(nn.Module):
    """Sagittal-equivariant goal-compression bottleneck: RMSNorm -> SiLU MLP -> tanh(z).

    When ``emb_norm_type="rms"`` and every hidden width / ``enc_dim`` is even, pairing with
    ``FlatSymProjector`` (``swap_map`` on hidden & latent ``z``) yields exact single-pass
    sagittal equivariance: ``z(P_goal g) = S_z z(g)`` with zero 2x forward overhead.
    """

    def __init__(
        self,
        goal_dim: int,
        hidden_dims: Sequence[int],
        enc_dim: int,
        *,
        emb_norm_type: str = "rms",
        norm_type: str = "ln",
        act: str = "silu",
    ):
        super().__init__()
        self.goal_dim = int(goal_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.enc_dim = int(enc_dim)
        self.emb_norm_type = str(emb_norm_type)
        self.norm_type = str(norm_type)
        self.act = str(act)

        self.in_norm = make_unit_norm(self.goal_dim, norm_type=self.emb_norm_type)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        d_prev = self.goal_dim
        for h_d in self.hidden_dims:
            self.layers.append(UnitLinear(d_prev, h_d))
            self.norms.append(make_unit_norm(h_d, norm_type=self.norm_type))
            d_prev = h_d
        self.out_w = UnitLinear(d_prev, self.enc_dim)
        self.out_bias = nn.Parameter(torch.zeros(self.enc_dim))

    def forward(self, x_goal: torch.Tensor, training: bool = True) -> torch.Tensor:
        h = self.in_norm(x_goal, training=training)
        for lin, norm in zip(self.layers, self.norms, strict=True):
            h = apply_activation(norm(lin(h), training=training), self.act)
        z_pre = self.out_w(h) + self.out_bias.to(h.dtype)
        return torch.tanh(z_pre.float()).to(h.dtype)


class PyramidLayer(nn.Module):
    """Feedforward pyramid decoder layer: UnitLinear -> UnitNorm -> Activation."""

    def __init__(self, input_dim: int, output_dim: int, norm_type: str = "ln", act: str = "silu"):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.act = str(act)
        self.w = UnitLinear(self.input_dim, self.output_dim)
        self.norm = make_unit_norm(self.output_dim, norm_type=norm_type)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        return apply_activation(self.norm(self.w(x), training=training), self.act)


class FlashSACActor(nn.Module):
    """Faithful UniLab 1.8.0 FlashSAC Actor with optional GoalBottleneck & Pyramid/Wide Trunk.

    Backwards compatible: when ``goal_enc_dim == 0`` and ``hidden_dims is None``, parameter
    layout and ``state_dict`` keys are 100% identical to original ``FlashSACActor``.
    """

    zeta_cdf: torch.Tensor

    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        action_dim: int,
        *,
        norm_type: str = "bn",
        emb_norm_type: str | None = None,
        act: str = "relu",
        noise_zeta_mu: float = 2.0,
        noise_zeta_max: int = 16,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
        mean_scale: float = 0.25,
        std_bias_init: float = 0.4,
        goal_dim: int = 0,
        goal_enc_dim: int = 0,
        goal_enc_hidden: int | Sequence[int] | str = 256,
        goal_skip_dim: int = 0,
        hidden_dims: Sequence[int] | str | None = None,
        action_head_beta: float = 0.0,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.action_dim = int(action_dim)
        self.norm_type = norm_type
        self.emb_norm_type = norm_type if emb_norm_type is None else str(emb_norm_type)
        self.act = act
        self.action_head_beta = float(action_head_beta)
        if not (0.0 <= self.action_head_beta <= 1.0):
            raise ValueError(f"action_head_beta must be in [0, 1], got {self.action_head_beta}")

        # Build submodules directly on target `device` so nn.init.orthogonal_ runs on GPU (~5x faster startup!)
        _target_dev = torch.device(device)
        with torch.device(_target_dev):
            # Optional Goal-Encoder Bottleneck: splits aobs = [proprio_part, goal_part]
            # Optional direct goal skip (`goal_skip_dim > 0`): feeds leading goal frames directly alongside z!
            self.goal_enc_dim = int(goal_enc_dim)
            if self.goal_enc_dim > 0:
                self.goal_dim = int(goal_dim)
                assert 0 < self.goal_dim < self.input_dim, (
                    f"goal_dim={self.goal_dim} must satisfy 0 < goal_dim < input_dim ({self.input_dim}) "
                    f"when goal_enc_dim={self.goal_enc_dim}"
                )
                self.prop_dim = self.input_dim - self.goal_dim
                self.goal_skip_dim = int(goal_skip_dim)
                assert 0 <= self.goal_skip_dim <= self.goal_dim, (
                    f"goal_skip_dim={self.goal_skip_dim} must be in [0, goal_dim={self.goal_dim}]"
                )
                self.direct_dim = self.prop_dim + self.goal_skip_dim
                self.goal_enc_hidden = _normalize_int_tuple(goal_enc_hidden)
                self.goal_enc: GoalBottleneckEncoder | None = GoalBottleneckEncoder(
                    goal_dim=self.goal_dim,
                    hidden_dims=self.goal_enc_hidden,
                    enc_dim=self.goal_enc_dim,
                    emb_norm_type=self.emb_norm_type,
                    norm_type=norm_type,
                    act=act,
                )
                self.trunk_in_dim = self.direct_dim + self.goal_enc_dim
            else:
                self.goal_dim = 0
                self.goal_skip_dim = 0
                self.goal_enc_hidden = ()
                self.prop_dim = self.input_dim
                self.direct_dim = self.input_dim
                self.goal_enc = None
                self.trunk_in_dim = self.input_dim

            # Trunk: classic SimBa ResNet OR Asymmetric Pyramid MLP (e.g. [2048, 1024, 512, 256])
            hd_tuple = _normalize_int_tuple(hidden_dims) if hidden_dims is not None else ()
            if hd_tuple:
                self.is_pyramid = True
                self.hidden_dims: tuple[int, ...] | None = hd_tuple
                self.hidden_dim = int(hd_tuple[0])
                self.out_hidden_dim = int(hd_tuple[-1])
                self.embedder = FlashSACEmbedder(self.trunk_in_dim, self.hidden_dim, norm_type=self.emb_norm_type)
                self.emb_act_norm: nn.Module | None = make_unit_norm(self.hidden_dim, norm_type=norm_type)
                self.encoder = nn.ModuleList([])
                self.pyramid: nn.ModuleList | None = nn.ModuleList(
                    [
                        PyramidLayer(hd_tuple[i], hd_tuple[i + 1], norm_type=norm_type, act=act)
                        for i in range(len(hd_tuple) - 1)
                    ]
                )
            else:
                self.is_pyramid = False
                self.hidden_dims = None
                self.hidden_dim = int(hidden_dim)
                self.out_hidden_dim = int(hidden_dim)
                self.embedder = FlashSACEmbedder(self.trunk_in_dim, self.hidden_dim, norm_type=self.emb_norm_type)
                self.emb_act_norm = None
                self.encoder = nn.ModuleList(
                    [FlashSACBlock(self.hidden_dim, norm_type=norm_type, act=act) for _ in range(num_blocks)]
                )
                self.pyramid = None

            self.post_norm = UnitRMSNorm(self.out_hidden_dim)
            self.predictor = NormalTanhPolicy(
                hidden_dim=self.out_hidden_dim,
                action_dim=action_dim,
                log_std_min=log_std_min,
                log_std_max=log_std_max,
                mean_scale=mean_scale,
                std_bias_init=std_bias_init,
            )

            self.noise_zeta_mu = float(noise_zeta_mu)
            self.noise_zeta_max = int(noise_zeta_max)
            ns = torch.arange(1, self.noise_zeta_max + 1, dtype=torch.float32)
            pmf = ns.pow(-self.noise_zeta_mu)
            self.register_buffer("zeta_cdf", torch.cumsum(pmf / pmf.sum(), dim=0))
        self._renormalizer: RowRenormalizer | None = None

        self.to(device)
        self.rebuild_renormalizer()
        self.normalize_parameters()

    def arch_config(self) -> dict[str, Any]:
        """Return self-describing architecture metadata for checkpoint ``cfg`` / export."""
        return {
            "norm_type": self.norm_type,
            "emb_norm_type": self.emb_norm_type,
            "actor_act": self.act,
            "actor_input_dim": self.input_dim,
            "actor_num_blocks": len(self.encoder),
            "actor_hidden": self.hidden_dim,
            "actor_hidden_dims": list(self.hidden_dims) if self.hidden_dims is not None else None,
            "goal_dim": self.goal_dim,
            "goal_enc_dim": self.goal_enc_dim,
            "goal_enc_hidden": list(self.goal_enc_hidden),
            "goal_skip_dim": self.goal_skip_dim,
            "actor_mean_scale": float(self.predictor.mean_scale),
            "log_std_min": float(self.predictor.log_std_min),
            "log_std_max": float(self.predictor.log_std_max),
            "action_head_beta": float(self.action_head_beta),
            "noise_zeta_mu": self.noise_zeta_mu,
            "noise_zeta_max": self.noise_zeta_max,
        }

    @classmethod
    def from_checkpoint(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        *,
        cfg: Mapping[str, Any] | None = None,
        cargs: Mapping[str, Any] | None = None,
        device: str | torch.device = "cpu",
    ) -> "FlashSACActor":
        """Reconstruct and load any FlashSACActor (SimBa, Wide, GoalBottleneck, Pyramid) from state_dict."""
        cfg_m = cfg or {}
        args_m = cargs or {}

        trunk_in_dim = int(state_dict["embedder.w.w.weight"].shape[1])
        d0 = int(state_dict["embedder.w.w.weight"].shape[0])
        action_dim = int(state_dict["predictor.mean_bias"].shape[0])

        # Auto-infer GoalBottleneckEncoder directly from state_dict keys
        if "goal_enc.in_norm.weight" in state_dict:
            goal_dim = int(state_dict["goal_enc.in_norm.weight"].shape[0])
            goal_enc_dim = int(state_dict["goal_enc.out_bias"].shape[0])
            ge_ids = sorted(
                {
                    int(k.split(".")[2])
                    for k in state_dict.keys()
                    if k.startswith("goal_enc.layers.") and k.split(".")[2].isdigit()
                }
            )
            goal_enc_hidden: tuple[int, ...] = tuple(
                int(state_dict[f"goal_enc.layers.{i}.w.weight"].shape[0]) for i in ge_ids
            )
            goal_skip_dim = int(cfg_m.get("goal_skip_dim", 0))
            input_dim = trunk_in_dim - goal_enc_dim - goal_skip_dim + goal_dim
        else:
            goal_dim = 0
            goal_enc_dim = 0
            goal_enc_hidden = ()
            goal_skip_dim = 0
            input_dim = trunk_in_dim

        # Auto-infer Pyramid vs SimBa trunk directly from state_dict keys
        if "emb_act_norm.weight" in state_dict:
            pyr_ids = sorted(
                {
                    int(k.split(".")[1])
                    for k in state_dict.keys()
                    if k.startswith("pyramid.") and k.split(".")[1].isdigit()
                }
            )
            hidden_dims: tuple[int, ...] | None = (d0,) + tuple(
                int(state_dict[f"pyramid.{i}.w.w.weight"].shape[0]) for i in pyr_ids
            )
            num_blocks = 0
        else:
            hidden_dims = None
            block_ids = {
                int(k.split(".")[1])
                for k in state_dict.keys()
                if k.startswith("encoder.") and k.split(".")[1].isdigit()
            }
            num_blocks = (max(block_ids) + 1) if block_ids else int(
                cfg_m.get("actor_num_blocks", args_m.get("actor_blocks", 2))
            )

        norm_type = str(cfg_m.get("norm_type", "ln"))
        emb_norm = "rms" if "embedder.norm.bias" not in state_dict else norm_type
        algo = str(cfg_m.get("algo", "symsapo"))
        act_fn = str(cfg_m.get("actor_act", "auto"))
        if act_fn == "auto":
            act_fn = "silu" if algo in ("gsac", "symsapo", "sapo") else "relu"

        actor = cls(
            num_blocks=num_blocks,
            input_dim=input_dim,
            hidden_dim=d0,
            action_dim=action_dim,
            norm_type=norm_type,
            emb_norm_type=emb_norm,
            act=act_fn,
            noise_zeta_mu=float(cfg_m.get("noise_zeta_mu", 2.0)),
            noise_zeta_max=int(cfg_m.get("noise_zeta_max", 16)),
            log_std_min=float(cfg_m.get("log_std_min", args_m.get("log_std_min", -5.0))),
            log_std_max=float(cfg_m.get("log_std_max", args_m.get("log_std_max", 0.5))),
            mean_scale=float(cfg_m.get("actor_mean_scale", args_m.get("actor_mean_scale", 0.25))),
            goal_dim=goal_dim,
            goal_enc_dim=goal_enc_dim,
            goal_enc_hidden=goal_enc_hidden,
            goal_skip_dim=goal_skip_dim,
            hidden_dims=hidden_dims,
            action_head_beta=float(cfg_m.get("action_head_beta", args_m.get("action_head_beta", 0.0))),
            device=device,
        ).to(device)
        actor.load_state_dict(state_dict, strict=True)
        return actor

    def rebuild_renormalizer(self) -> None:
        self._renormalizer = RowRenormalizer(self)

    def normalize_parameters(self) -> None:
        if self._renormalizer is not None:
            self._renormalizer()
            return
        with torch.no_grad():
            for child in self.modules():
                if child is self:
                    continue
                fn = getattr(child, "normalize_parameters", None)
                if callable(fn):
                    fn()

    def _encode_trunk(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        if self.goal_enc is not None:
            x_direct = observations[..., : self.direct_dim]
            x_goal = observations[..., self.prop_dim :]
            z = self.goal_enc(x_goal, training=training)
            x = torch.cat((x_direct, z), dim=-1)
        else:
            x = observations
        x = self.embedder(x, training=training)
        if self.is_pyramid:
            assert self.emb_act_norm is not None and self.pyramid is not None
            x = apply_activation(self.emb_act_norm(x, training=training), self.act)
            for layer in self.pyramid:
                x = layer(x, training=training)
        else:
            for block in self.encoder:
                x = block(x, training=training)
        return cast(torch.Tensor, x)

    def _encode(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        return cast(torch.Tensor, self.post_norm(self._encode_trunk(observations, training)))

    def get_mean_and_std(
        self, observations: torch.Tensor, training: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self._encode(observations, training=training)
        return self.predictor.get_mean_and_std(encoded)

    def _apply_head_squash(
        self, raw: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Apply exact odd policy head squash `f_beta(u) = (1 - beta) * tanh(u) + beta * u`."""
        b = self.action_head_beta
        if b == 0.0:
            if out is None:
                return torch.tanh(raw)
            if raw.dtype == out.dtype:
                torch.tanh(raw, out=out)
            else:
                out.copy_(torch.tanh(raw).to(out.dtype))
            return out
        if b == 1.0:
            if out is None:
                return raw
            out.copy_(raw if raw.dtype == out.dtype else raw.to(out.dtype))
            return out
        rf = raw.float()
        res = (1.0 - b) * torch.tanh(rf) + b * rf
        if out is None:
            return res.to(raw.dtype)
        out.copy_(res if res.dtype == out.dtype else res.to(out.dtype))
        return out

    def _sample_from_encoded(
        self, encoded: torch.Tensor, eps: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.action_head_beta == 0.0:
            if eps is None:
                return self.predictor(encoded)
            return self.predictor.sample_with_eps(encoded, eps)
        mean, log_std = self.predictor.get_mean_and_log_std(encoded)
        mean_f = mean.float()
        log_std_f = log_std.float()
        std_f = torch.exp(log_std_f)
        eps_f = torch.randn_like(mean_f, dtype=torch.float32) if eps is None else eps.float()
        raw_action = mean_f + std_f * eps_f
        action, ldj = _hybrid_squash_fwd(raw_action, self.action_head_beta)
        log_prob = (
            -0.5 * (eps_f * eps_f + math.log(2.0 * math.pi))
            - log_std_f
            - ldj
        ).sum(dim=-1)
        info = {"log_prob": log_prob, "mean": mean_f, "std": std_f}
        if eps is not None:
            info["raw_action"] = raw_action
        return action, info

    def sample_with_eps(
        self,
        observations: torch.Tensor,
        eps: torch.Tensor,
        *,
        training: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Deterministic reparameterized sampling given fixed ``eps`` (for Sobolev targets)."""
        encoded = self._encode(observations, training=training)
        return self._sample_from_encoded(encoded, eps)

    def forward(
        self, observations: torch.Tensor, training: bool = True
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        encoded = self._encode(observations, training=training)
        return self._sample_from_encoded(encoded)

    @torch.no_grad()
    def explore_in_place(
        self,
        obs: torch.Tensor,
        out_action: torch.Tensor,
        dones: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """In-place inference/evaluation action readout into ``out_action``."""
        del dones
        if use_amp and obs.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                mean, std = self.get_mean_and_std(obs, training=False)
        else:
            mean, std = self.get_mean_and_std(obs, training=False)

        if deterministic:
            mean_out = mean if mean.dtype == out_action.dtype else mean.to(out_action.dtype)
            self._apply_head_squash(mean_out, out=out_action)
            return out_action

        pre_action = mean.float() + std.float() * torch.randn_like(mean, dtype=torch.float32)
        self._apply_head_squash(pre_action, out=out_action)
        return out_action


class FlashSACDoubleCritic(nn.Module):
    """Distributional double critic (HL-Gauss / C51)."""

    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        *,
        num_bins: int = 101,
        min_v: float = -5.0,
        max_v: float = 5.0,
        num_qs: int = 2,
        norm_type: str = "ln",
        emb_norm_type: str | None = None,
        act: str = "silu",
        critic_type: str = "c51",
        critic_dist: str = "hlg",
        zero_init_head: bool = False,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.num_qs = int(num_qs)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.norm_type = norm_type
        self.emb_norm_type = norm_type if emb_norm_type is None else str(emb_norm_type)
        self.act = act
        self.critic_dist = str(critic_dist)
        if str(critic_type) != "c51":
            raise ValueError(f"Unsupported critic_type {critic_type!r}; expected 'c51'")
        self.critic_type = "c51"
        self.zero_init_head = bool(zero_init_head)

        _target_dev = torch.device(device)
        with torch.device(_target_dev):
            self.embedder = EnsembleEmbedder(num_qs, input_dim, hidden_dim, norm_type=self.emb_norm_type)
            self.encoder = nn.ModuleList(
                [
                    EnsembleBlock(num_qs, hidden_dim, norm_type=norm_type, act=act)
                    for _ in range(num_blocks)
                ]
            )
            self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim)
            self.predictor: nn.Module = EnsembleCategoricalValue(
                num_ensemble=num_qs,
                hidden_dim=hidden_dim,
                num_bins=num_bins,
                min_v=min_v,
                max_v=max_v,
                dist_type=self.critic_dist,
                zero_init=self.zero_init_head,
            )

        self._renormalizer: RowRenormalizer | None = None
        self.to(device)
        self.rebuild_renormalizer()
        self.normalize_parameters()

    def rebuild_renormalizer(self) -> None:
        self._renormalizer = RowRenormalizer(self)

    def normalize_parameters(self) -> None:
        if self._renormalizer is not None:
            self._renormalizer()
            return
        with torch.no_grad():
            for child in self.modules():
                if child is self:
                    continue
                fn = getattr(child, "normalize_parameters", None)
                if callable(fn):
                    fn()

    def _encode_trunk_ens(self, x_ens: torch.Tensor, training: bool) -> torch.Tensor:
        x = self.embedder(x_ens, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return cast(torch.Tensor, x)

    def _encode_trunk(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> torch.Tensor:
        x = torch.cat((observations, actions), dim=-1)
        x_ens = x.unsqueeze(0).expand(self.num_qs, -1, -1)
        return self._encode_trunk_ens(x_ens, training=training)

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.post_norm(self._encode_trunk(observations, actions, training=training))
        return cast(tuple[torch.Tensor, dict[str, torch.Tensor]], self.predictor(x))

    def forward_values(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        *,
        training: bool = False,
    ) -> torch.Tensor:
        """Compute expected Q values ``[E, B]``."""
        x = self.post_norm(self._encode_trunk(observations, actions, training=training))
        return cast(torch.Tensor, cast(Any, self.predictor).forward_values(x))


# ---------------------------------------------------------------------------
# Quaternion & G1 Tracking Task Helpers
# ---------------------------------------------------------------------------


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _axis_angle_to_quat_wxyz(vec: torch.Tensor) -> torch.Tensor:
    ang = torch.linalg.norm(vec, dim=-1, keepdim=True)
    axis = vec / (ang + 1e-9)
    half = 0.5 * ang
    return torch.cat((torch.cos(half), axis * torch.sin(half)), dim=-1)


def _extract_mjlab_g1_constants(baked_path: Path | None = None) -> dict[str, np.ndarray]:
    """Load Unitree G1 joint/actuator/body constants from the baked binary model."""
    from mimicduo.data.motion import G1RobotConst

    bp = Path(baked_path) if baked_path is not None else DEFAULT_BAKED_NABLA
    rc = G1RobotConst(device="cpu", model_path=bp)
    return {
        "q0": rc.q0.numpy().astype(np.float32),
        "action_scale": rc.action_scale.numpy().astype(np.float32),
        "ctrl_lo": rc.ctrl_lo.numpy().astype(np.float32),
        "ctrl_hi": rc.ctrl_hi.numpy().astype(np.float32),
        "soft_lo": rc.soft_lo.numpy().astype(np.float32),
        "soft_hi": rc.soft_hi.numpy().astype(np.float32),
        "bm_link_ids": np.array([2, 4, 6, 8, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31], dtype=np.int64),
        "torso_link_id": np.array(17, dtype=np.int64),
    }


class G1TrackingTask:
    """BONES-SEED G1 Tracking Task configuration, reference motion wrapper, and reset sampler."""

    def __init__(
        self,
        *,
        device: str | torch.device = "cuda:0",
        clips: list[str] | None = None,
        bones_pt: str | Path | None = None,
        goal_steps: int = 4,
        goal_offsets: Sequence[int] | str | None = None,
        residual_action: bool = True,
        action_range: float = 2.0,
        action_rate_space: str = "setpoint",
        smooth_reset_action_rate: bool = True,
        term_height: float = 0.25,
        term_tilt: float = 0.8,
        term_penalty: tuple[float, float, float] | None = (2.0, 0.08, 0.10),
        max_episode_steps: int = 500,
        actor_obs_mode: str = "full",
        obs_hist: int = 1,
        use_mberr: bool = False,
        ori_mode: str = "full6d",
        baked_path: str | Path | None = None,
        anchor_pelvis: bool = False,
        obs_ori_hist: bool = False,
        goal_rel_pos_full6d: bool = False,
        use_pi_body: bool = False,
        async_ref_h2d: bool = False,
    ):
        del clips
        self.device = torch.device(device)
        parsed_go: tuple[int, ...] | None = None
        if goal_offsets is not None:
            if isinstance(goal_offsets, str):
                toks = [t.strip() for t in goal_offsets.split(",") if t.strip()]
                parsed_go = tuple(int(t) for t in toks) if toks else None
            else:
                parsed_go = tuple(int(x) for x in goal_offsets) or None
            if parsed_go is not None and any(x < 0 for x in parsed_go):
                raise ValueError(f"goal_offsets must be non-negative integers, got {parsed_go}")
        self.goal_offsets: tuple[int, ...] | None = parsed_go
        self.goal_steps = int(len(parsed_go)) if parsed_go is not None else int(goal_steps)
        self.has_sparse_goal_offsets: bool = (
            parsed_go is not None and parsed_go != tuple(range(self.goal_steps))
        )
        self.obs_hist = max(int(obs_hist), 1)
        self.use_mberr = bool(use_mberr)
        assert ori_mode in ("full6d", "tilt_only"), f"unknown ori_mode={ori_mode}"
        self.ori_mode = str(ori_mode)
        self.residual_action = bool(residual_action)
        self.action_range = float(action_range)
        self.action_rate_space = str(action_rate_space)
        self.smooth_reset_action_rate = bool(smooth_reset_action_rate)
        self.term_height = float(term_height)
        self.term_tilt = float(term_tilt)
        self.term_penalty = term_penalty
        self.max_episode_steps = int(max_episode_steps)
        assert actor_obs_mode in ("full", "deployable"), f"unknown actor_obs_mode={actor_obs_mode}"
        self.actor_obs_mode = str(actor_obs_mode)
        self.anchor_pelvis = bool(anchor_pelvis)
        self.obs_ori_hist = bool(obs_ori_hist)
        self.goal_rel_pos_full6d = bool(goal_rel_pos_full6d)
        self.use_pi_body = bool(use_pi_body)
        self.pi_body_dim = 224 if self.use_pi_body else 0
        self.hist_frame_dim = (PROPRIO_DIM + ANCHOR_ORI_DIM) if self.obs_ori_hist else PROPRIO_DIM
        self.actor_goal_frame_dim = GOAL_FRAME_DIM_73 if self.goal_rel_pos_full6d else GOAL_FRAME_DIM

        bp_opt = Path(baked_path) if baked_path is not None else None
        consts = _extract_mjlab_g1_constants(baked_path=bp_opt)

        self.nu = 29
        self.action_dim = 29
        self.q0 = torch.as_tensor(consts["q0"], device=self.device, dtype=torch.float32)
        self.action_scale = torch.as_tensor(
            consts["action_scale"], device=self.device, dtype=torch.float32
        )
        self.ctrl_lo = torch.as_tensor(consts["ctrl_lo"], device=self.device, dtype=torch.float32)
        self.ctrl_hi = torch.as_tensor(consts["ctrl_hi"], device=self.device, dtype=torch.float32)
        self.soft_lo = torch.as_tensor(consts["soft_lo"], device=self.device, dtype=torch.float32)
        self.soft_hi = torch.as_tensor(consts["soft_hi"], device=self.device, dtype=torch.float32)
        self.bm_link_ids = torch.as_tensor(
            consts["bm_link_ids"], device=self.device, dtype=torch.long
        )
        self.torso_link_id = int(consts["torso_link_id"])
        self.anchor_k = 0 if self.anchor_pelvis else ANCHOR_K
        self.anchor_link_id = int(consts["bm_link_ids"][0]) if self.anchor_pelvis else self.torso_link_id

        if bones_pt is None:
            raise ValueError("G1TrackingTask requires bones_pt (compact BONES-SEED .pt or bones_mmap_v1 directory).")
        from mimicduo.data.bones_motion import BonesMotionLibGPU

        self.bones_lib: Any = BonesMotionLibGPU(
            bones_pt, device=self.device, q0_np=consts["q0"], async_ref_h2d=bool(async_ref_h2d)
        )
        self.is_bones = True
        self.clip_names: list[str] = self.bones_lib.names
        self.starts_np = self.bones_lib.starts_np
        self.lengths_np = self.bones_lib.lengths_np
        self.n_frames = int(self.bones_lib.n_frames)
        self.n_clips = int(self.bones_lib.n_clips)
        self.ref_last_i32 = self.bones_lib.last_i32
        self.ref_last = self.bones_lib.last_i32  # int32 alias (saves 379 MB vs int64!)
        self.ref_qpos = None
        self.ref_qpos_xyzw = None
        self.ref_qvel = None
        self.ref_body_pos = None
        self.ref_body_quat = None
        self.ref_body_lin = None
        self.ref_body_ang = None
        self.valid_frames = None
        self.ref_grav_z = None
        self.goal_feat = self.bones_lib.ref  # [F, 71] fp16/fp32 dispatched by shape[-1]==71!
        self._goal_offsets = (
            torch.tensor(self.goal_offsets, device=self.device, dtype=torch.long)
            if self.goal_offsets is not None
            else torch.arange(self.goal_steps, device=self.device, dtype=torch.long)
        )
        self.goal_offsets_i32 = self._goal_offsets.to(torch.int32).contiguous()

        # Proprio noise limits (Table A.1)
        self._proprio_noise_lim = torch.cat(
            [
                torch.full((self.nu,), NOISE_LIM["joint_pos"], device=self.device),
                torch.full(
                    (self.nu,), NOISE_LIM["joint_vel"] * OBS_SCALE["joint_vel"], device=self.device
                ),
                torch.full((3,), NOISE_LIM["ang_vel"] * OBS_SCALE["ang_vel"], device=self.device),
                torch.full((3,), NOISE_LIM["gravity"], device=self.device),
                torch.zeros((self.nu,), device=self.device),
            ]
        )
        self._reset_pos_lim = torch.tensor([0.05, 0.05, 0.01], device=self.device)
        self._reset_rpy_lim = torch.tensor([0.1, 0.1, 0.2], device=self.device)
        self._reset_vel_lim = torch.tensor([0.5, 0.5, 0.2, 0.52, 0.52, 0.78], device=self.device)
        self._dr_com_lim = torch.tensor([0.025, 0.05, 0.05], device=self.device)

        self._anchor_noise_lim = torch.tensor(
            [0.02, 0.02, 0.02, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05], device=self.device
        )
        self._root_err_noise_lim = torch.tensor([0.01, 0.10, 0.10, 0.10], device=self.device)
        self.goal_ref_dim = self.goal_steps * GOAL_FRAME_DIM
        self.actor_goal_ref_dim = self.goal_steps * self.actor_goal_frame_dim
        self.mberr_dim = 239 if self.use_mberr else 0
        # Full Markovian actor obs:
        #   proprio_hist(H*hist_frame_dim) + anchor_rel(9) + root_err(4) + g_ref
        # Strictly deployable actor obs (matching Original NablaMimic, NO anchor_pos / root_err):
        #   legacy:       proprio_hist(H*93) + anchor_ori(6) + g_ref
        #   obs_ori_hist: proprio_ori_hist(H*99) + g_ref (exact XMimic v4 parity!)
        if self.actor_obs_mode == "deployable":
            if self.obs_ori_hist:
                self.actor_obs_dim = self.obs_hist * self.hist_frame_dim + self.pi_body_dim + self.actor_goal_ref_dim
            else:
                self.actor_obs_dim = self.obs_hist * PROPRIO_DIM + 6 + self.pi_body_dim + self.actor_goal_ref_dim
        else:
            self.actor_obs_dim = (
                self.obs_hist * self.hist_frame_dim + ANCHOR_DIM + ROOT_ERR_DIM + self.pi_body_dim + self.actor_goal_ref_dim
            )
        self.critic_obs_dim = (
            PROPRIO_DIM + ANCHOR_DIM + ROOT_ERR_DIM + self.mberr_dim + self.goal_ref_dim + XI_DIM
        )
        self.max_reward = MAX_REWARD

        # Optional mimicduo.engine.task_ops hook (kept clean if unavailable)
        self._task_ops = None
        try:
            import mimicduo.engine.task_ops as task_ops  # type: ignore

            self._task_ops = task_ops
        except Exception:
            self._task_ops = None

    def goal_ref_into(self, frame: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Gather future reference goal features ``[W, goal_steps * 68]`` directly into ``out`` (FP32 or BF16)."""
        if self.has_sparse_goal_offsets:
            from mimicduo.nn.fast_kernels import fill_sparse_goal_inplace

            fill_sparse_goal_inplace(
                frame,
                self.ref_last_i32,
                self.goal_feat,
                self.goal_offsets_i32,
                aobs_buf=out,
                a_gref_off=0,
                q0=self.q0,
            )
            return out
        if out.dtype == torch.bfloat16:
            self.bones_lib.materialize(frame, goal_steps=self.goal_steps, out_goal_bf16=out)
        else:
            self.bones_lib.materialize(frame, goal_steps=self.goal_steps, out_goal_f32=out)
        return out

    def actor_goal_ref_into(
        self, frame: torch.Tensor, out: torch.Tensor, *, out_gref_off: int = 0
    ) -> torch.Tensor:
        """Gather actor future goal features ``[W, goal_steps * 68]`` into ``out``."""
        if out_gref_off == 0 and int(out.shape[1]) == self.goal_ref_dim:
            return self.goal_ref_into(frame, out)
        if self.has_sparse_goal_offsets:
            from mimicduo.nn.fast_kernels import fill_sparse_goal_inplace

            fill_sparse_goal_inplace(
                frame,
                self.ref_last_i32,
                self.goal_feat,
                self.goal_offsets_i32,
                aobs_buf=out,
                a_gref_off=out_gref_off,
                q0=self.q0,
            )
            return out
        dst = out[:, out_gref_off : out_gref_off + self.goal_ref_dim]
        dst.copy_(self.goal_ref(frame.long()).to(out.dtype))
        return out

    def goal_ref(self, frame: torch.Tensor) -> torch.Tensor:
        """Reference future goal features ``[W, goal_steps * 68]``."""
        if self.has_sparse_goal_offsets:
            out = torch.empty((frame.shape[0], self.goal_ref_dim), dtype=torch.float32, device=self.device)
            return self.goal_ref_into(frame, out)
        return self.bones_lib.goal_ref(frame, goal_steps=self.goal_steps)

    @torch.no_grad()
    def sample_reset_states(
        self,
        frames: torch.Tensor,
        *,
        dr: bool = True,
        reset_noise: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Generate MotrixGrad reset states (q in xyzw) for a batch of reference ``frames``."""
        w = int(frames.shape[0])
        dev = self.device
        q_xyzw, v, _ = self.bones_lib.decode_qpos_qvel(frames, need_qvel=True)
        assert v is not None
        if reset_noise:
            u_pos = (torch.rand((w, 3), device=dev) * 2.0 - 1.0) * self._reset_pos_lim
            q_xyzw[:, :3].add_(u_pos)
            u_rpy = (torch.rand((w, 3), device=dev) * 2.0 - 1.0) * self._reset_rpy_lim
            dq = _axis_angle_to_quat_wxyz(u_rpy)
            q_w = torch.stack((q_xyzw[:, 6], q_xyzw[:, 3], q_xyzw[:, 4], q_xyzw[:, 5]), dim=-1)
            q_w = quat_mul_wxyz(dq, q_w)
            q_xyzw[:, 3] = q_w[:, 1]
            q_xyzw[:, 4] = q_w[:, 2]
            q_xyzw[:, 5] = q_w[:, 3]
            q_xyzw[:, 6] = q_w[:, 0]
            u_vel = (torch.rand((w, 6), device=dev) * 2.0 - 1.0) * self._reset_vel_lim
            v[:, :6].add_(u_vel)
            u_j = (torch.rand((w, self.nu), device=dev) * 2.0 - 1.0) * 0.1
            q_xyzw[:, 7:] = torch.clamp(
                q_xyzw[:, 7:] + u_j, self.soft_lo.unsqueeze(0), self.soft_hi.unsqueeze(0)
            )

        if dr:
            friction = 0.3 + 0.9 * torch.rand((w,), device=dev)
            enc_bias = (torch.rand((w, self.nu), device=dev) * 2.0 - 1.0) * 0.01
            com = (torch.rand((w, 3), device=dev) * 2.0 - 1.0) * self._dr_com_lim
        else:
            friction = torch.ones((w,), device=dev)
            enc_bias = torch.zeros((w, self.nu), device=dev)
            com = torch.zeros((w, 3), device=dev)

        return {
            "q": q_xyzw,
            "v": v,
            "prev_a": torch.zeros((w, self.nu), device=dev),
            "frame": frames.to(device=dev, dtype=torch.long),
            "ep": torch.zeros((w,), device=dev, dtype=torch.long),
            "is_fresh": torch.full(
                (w,),
                not (self.smooth_reset_action_rate and (dr or reset_noise)),
                device=dev,
                dtype=torch.bool,
            ),
            "friction": friction,
            "enc_bias": enc_bias,
            "com": com,
        }
