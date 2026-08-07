"""Joint continuous (3D) + discrete (graph) diffusion, with a multi-step BPTT rollout.

Three variables are diffused jointly:

* **positions** ``[B, N, 3]`` -- Gaussian DDPM in a zero centre-of-mass subspace, so the
  process is translation invariant and the denoiser only ever sees relative geometry.
* **atom types / formal charges** ``[B, N]`` -- discrete D3PM diffusion whose limit
  distribution is the *dataset marginal* rather than uniform noise.
* **bond types** ``[B, N, N]`` -- the same discrete process, applied symmetrically.

The discrete transition kernel is the marginal family ``Q_t = a_t I + (1 - a_t) 1 m^T``.
That family is closed under composition (``Q_bar_t = ab_t I + (1 - ab_t) 1 m^T``), which
means the posterior stays closed-form for *strided* jumps ``t -> s`` and never requires
materialising a ``K x K`` matrix per step. See :func:`marginal_posterior`.

The training entry point is :meth:`MolecularDiffusion.training_losses`, which implements
the rollout described in the project brief: unroll ``n`` reverse steps keeping the graph
live, then take a single backward pass through the whole chain.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from chem import ChemVocab, isolated_atom_penalty, valency_penalty

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# State containers
# --------------------------------------------------------------------------------------


@dataclass
class MolState:
    """A (possibly noisy, possibly soft) molecule.

    During a rollout the categorical variables are carried as *distributions* rather than
    indices. That is what keeps the unrolled reverse trajectory differentiable: a hard
    ``argmax`` would sever the chain and defeat the whole point of the BPTT objective.
    """

    pos: torch.Tensor            # [B, N, 3]
    atom_probs: torch.Tensor     # [B, N, Ka]
    charge_probs: torch.Tensor   # [B, N, Kc]
    bond_probs: torch.Tensor     # [B, N, N, Kb]
    node_mask: torch.Tensor      # [B, N] bool

    def detach(self) -> "MolState":
        return MolState(
            pos=self.pos.detach(),
            atom_probs=self.atom_probs.detach(),
            charge_probs=self.charge_probs.detach(),
            bond_probs=self.bond_probs.detach(),
            node_mask=self.node_mask,
        )

    def masked(self) -> "MolState":
        """Zero out padded atoms / pairs and re-centre positions on the real atoms."""
        node = self.node_mask.unsqueeze(-1)
        pair = (self.node_mask.unsqueeze(1) & self.node_mask.unsqueeze(2)).unsqueeze(-1)
        return MolState(
            pos=remove_mean(self.pos, self.node_mask),
            atom_probs=self.atom_probs * node,
            charge_probs=self.charge_probs * node,
            bond_probs=self.bond_probs * pair,
            node_mask=self.node_mask,
        )

    def hard_indices(self) -> Dict[str, torch.Tensor]:
        """Collapse the distributions to argmax indices (inference / metrics only)."""
        bonds = self.bond_probs.argmax(-1)
        bonds = symmetrize_index_matrix(bonds)
        return {
            "atom_types": self.atom_probs.argmax(-1),
            "charges": self.charge_probs.argmax(-1),
            "bond_types": bonds,
            "pos": self.pos,
            "node_mask": self.node_mask,
        }


@dataclass
class ModelOutput:
    """Raw denoiser predictions for one reverse step."""

    atom_logits: torch.Tensor    # [B, N, Ka]
    charge_logits: torch.Tensor  # [B, N, Kc]
    bond_logits: torch.Tensor    # [B, N, N, Kb]
    eps_pos: torch.Tensor        # [B, N, 3]


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------


def remove_mean(x: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """Project ``[B, N, 3]`` onto the zero-CoM subspace of the real atoms."""
    mask = node_mask.unsqueeze(-1).to(x.dtype)
    counts = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (x * mask).sum(dim=1, keepdim=True) / counts
    return (x - mean) * mask


def sample_centered_noise(shape: Tuple[int, ...], node_mask: torch.Tensor, device, dtype,
                          generator: Optional[torch.Generator] = None) -> torch.Tensor:
    noise = torch.randn(shape, device=device, dtype=dtype, generator=generator)
    return remove_mean(noise, node_mask)


def symmetrize_index_matrix(matrix: torch.Tensor) -> torch.Tensor:
    """Copy the strict upper triangle onto the lower one and clear the diagonal."""
    n = matrix.shape[-1]
    upper = torch.triu(torch.ones(n, n, device=matrix.device, dtype=torch.bool), diagonal=1)
    out = torch.where(upper.unsqueeze(0), matrix, matrix.transpose(-2, -1))
    diag = torch.eye(n, device=matrix.device, dtype=torch.bool).unsqueeze(0)
    return out.masked_fill(diag, 0)


def symmetrize_pair_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Symmetrize ``[B, N, N, K]`` by mirroring the strict upper triangle."""
    n = tensor.shape[1]
    upper = torch.triu(torch.ones(n, n, device=tensor.device, dtype=torch.bool), diagonal=1)
    upper = upper.view(1, n, n, 1)
    return torch.where(upper, tensor, tensor.transpose(1, 2))


def zero_diagonal(tensor: torch.Tensor, fill_class: int = 0) -> torch.Tensor:
    """Force self-pairs onto the ``no bond`` class of a ``[B, N, N, K]`` distribution."""
    b, n, _, k = tensor.shape
    diag = torch.eye(n, device=tensor.device, dtype=torch.bool).view(1, n, n, 1)
    onehot = F.one_hot(torch.tensor(fill_class, device=tensor.device), k).to(tensor.dtype)
    return torch.where(diag, onehot.view(1, 1, 1, k).expand_as(tensor), tensor)


# --------------------------------------------------------------------------------------
# Noise schedule
# --------------------------------------------------------------------------------------


class NoiseSchedule(nn.Module):
    """Holds ``alpha_bar[0..T]`` with ``alpha_bar[0] == 1`` (clean data)."""

    def __init__(self, num_timesteps: int, schedule: str = "cosine", cosine_s: float = 0.008,
                 linear_start: float = 1e-4, linear_end: float = 0.02, clip_min: float = 1e-5) -> None:
        super().__init__()
        self.num_timesteps = int(num_timesteps)
        steps = torch.arange(self.num_timesteps + 1, dtype=torch.float64)

        if schedule == "cosine":
            f = torch.cos(((steps / self.num_timesteps) + cosine_s) / (1.0 + cosine_s) * math.pi * 0.5) ** 2
            alphas_bar = f / f[0]
        elif schedule == "polynomial":
            # EDM's polynomial_2 schedule: gentler than cosine near t = T.
            alphas_bar = (1.0 - (steps / self.num_timesteps) ** 2) ** 2
            alphas_bar = alphas_bar / alphas_bar[0]
        elif schedule == "linear":
            betas = torch.linspace(linear_start, linear_end, self.num_timesteps, dtype=torch.float64)
            alphas_bar = torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1.0 - betas, dim=0)])
        else:
            raise ValueError(f"Unknown noise schedule {schedule!r}")

        alphas_bar = alphas_bar.clamp(min=clip_min, max=1.0)
        # Enforce strict monotonicity so alpha_t = ab_t / ab_s is always in (0, 1].
        alphas_bar = torch.cummin(alphas_bar, dim=0).values

        self.register_buffer("alphas_bar", alphas_bar.float(), persistent=False)
        self.register_buffer("sqrt_alphas_bar", alphas_bar.sqrt().float(), persistent=False)
        self.register_buffer("sqrt_one_minus_alphas_bar", (1.0 - alphas_bar).sqrt().float(), persistent=False)

    def alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        return self.alphas_bar[t.clamp(0, self.num_timesteps)]

    def sqrt_alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        return self.sqrt_alphas_bar[t.clamp(0, self.num_timesteps)]

    def sqrt_one_minus_alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        return self.sqrt_one_minus_alphas_bar[t.clamp(0, self.num_timesteps)]

    def snr(self, t: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bar(t)
        return ab / (1.0 - ab).clamp_min(1e-8)


# --------------------------------------------------------------------------------------
# Discrete (categorical) diffusion helpers
# --------------------------------------------------------------------------------------


def marginal_q_probs(x0_onehot: torch.Tensor, alpha_bar: torch.Tensor, marginal: torch.Tensor) -> torch.Tensor:
    """``q(x_t | x_0)`` for the marginal kernel: ``ab * onehot(x0) + (1 - ab) * m``."""
    return alpha_bar * x0_onehot + (1.0 - alpha_bar) * marginal


def marginal_posterior(
    xt: torch.Tensor,
    x0_probs: torch.Tensor,
    alpha_ts: torch.Tensor,
    alpha_bar_s: torch.Tensor,
    marginal: torch.Tensor,
) -> torch.Tensor:
    """``p(x_s | x_t) = sum_{x0} q(x_s | x_t, x0) * p_theta(x0 | x_t)`` for a strided jump.

    Because ``Q_{t|s} = a_{t|s} I + (1 - a_{t|s}) 1 m^T`` stays in the marginal family, the
    posterior has a closed form for any ``s < t``, not just ``s = t - 1``:

        left_i      = a_{t|s} * xt_i + (1 - a_{t|s}) * <xt, m>
        right_{c,i} = ab_s * delta_{ci} + (1 - ab_s) * m_i
        q_{c,i}     = left_i * right_{c,i} / sum_i (...)

    Args:
        xt: ``[..., K]`` current state, one-hot or soft.
        x0_probs: ``[..., K]`` predicted clean distribution.
        alpha_ts: ``[..., 1]`` equal to ``ab_t / ab_s``.
        alpha_bar_s: ``[..., 1]``.
        marginal: ``[K]`` limit distribution.

    Returns:
        ``[..., K]`` distribution over the state at time ``s``.
    """
    num_classes = marginal.shape[-1]
    eye = torch.eye(num_classes, device=xt.device, dtype=xt.dtype)

    left = alpha_ts * xt + (1.0 - alpha_ts) * (xt * marginal).sum(-1, keepdim=True)   # [..., K]
    right = alpha_bar_s.unsqueeze(-1) * eye + (1.0 - alpha_bar_s).unsqueeze(-1) * marginal  # [..., K, K]

    unnorm = left.unsqueeze(-2) * right                                 # [..., K_c, K_i]
    unnorm = unnorm / unnorm.sum(-1, keepdim=True).clamp_min(1e-10)
    out = (x0_probs.unsqueeze(-1) * unnorm).sum(-2)                     # [..., K_i]
    return out.clamp_min(0.0)


def sample_categorical(probs: torch.Tensor, mode: str = "hard", tau: float = 1.0) -> torch.Tensor:
    """Draw a (possibly differentiable) one-hot sample from a categorical distribution.

    ``gumbel_st`` gives a hard one-hot on the forward pass but a soft straight-through
    gradient, which is what lets the rollout backpropagate through discrete choices.
    ``soft`` skips sampling entirely (lowest variance, fully differentiable, but the
    trajectory becomes deterministic). ``hard`` is exact sampling with no gradient.
    """
    probs = probs.clamp_min(1e-10)
    if mode == "soft":
        return probs / probs.sum(-1, keepdim=True)
    if mode == "gumbel_st":
        return F.gumbel_softmax(torch.log(probs), tau=tau, hard=True, dim=-1)
    if mode == "gumbel_soft":
        return F.gumbel_softmax(torch.log(probs), tau=tau, hard=False, dim=-1)
    if mode == "hard":
        flat = probs.reshape(-1, probs.shape[-1])
        idx = torch.multinomial(flat / flat.sum(-1, keepdim=True), 1).squeeze(-1)
        return F.one_hot(idx, probs.shape[-1]).to(probs.dtype).reshape(probs.shape)
    raise ValueError(f"Unknown categorical sampler {mode!r}")


def sample_symmetric_categorical(probs: torch.Tensor, mode: str = "hard", tau: float = 1.0) -> torch.Tensor:
    """Sample a ``[B, N, N, K]`` bond tensor once per unordered pair, then mirror it."""
    sample = sample_categorical(probs, mode=mode, tau=tau)
    sample = symmetrize_pair_tensor(sample)
    return zero_diagonal(sample)


# --------------------------------------------------------------------------------------
# The diffusion process
# --------------------------------------------------------------------------------------


class MolecularDiffusion(nn.Module):
    """Forward process, reverse process, rollout training objective and sampler."""

    def __init__(self, cfg, vocab: ChemVocab, statistics) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab = vocab
        diff_cfg = cfg.diffusion

        self.schedule = NoiseSchedule(
            num_timesteps=int(diff_cfg.get("num_timesteps", 500)),
            schedule=str(diff_cfg.get("schedule", "cosine")),
            cosine_s=float(diff_cfg.get("cosine_s", 0.008)),
        )
        self.num_timesteps = self.schedule.num_timesteps
        self.eta = float(diff_cfg.get("eta", 1.0))
        self.pos_scale = float(diff_cfg.get("position_scale", 1.0))
        # Reconstructing x0 divides by sqrt(alpha_bar_t), which at t = T is a ~300x
        # amplification (alpha_bar hits its 1e-5 floor). Left unbounded, the first reverse
        # step of a rollout throws coordinates to ~1e3 A and the trajectory never recovers.
        # 30 A is well outside any centred drug-like conformer, so the clamp is inert on
        # plausible states and only truncates divergent ones; Trainer checks it against the
        # real data extent on startup and warns if it would ever bind.
        self.x0_clip = float(diff_cfg.get("x0_clip", 30.0))

        prior = str(diff_cfg.get("discrete_prior", "marginal"))
        self.register_buffer("atom_marginal", self._prior(statistics.atom_type_marginals, prior), persistent=False)
        self.register_buffer("charge_marginal", self._prior(statistics.charge_marginals, prior), persistent=False)
        self.register_buffer("bond_marginal", self._prior(statistics.bond_type_marginals, prior), persistent=False)

        loss_cfg = cfg.get("loss", {})
        self.weights = {
            "atom": float(loss_cfg.get("atom_weight", 1.0)),
            "charge": float(loss_cfg.get("charge_weight", 0.5)),
            "bond": float(loss_cfg.get("bond_weight", 2.0)),
            "pos": float(loss_cfg.get("pos_weight", 1.0)),
            "valency": float(loss_cfg.get("valency_weight", 0.1)),
            "isolated": float(loss_cfg.get("isolated_weight", 0.0)),
        }
        self.final_step_weight = float(loss_cfg.get("final_step_weight", 1.0))
        self.every_step_weight = float(loss_cfg.get("every_step_weight", 0.0))
        self.pos_snr_gamma = float(loss_cfg.get("pos_snr_gamma", 5.0))
        self.charge_relief = bool(loss_cfg.get("valency_charge_relief", True))

    @staticmethod
    def _prior(marginal: torch.Tensor, kind: str) -> torch.Tensor:
        if kind == "uniform":
            return torch.full_like(marginal, 1.0 / marginal.numel())
        if kind == "marginal":
            return marginal.clone()
        raise ValueError(f"Unknown diffusion.discrete_prior {kind!r}")

    # ----------------------------------------------------------------------------------
    # Forward (noising) process
    # ----------------------------------------------------------------------------------

    def sample_timesteps(self, batch_size: int, device, low: int = 1, high: Optional[int] = None) -> torch.Tensor:
        high = self.num_timesteps if high is None else high
        return torch.randint(low, high + 1, (batch_size,), device=device, dtype=torch.long)

    def q_sample(self, batch: Dict[str, torch.Tensor], t: torch.Tensor) -> MolState:
        """Noise a clean batch to time ``t``, returning hard one-hot categorical state."""
        node_mask = batch["node_mask"]
        pos0 = remove_mean(batch["pos"] * self.pos_scale, node_mask)

        ab = self.schedule.alpha_bar(t).view(-1, 1, 1)
        noise = sample_centered_noise(pos0.shape, node_mask, pos0.device, pos0.dtype)
        pos_t = ab.sqrt() * pos0 + (1.0 - ab).sqrt() * noise
        pos_t = remove_mean(pos_t, node_mask)

        atom_onehot = F.one_hot(batch["atom_types"], self.vocab.num_atom_types).to(pos0.dtype)
        charge_onehot = F.one_hot(batch["charges"], self.vocab.num_charges).to(pos0.dtype)
        bond_onehot = F.one_hot(batch["bond_types"], self.vocab.num_bond_types).to(pos0.dtype)

        ab_node = ab  # [B, 1, 1] broadcasts over [B, N, K]
        ab_pair = ab.unsqueeze(-1)  # [B, 1, 1, 1] broadcasts over [B, N, N, K]

        atom_probs = marginal_q_probs(atom_onehot, ab_node, self.atom_marginal)
        charge_probs = marginal_q_probs(charge_onehot, ab_node, self.charge_marginal)
        bond_probs = marginal_q_probs(bond_onehot, ab_pair, self.bond_marginal)

        state = MolState(
            pos=pos_t,
            atom_probs=sample_categorical(atom_probs, mode="hard"),
            charge_probs=sample_categorical(charge_probs, mode="hard"),
            bond_probs=sample_symmetric_categorical(bond_probs, mode="hard"),
            node_mask=node_mask,
        )
        return state.masked()

    def prior_state(self, node_mask: torch.Tensor, device, dtype=torch.float32,
                    generator: Optional[torch.Generator] = None) -> MolState:
        """Draw ``x_T``: Gaussian positions plus categorical draws from the marginals."""
        batch_size, num_atoms = node_mask.shape
        pos = sample_centered_noise((batch_size, num_atoms, 3), node_mask, device, dtype, generator)

        def _expand(marginal: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
            return marginal.to(device=device, dtype=dtype).expand(*shape, marginal.numel())

        atom_probs = _expand(self.atom_marginal, (batch_size, num_atoms))
        charge_probs = _expand(self.charge_marginal, (batch_size, num_atoms))
        bond_probs = _expand(self.bond_marginal, (batch_size, num_atoms, num_atoms))

        state = MolState(
            pos=pos,
            atom_probs=sample_categorical(atom_probs, mode="hard"),
            charge_probs=sample_categorical(charge_probs, mode="hard"),
            bond_probs=sample_symmetric_categorical(bond_probs, mode="hard"),
            node_mask=node_mask,
        )
        return state.masked()

    # ----------------------------------------------------------------------------------
    # Reverse process
    # ----------------------------------------------------------------------------------

    def predicted_x0_pos(self, pos_t: torch.Tensor, eps: torch.Tensor, t: torch.Tensor,
                         node_mask: torch.Tensor, clip: bool = False) -> torch.Tensor:
        """Reconstruct ``x0`` from ``pos_t`` and the predicted noise.

        ``clip`` bounds the result to ``+-self.x0_clip`` (in the model's position units).
        Pass it on the *trajectory* path -- an unclamped reconstruction at large ``t`` is
        divided by a vanishing ``sqrt(alpha_bar)`` and diverges. Leave it off in the loss,
        where the full-magnitude error is the signal we want a gradient from.
        """
        ab = self.schedule.alpha_bar(t).view(-1, 1, 1)
        x0 = (pos_t - (1.0 - ab).sqrt() * eps) / ab.sqrt().clamp_min(1e-4)
        if clip and self.x0_clip > 0:
            bound = self.x0_clip * self.pos_scale
            x0 = x0.clamp(-bound, bound)
        return remove_mean(x0, node_mask)

    def reverse_step(
        self,
        state: MolState,
        output: ModelOutput,
        t: torch.Tensor,
        s: torch.Tensor,
        sampler: str = "hard",
        tau: float = 1.0,
        stochastic_positions: bool = True,
    ) -> MolState:
        """Advance the state from time ``t`` to time ``s < t`` (a DDIM-style strided jump)."""
        node_mask = state.node_mask

        # --- positions: DDIM/ancestral update ------------------------------------------
        ab_t = self.schedule.alpha_bar(t).view(-1, 1, 1)
        ab_s = self.schedule.alpha_bar(s).view(-1, 1, 1)
        x0_pos = self.predicted_x0_pos(state.pos, output.eps_pos, t, node_mask, clip=True)

        # eta = 1 recovers the DDPM ancestral sampler when s == t - 1.
        sigma = self.eta * ((1.0 - ab_s) / (1.0 - ab_t).clamp_min(1e-8)).sqrt() \
            * (1.0 - ab_t / ab_s.clamp_min(1e-8)).clamp_min(0.0).sqrt()
        sigma = torch.nan_to_num(sigma, nan=0.0)
        direction = (1.0 - ab_s - sigma.pow(2)).clamp_min(0.0).sqrt() * output.eps_pos
        pos_s = ab_s.sqrt() * x0_pos + direction

        is_final = (s <= 0).view(-1, 1, 1)
        if stochastic_positions:
            noise = sample_centered_noise(pos_s.shape, node_mask, pos_s.device, pos_s.dtype)
            pos_s = pos_s + torch.where(is_final, torch.zeros_like(sigma), sigma) * noise
        pos_s = torch.where(is_final, x0_pos, pos_s)
        pos_s = remove_mean(pos_s, node_mask)

        # --- categoricals: closed-form posterior, then a differentiable sample ----------
        alpha_ts = (ab_t / ab_s.clamp_min(1e-8)).clamp(0.0, 1.0)
        node_alpha_ts, node_ab_s = alpha_ts.view(-1, 1, 1), ab_s.view(-1, 1, 1)
        pair_alpha_ts, pair_ab_s = alpha_ts.view(-1, 1, 1, 1), ab_s.view(-1, 1, 1, 1)

        atom_x0 = F.softmax(output.atom_logits, dim=-1)
        charge_x0 = F.softmax(output.charge_logits, dim=-1)
        bond_x0 = F.softmax(output.bond_logits, dim=-1)

        final_flat = (s <= 0)
        if bool(final_flat.all()):
            # At s = 0 the posterior collapses to the x0 prediction; skip the algebra.
            atom_next, charge_next, bond_next = atom_x0, charge_x0, bond_x0
        else:
            atom_next = marginal_posterior(state.atom_probs, atom_x0, node_alpha_ts, node_ab_s, self.atom_marginal)
            charge_next = marginal_posterior(state.charge_probs, charge_x0, node_alpha_ts, node_ab_s,
                                             self.charge_marginal)
            bond_next = marginal_posterior(state.bond_probs, bond_x0, pair_alpha_ts, pair_ab_s, self.bond_marginal)
            node_final = final_flat.view(-1, 1, 1)
            pair_final = final_flat.view(-1, 1, 1, 1)
            atom_next = torch.where(node_final, atom_x0, atom_next)
            charge_next = torch.where(node_final, charge_x0, charge_next)
            bond_next = torch.where(pair_final, bond_x0, bond_next)

        atom_sample = sample_categorical(atom_next, mode=sampler, tau=tau)
        charge_sample = sample_categorical(charge_next, mode=sampler, tau=tau)
        bond_sample = sample_symmetric_categorical(bond_next, mode=sampler, tau=tau)

        return MolState(pos_s, atom_sample, charge_sample, bond_sample, node_mask).masked()

    # ----------------------------------------------------------------------------------
    # Denoiser invocation
    # ----------------------------------------------------------------------------------

    def denoise(self, model: nn.Module, state: MolState, t: torch.Tensor,
                cond: Optional[torch.Tensor] = None, use_checkpoint: bool = False) -> ModelOutput:
        """Run the denoiser, optionally under gradient checkpointing.

        Checkpointing trades a second forward pass for not storing activations, which is
        what makes a long BPTT rollout fit in GPU memory.
        """
        t_norm = t.to(state.pos.dtype) / float(self.num_timesteps)

        def _call(pos, atom_probs, charge_probs, bond_probs, t_norm_, cond_):
            return model(
                pos=pos,
                atom_probs=atom_probs,
                charge_probs=charge_probs,
                bond_probs=bond_probs,
                node_mask=state.node_mask,
                t=t_norm_,
                cond=cond_,
            )

        args = (state.pos, state.atom_probs, state.charge_probs, state.bond_probs, t_norm, cond)
        if use_checkpoint and torch.is_grad_enabled():
            out = grad_checkpoint(_call, *args, use_reentrant=False)
        else:
            out = _call(*args)

        atom_logits, charge_logits, bond_logits, eps_pos = out
        return ModelOutput(
            atom_logits=atom_logits,
            charge_logits=charge_logits,
            bond_logits=bond_logits,
            eps_pos=remove_mean(eps_pos, state.node_mask),
        )

    # ----------------------------------------------------------------------------------
    # Rollout schedule
    # ----------------------------------------------------------------------------------

    def rollout_timesteps(self, batch_size: int, steps: int, device, schedule: str = "strided_to_zero",
                          t_min_frac: float = 0.0, t_max_frac: float = 1.0) -> torch.Tensor:
        """Build ``[B, steps + 1]`` strictly-decreasing timesteps for each sample.

        ``strided_to_zero`` spreads the ``steps`` reverse jumps evenly from a random start
        time all the way down to ``t = 0``, so every rollout terminates on a *complete*
        molecule -- which is what makes the terminal validity penalty meaningful.
        ``consecutive`` instead takes ``steps`` adjacent timesteps from a random start,
        matching the standard DDPM step size at the cost of never reaching a finished
        molecule during training.
        """
        low = max(int(t_min_frac * self.num_timesteps), steps)
        high = max(int(t_max_frac * self.num_timesteps), low)
        t_start = torch.randint(low, high + 1, (batch_size,), device=device, dtype=torch.long)

        if schedule == "strided_to_zero":
            fracs = torch.linspace(1.0, 0.0, steps + 1, device=device)
            taus = (t_start.unsqueeze(1).float() * fracs.unsqueeze(0)).round().long()
        elif schedule == "consecutive":
            offsets = torch.arange(steps + 1, device=device, dtype=torch.long)
            taus = t_start.unsqueeze(1) - offsets.unsqueeze(0)
        else:
            raise ValueError(f"Unknown rollout.schedule {schedule!r}")

        # Guarantee strict decrease even after rounding collisions.
        for i in range(1, steps + 1):
            taus[:, i] = torch.minimum(taus[:, i], taus[:, i - 1] - 1)
        return taus.clamp_min(0)

    # ----------------------------------------------------------------------------------
    # Losses
    # ----------------------------------------------------------------------------------

    def _step_losses(self, output: ModelOutput, state: MolState, batch: Dict[str, torch.Tensor],
                     t: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Per-step denoising losses: cross-entropy on the graph, SNR-clamped MSE on 3D."""
        node_mask = batch["node_mask"]
        pair_mask = (node_mask.unsqueeze(1) & node_mask.unsqueeze(2))
        n = node_mask.shape[1]
        pair_mask = pair_mask & ~torch.eye(n, device=node_mask.device, dtype=torch.bool).unsqueeze(0)

        node_denom = node_mask.sum().clamp_min(1)
        pair_denom = pair_mask.sum().clamp_min(1)

        atom_ce = F.cross_entropy(
            output.atom_logits.reshape(-1, output.atom_logits.shape[-1]),
            batch["atom_types"].reshape(-1), reduction="none").reshape(node_mask.shape)
        atom_ce = (atom_ce * node_mask).sum() / node_denom

        charge_ce = F.cross_entropy(
            output.charge_logits.reshape(-1, output.charge_logits.shape[-1]),
            batch["charges"].reshape(-1), reduction="none").reshape(node_mask.shape)
        charge_ce = (charge_ce * node_mask).sum() / node_denom

        bond_ce = F.cross_entropy(
            output.bond_logits.reshape(-1, output.bond_logits.shape[-1]),
            batch["bond_types"].reshape(-1), reduction="none").reshape(pair_mask.shape)
        bond_ce = (bond_ce * pair_mask).sum() / pair_denom

        # Position loss in x0 space, weighted by min(SNR, gamma). Algebraically this is the
        # usual epsilon-MSE, with the weight capped so small-t steps cannot dominate.
        x0_true = remove_mean(batch["pos"] * self.pos_scale, node_mask)
        x0_pred = self.predicted_x0_pos(state.pos, output.eps_pos, t, node_mask)
        snr = self.schedule.snr(t).clamp(max=self.pos_snr_gamma).view(-1, 1, 1)
        pos_sq = ((x0_pred - x0_true) ** 2).sum(-1, keepdim=True)  # [B, N, 1]
        pos_mse = (snr * pos_sq * node_mask.unsqueeze(-1)).sum() / (node_denom * 3.0)

        return {"atom_ce": atom_ce, "charge_ce": charge_ce, "bond_ce": bond_ce, "pos_mse": pos_mse}

    def _terminal_losses(self, state: MolState) -> Dict[str, torch.Tensor]:
        """Chemistry penalties applied to the *end* of the unrolled trajectory."""
        losses: Dict[str, torch.Tensor] = {}
        if self.weights["valency"] > 0:
            losses["valency"] = valency_penalty(
                state.atom_probs, state.charge_probs, state.bond_probs, state.node_mask,
                self.vocab, allow_charge_relief=self.charge_relief)
        if self.weights["isolated"] > 0:
            losses["isolated"] = isolated_atom_penalty(state.bond_probs, state.node_mask)
        return losses

    def _combine(self, step_losses: List[Dict[str, torch.Tensor]],
                 terminal: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = step_losses[0]["atom_ce"].device
        total = torch.zeros((), device=device)
        logs: Dict[str, float] = {}

        def _weighted(losses: Dict[str, torch.Tensor]) -> torch.Tensor:
            return (self.weights["atom"] * losses["atom_ce"]
                    + self.weights["charge"] * losses["charge_ce"]
                    + self.weights["bond"] * losses["bond_ce"]
                    + self.weights["pos"] * losses["pos_mse"])

        last = step_losses[-1]
        total = total + self.final_step_weight * _weighted(last)
        for key, value in last.items():
            logs[key] = value.detach().item()

        if self.every_step_weight > 0 and len(step_losses) > 1:
            stacked = torch.stack([_weighted(losses) for losses in step_losses]).mean()
            total = total + self.every_step_weight * stacked
            logs["denoise_all_steps"] = stacked.detach().item()

        for key, value in terminal.items():
            total = total + self.weights[key] * value
            logs[key] = value.detach().item()

        logs["loss"] = total.detach().item()
        return total, logs

    def training_losses(self, model: nn.Module, batch: Dict[str, torch.Tensor],
                        cond: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float], MolState]:
        """Compute the training objective under the configured mode.

        ``training.mode == "rollout"`` (default) unrolls ``rollout.steps`` reverse steps
        with the autograd graph kept live across the whole chain, then returns a single
        scalar. One ``backward()`` on that scalar therefore backpropagates through every
        unrolled step at once -- the behaviour requested in the brief.
        """
        mode = str(self.cfg.training.get("mode", "rollout"))
        if mode == "single_step":
            return self._single_step_losses(model, batch, cond)
        if mode == "rollout":
            return self._rollout_losses(model, batch, cond)
        raise ValueError(f"Unknown training.mode {mode!r}; expected 'rollout' or 'single_step'")

    def _single_step_losses(self, model, batch, cond):
        """Plain DDPM objective -- a useful warm-up / ablation against the rollout."""
        batch_size = batch["pos"].shape[0]
        t = self.sample_timesteps(batch_size, batch["pos"].device)
        state = self.q_sample(batch, t)
        output = self.denoise(model, state, t, cond, use_checkpoint=False)
        step_losses = [self._step_losses(output, state, batch, t)]

        terminal = {}
        if self.weights["valency"] > 0 or self.weights["isolated"] > 0:
            final = MolState(
                pos=self.predicted_x0_pos(state.pos, output.eps_pos, t, state.node_mask, clip=True),
                atom_probs=F.softmax(output.atom_logits, -1),
                charge_probs=F.softmax(output.charge_logits, -1),
                bond_probs=zero_diagonal(symmetrize_pair_tensor(F.softmax(output.bond_logits, -1))),
                node_mask=state.node_mask,
            ).masked()
            terminal = self._terminal_losses(final)
        else:
            final = state

        total, logs = self._combine(step_losses, terminal)
        logs["t_mean"] = t.float().mean().item()
        return total, logs, final

    def _rollout_losses(self, model, batch, cond):
        roll_cfg = self.cfg.get("rollout", {})
        steps = int(roll_cfg.get("steps", 5))
        sampler = str(roll_cfg.get("categorical_sampler", "gumbel_st"))
        tau = float(roll_cfg.get("gumbel_tau", 1.0))
        use_checkpoint = bool(roll_cfg.get("grad_checkpointing", True))
        detach_intermediate = bool(roll_cfg.get("detach_intermediate", False))
        stochastic_positions = bool(roll_cfg.get("stochastic_positions", True))

        device = batch["pos"].device
        batch_size = batch["pos"].shape[0]
        taus = self.rollout_timesteps(
            batch_size, steps, device,
            schedule=str(roll_cfg.get("schedule", "strided_to_zero")),
            t_min_frac=float(roll_cfg.get("t_start_min_frac", 0.0)),
            t_max_frac=float(roll_cfg.get("t_start_max_frac", 1.0)),
        )

        state = self.q_sample(batch, taus[:, 0])
        step_losses: List[Dict[str, torch.Tensor]] = []
        keep_all_steps = self.every_step_weight > 0

        for i in range(steps):
            t, s = taus[:, i], taus[:, i + 1]
            output = self.denoise(model, state, t, cond, use_checkpoint=use_checkpoint)

            is_last = i == steps - 1
            if keep_all_steps or is_last:
                step_losses.append(self._step_losses(output, state, batch, t))

            state = self.reverse_step(
                state, output, t, s, sampler=sampler, tau=tau,
                stochastic_positions=stochastic_positions,
            )
            # detach_intermediate=True degrades this to "gradient on the last step only";
            # left False so the single backward pass spans the whole unrolled chain.
            if detach_intermediate and not is_last:
                state = state.detach()

        terminal = self._terminal_losses(state)
        total, logs = self._combine(step_losses, terminal)
        logs["t_start_mean"] = taus[:, 0].float().mean().item()
        logs["rollout_steps"] = float(steps)
        return total, logs, state

    def rollout_per_step(
        self,
        model: nn.Module,
        batch: Dict[str, torch.Tensor],
        cond: Optional[torch.Tensor],
        step_callback: Callable[[torch.Tensor, int, bool], None],
    ) -> Tuple[Dict[str, float], MolState]:
        """The ``backprop.mode == "per_step"`` alternative to :meth:`_rollout_losses`.

        Same trajectory, but each reverse step's loss is handed straight to
        ``step_callback`` (which owns ``backward()`` and the optimizer) and the state is
        detached before continuing. Gradients therefore never cross a step boundary --
        cheap in memory, but the model cannot learn how an early step shapes the final
        molecule, which is the whole point of the default mode.
        """
        roll_cfg = self.cfg.get("rollout", {})
        steps = int(roll_cfg.get("steps", 5))
        sampler = str(roll_cfg.get("categorical_sampler", "gumbel_st"))
        tau = float(roll_cfg.get("gumbel_tau", 1.0))
        stochastic_positions = bool(roll_cfg.get("stochastic_positions", True))

        device = batch["pos"].device
        batch_size = batch["pos"].shape[0]
        taus = self.rollout_timesteps(
            batch_size, steps, device,
            schedule=str(roll_cfg.get("schedule", "strided_to_zero")),
            t_min_frac=float(roll_cfg.get("t_start_min_frac", 0.0)),
            t_max_frac=float(roll_cfg.get("t_start_max_frac", 1.0)),
        )

        state = self.q_sample(batch, taus[:, 0])
        accumulated: Dict[str, float] = {}
        final_state = state

        for i in range(steps):
            t, s = taus[:, i], taus[:, i + 1]
            is_last = i == steps - 1

            # Checkpointing is pointless here: the graph spans a single step already.
            output = self.denoise(model, state, t, cond, use_checkpoint=False)
            losses = self._step_losses(output, state, batch, t)

            next_state = self.reverse_step(
                state, output, t, s, sampler=sampler, tau=tau,
                stochastic_positions=stochastic_positions,
            )

            terminal = self._terminal_losses(next_state) if is_last else {}
            total, logs = self._combine([losses], terminal)

            # Detach before backward so the freed graph is never needed again.
            state = next_state.detach()
            if is_last:
                final_state = state
            step_callback(total, i, is_last)

            for key, value in logs.items():
                accumulated[key] = accumulated.get(key, 0.0) + value / steps

        accumulated["t_start_mean"] = taus[:, 0].float().mean().item()
        accumulated["rollout_steps"] = float(steps)
        return accumulated, final_state

    # ----------------------------------------------------------------------------------
    # Sampling
    # ----------------------------------------------------------------------------------

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        node_mask: torch.Tensor,
        num_steps: Optional[int] = None,
        cond: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        null_cond: Optional[torch.Tensor] = None,
        progress: bool = True,
        generator: Optional[torch.Generator] = None,
        return_trajectory: bool = False,
    ) -> Tuple[MolState, Optional[List[MolState]]]:
        """Run the full reverse chain from ``t = T`` down to ``t = 0``."""
        device = node_mask.device
        model.eval()

        num_steps = int(num_steps or self.num_timesteps)
        num_steps = min(num_steps, self.num_timesteps)
        # Built on CPU so reading grid[i] each step does not force a device sync.
        grid = torch.linspace(self.num_timesteps, 0, num_steps + 1).round().long().tolist()

        state = self.prior_state(node_mask, device, generator=generator)
        trajectory: List[MolState] = [state] if return_trajectory else []

        iterator = range(num_steps)
        if progress:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, desc="sampling", leave=False, dynamic_ncols=True)

        batch_size = node_mask.shape[0]
        for i in iterator:
            t = torch.full((batch_size,), grid[i], device=device, dtype=torch.long)
            s = torch.full((batch_size,), grid[i + 1], device=device, dtype=torch.long)
            output = self.denoise(model, state, t, cond, use_checkpoint=False)

            if cond is not None and guidance_scale != 1.0:
                null = null_cond if null_cond is not None else torch.zeros_like(cond)
                uncond = self.denoise(model, state, t, null, use_checkpoint=False)
                output = ModelOutput(
                    atom_logits=uncond.atom_logits + guidance_scale * (output.atom_logits - uncond.atom_logits),
                    charge_logits=uncond.charge_logits + guidance_scale * (output.charge_logits - uncond.charge_logits),
                    bond_logits=uncond.bond_logits + guidance_scale * (output.bond_logits - uncond.bond_logits),
                    eps_pos=uncond.eps_pos + guidance_scale * (output.eps_pos - uncond.eps_pos),
                )

            state = self.reverse_step(state, output, t, s, sampler="hard", stochastic_positions=True)
            if return_trajectory:
                trajectory.append(state)

        # Undo the training-time coordinate rescaling so outputs are in Angstroms.
        state = replace(state, pos=state.pos / self.pos_scale)
        return state, (trajectory if return_trajectory else None)
