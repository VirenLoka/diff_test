"""The denoiser: an E(3)-equivariant graph attention transformer.

Each layer maintains three tracks that talk to each other:

* **nodes** ``[B, N, D]``  -- multi-head attention over all atom pairs, biased by the
  edge track so bonds and interatomic distances shape who attends to whom.
* **edges** ``[B, N, N, De]`` -- updated from a *symmetric* function of the two endpoint
  node states plus a radial basis expansion of the distance, so the bond head is
  symmetric by construction rather than by post-hoc averaging.
* **coordinates** ``[B, N, 3]`` -- updated only along relative-position vectors
  ``x_i - x_j`` scaled by invariant weights. That makes the predicted noise rotation
  *equivariant* and translation *invariant*, which is exactly the symmetry the zero-CoM
  Gaussian diffusion assumes. No data augmentation is needed to learn it.

The categorical inputs arrive as **distributions**, not indices. Embedding by a matrix
product ``probs @ W`` reduces to a lookup for one-hot inputs, but stays differentiable for
the soft states produced mid-rollout -- which is what lets gradients cross discrete
sampling steps during the multi-step BPTT objective.
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from chem import ChemVocab

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Small building blocks
# --------------------------------------------------------------------------------------


class SinusoidalEmbedding(nn.Module):
    """Standard transformer sinusoids over a continuous scalar in ``[0, 1]``."""

    def __init__(self, dim: int, max_period: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        angles = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return emb.to(t.dtype if t.is_floating_point() else torch.float32)


class RadialBasis(nn.Module):
    """Learnable Gaussian radial basis over interatomic distances.

    Centres start on a linear grid up to ``cutoff`` but are trainable, so the same module
    covers both the compressed geometry of a heavily noised state and the physical bond
    lengths of a clean molecule.
    """

    def __init__(self, num_basis: int = 32, cutoff: float = 15.0) -> None:
        super().__init__()
        self.centers = nn.Parameter(torch.linspace(0.0, cutoff, num_basis))
        self.log_widths = nn.Parameter(torch.full((num_basis,), math.log(cutoff / num_basis)))
        self.num_basis = num_basis

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        widths = self.log_widths.exp().clamp_min(1e-3)
        diff = dist.unsqueeze(-1) - self.centers
        # Far outside the basis the Gaussian underflows to 0 while d/dcenters carries a
        # huge factor, so the product is 0 * inf = NaN. Bounding the exponent keeps the
        # forward value identical (exp(-40) ~ 4e-18, already negligible) and the gradient
        # finite, so one stray large distance cannot poison the whole model.
        exponent = (-0.5 * (diff / widths) ** 2).clamp_min(-40.0)
        return torch.exp(exponent)


class AdaLayerNorm(nn.Module):
    """LayerNorm whose scale/shift are predicted from the time (and context) embedding."""

    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.to_scale_shift = nn.Linear(cond_dim, 2 * dim)
        nn.init.zeros_(self.to_scale_shift.weight)
        nn.init.zeros_(self.to_scale_shift.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.to_scale_shift(cond).chunk(2, dim=-1)
        while scale.dim() < x.dim():
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        return self.norm(x) * (1.0 + scale) + shift


class ResidualGate(nn.Module):
    """Zero-initialised per-channel gate, so each block starts as the identity."""

    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.to_gate = nn.Linear(cond_dim, dim)
        nn.init.zeros_(self.to_gate.weight)
        nn.init.zeros_(self.to_gate.bias)

    def forward(self, cond: torch.Tensor, ndim: int) -> torch.Tensor:
        gate = self.to_gate(cond)
        while gate.dim() < ndim:
            gate = gate.unsqueeze(1)
        return gate


def _mlp(in_dim: int, hidden: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------------------
# The main layer
# --------------------------------------------------------------------------------------


class GraphAttentionLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        edge_dim: int,
        num_heads: int,
        cond_dim: int,
        num_rbf: int,
        ffn_mult: float = 4.0,
        dropout: float = 0.0,
        edge_node_dim: int = 32,
        update_coords: bool = True,
        coord_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"model.d_model ({d_model}) must be divisible by model.num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.update_coords = update_coords
        self.coord_scale = coord_scale

        # --- node attention ---
        self.node_norm = AdaLayerNorm(d_model, cond_dim)
        self.to_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.edge_to_bias = nn.Linear(edge_dim, num_heads)
        self.edge_to_message = nn.Linear(edge_dim, edge_dim)
        self.attn_out = nn.Linear(d_model + edge_dim, d_model)
        self.attn_gate = ResidualGate(d_model, cond_dim)
        self.attn_drop = nn.Dropout(dropout)

        # --- feed forward ---
        self.ffn_norm = AdaLayerNorm(d_model, cond_dim)
        self.ffn = _mlp(d_model, int(d_model * ffn_mult), d_model, dropout)
        self.ffn_gate = ResidualGate(d_model, cond_dim)

        # --- edge update (symmetric in i <-> j) ---
        self.edge_norm = nn.LayerNorm(edge_dim)
        self.node_to_edge = nn.Linear(d_model, edge_node_dim)
        self.edge_mlp = _mlp(2 * edge_node_dim + edge_dim + num_rbf, edge_dim * 2, edge_dim, dropout)
        self.edge_gate = ResidualGate(edge_dim, cond_dim)

        # --- coordinate update ---
        if update_coords:
            self.coord_mlp = _mlp(edge_dim + num_rbf, edge_dim, 1)
            nn.init.zeros_(self.coord_mlp[-1].weight)
            nn.init.zeros_(self.coord_mlp[-1].bias)

    def forward(
        self,
        node_h: torch.Tensor,       # [B, N, D]
        edge_h: torch.Tensor,       # [B, N, N, De]
        pos: torch.Tensor,          # [B, N, 3]
        cond: torch.Tensor,         # [B, C]
        node_mask: torch.Tensor,    # [B, N] bool
        pair_mask: torch.Tensor,    # [B, N, N] bool, diagonal excluded
        attn_mask: torch.Tensor,    # [B, 1, N, N] additive float
        rbf: torch.Tensor,          # [B, N, N, num_rbf]
        rel: torch.Tensor,          # [B, N, N, 3]
        inv_dist: torch.Tensor,     # [B, N, N, 1]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, num_atoms, _ = node_h.shape
        node_f = node_mask.unsqueeze(-1).to(node_h.dtype)
        pair_f = pair_mask.unsqueeze(-1).to(edge_h.dtype)

        # ---------------- attention ----------------
        h = self.node_norm(node_h, cond)
        qkv = self.to_qkv(h).view(batch, num_atoms, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each [B, H, N, dh]

        bias = self.edge_to_bias(edge_h).permute(0, 3, 1, 2)  # [B, H, N, N]
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
        attn = torch.softmax(logits + attn_mask, dim=-1)
        attn = self.attn_drop(attn)

        context = torch.matmul(attn, v)  # [B, H, N, dh]
        context = context.transpose(1, 2).reshape(batch, num_atoms, self.d_model)

        # Edge-message pathway: pull edge features into the node track using the (head
        # averaged) attention weights, so bond identity reaches the node update directly.
        edge_msg = self.edge_to_message(edge_h) * pair_f
        node_from_edges = torch.einsum("bij,bijd->bid", attn.mean(dim=1), edge_msg)

        update = self.attn_out(torch.cat([context, node_from_edges], dim=-1))
        node_h = node_h + torch.sigmoid(self.attn_gate(cond, update.dim())) * update
        node_h = node_h * node_f

        # ---------------- feed forward ----------------
        ffn_out = self.ffn(self.ffn_norm(node_h, cond))
        node_h = node_h + torch.sigmoid(self.ffn_gate(cond, ffn_out.dim())) * ffn_out
        node_h = node_h * node_f

        # ---------------- edge update ----------------
        proj = self.node_to_edge(node_h)  # [B, N, dn]
        sum_ij = proj.unsqueeze(2) + proj.unsqueeze(1)
        diff_ij = (proj.unsqueeze(2) - proj.unsqueeze(1)).abs()  # symmetric in i <-> j
        edge_in = torch.cat([sum_ij, diff_ij, self.edge_norm(edge_h), rbf], dim=-1)
        edge_update = self.edge_mlp(edge_in)
        edge_h = edge_h + torch.sigmoid(self.edge_gate(cond, edge_update.dim())) * edge_update
        edge_h = edge_h * pair_f

        # ---------------- coordinate update ----------------
        if self.update_coords:
            weights = torch.tanh(self.coord_mlp(torch.cat([edge_h, rbf], dim=-1))) * pair_f  # [B, N, N, 1]
            # Normalising by 1/(1+d) keeps far-apart pairs from dominating the update.
            delta = (weights * rel * inv_dist).sum(dim=2)  # [B, N, 3]
            counts = pair_mask.sum(dim=-1, keepdim=True).clamp_min(1).to(delta.dtype)
            pos = pos + self.coord_scale * (delta / counts) * node_f

        return node_h, edge_h, pos


# --------------------------------------------------------------------------------------
# The full denoiser
# --------------------------------------------------------------------------------------


class GraphDiffusionTransformer(nn.Module):
    """Predicts ``(atom logits, charge logits, bond logits, position noise)``.

    The graph heads predict the **clean** categorical variables ``x_0`` (the discrete
    diffusion posterior consumes an ``x_0`` distribution), while the coordinate head
    predicts the Gaussian noise ``epsilon``, following the usual DDPM parameterisation.
    """

    def __init__(
        self,
        vocab: ChemVocab,
        d_model: int = 256,
        edge_dim: int = 64,
        num_layers: int = 8,
        num_heads: int = 8,
        num_rbf: int = 32,
        rbf_cutoff: float = 15.0,
        ffn_mult: float = 4.0,
        dropout: float = 0.0,
        edge_node_dim: int = 32,
        coord_scale: float = 1.0,
        update_coords_every_layer: bool = True,
        cond_dim: int = 0,
        cond_dropout_prob: float = 0.0,
        layer_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.edge_dim = edge_dim
        self.cond_dim = int(cond_dim)
        self.cond_dropout_prob = float(cond_dropout_prob)
        self.layer_checkpointing = layer_checkpointing

        cond_width = d_model

        # --- conditioning / time ---
        self.time_embed = SinusoidalEmbedding(d_model)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, cond_width), nn.SiLU(), nn.Linear(cond_width, cond_width))
        if self.cond_dim > 0:
            # Unconditional today; this is the hook a conditional model plugs into.
            self.cond_mlp = nn.Sequential(
                nn.Linear(self.cond_dim, cond_width), nn.SiLU(), nn.Linear(cond_width, cond_width))
        else:
            self.cond_mlp = None

        # --- input embeddings (matrix products, so soft inputs stay differentiable) ---
        self.atom_embed = nn.Linear(vocab.num_atom_types, d_model, bias=False)
        self.charge_embed = nn.Linear(vocab.num_charges, d_model, bias=False)
        self.node_in = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

        self.rbf = RadialBasis(num_rbf, rbf_cutoff)
        self.bond_embed = nn.Linear(vocab.num_bond_types, edge_dim, bias=False)
        self.edge_in = nn.Sequential(nn.Linear(edge_dim + num_rbf, edge_dim), nn.SiLU(),
                                     nn.Linear(edge_dim, edge_dim))

        self.layers = nn.ModuleList([
            GraphAttentionLayer(
                d_model=d_model,
                edge_dim=edge_dim,
                num_heads=num_heads,
                cond_dim=cond_width,
                num_rbf=num_rbf,
                ffn_mult=ffn_mult,
                dropout=dropout,
                edge_node_dim=edge_node_dim,
                update_coords=update_coords_every_layer or (i == num_layers - 1),
                coord_scale=coord_scale,
            )
            for i in range(num_layers)
        ])

        # --- output heads ---
        self.node_out_norm = nn.LayerNorm(d_model)
        self.atom_head = _mlp(d_model, d_model, vocab.num_atom_types)
        self.charge_head = _mlp(d_model, d_model, vocab.num_charges)
        self.edge_out_norm = nn.LayerNorm(edge_dim)
        self.bond_head = _mlp(edge_dim, edge_dim * 2, vocab.num_bond_types)
        self.eps_scale = nn.Parameter(torch.ones(1))

    # ----------------------------------------------------------------------------------

    def forward(
        self,
        pos: torch.Tensor,           # [B, N, 3]
        atom_probs: torch.Tensor,    # [B, N, Ka]
        charge_probs: torch.Tensor,  # [B, N, Kc]
        bond_probs: torch.Tensor,    # [B, N, N, Kb]
        node_mask: torch.Tensor,     # [B, N] bool
        t: torch.Tensor,             # [B] float in [0, 1]
        cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, num_atoms = node_mask.shape
        dtype = pos.dtype
        node_f = node_mask.unsqueeze(-1).to(dtype)

        eye = torch.eye(num_atoms, device=pos.device, dtype=torch.bool).unsqueeze(0)
        pair_mask = (node_mask.unsqueeze(1) & node_mask.unsqueeze(2)) & ~eye
        # Padded rows would otherwise softmax over an all -inf row and produce NaNs, so
        # every atom is always allowed to attend to itself.
        allow = pair_mask | eye
        # A finite sentinel rather than finfo.min, so the mask survives a bf16/fp16 cast.
        attn_mask = torch.zeros(batch, 1, num_atoms, num_atoms, device=pos.device, dtype=dtype)
        attn_mask = attn_mask.masked_fill(~allow.unsqueeze(1), -1e9)

        # --- conditioning vector ---
        cond_vec = self.time_mlp(self.time_embed(t).to(dtype))
        if self.cond_mlp is not None and cond is not None:
            cond_in = cond.to(dtype)
            if self.training and self.cond_dropout_prob > 0:
                # Classifier-free guidance dropout: some samples train unconditionally.
                keep = (torch.rand(batch, 1, device=cond_in.device) >= self.cond_dropout_prob).to(dtype)
                cond_in = cond_in * keep
            cond_vec = cond_vec + self.cond_mlp(cond_in)

        # --- geometry features ---
        rel = pos.unsqueeze(2) - pos.unsqueeze(1)                       # [B, N, N, 3]
        dist = rel.pow(2).sum(-1).clamp_min(1e-8).sqrt()                # [B, N, N]
        rbf = self.rbf(dist) * pair_mask.unsqueeze(-1).to(dtype)
        inv_dist = (1.0 / (1.0 + dist)).unsqueeze(-1)

        # --- initial embeddings ---
        node_h = self.node_in(self.atom_embed(atom_probs) + self.charge_embed(charge_probs)) * node_f
        edge_h = self.edge_in(torch.cat([self.bond_embed(bond_probs), rbf], dim=-1))
        edge_h = edge_h * pair_mask.unsqueeze(-1).to(dtype)

        pos_in = pos
        pos_h = pos
        for layer in self.layers:
            if self.layer_checkpointing and self.training and torch.is_grad_enabled():
                node_h, edge_h, pos_h = grad_checkpoint(
                    layer, node_h, edge_h, pos_h, cond_vec, node_mask, pair_mask,
                    attn_mask, rbf, rel, inv_dist, use_reentrant=False)
            else:
                node_h, edge_h, pos_h = layer(
                    node_h, edge_h, pos_h, cond_vec, node_mask, pair_mask,
                    attn_mask, rbf, rel, inv_dist)

        # --- heads ---
        node_out = self.node_out_norm(node_h)
        atom_logits = self.atom_head(node_out)
        charge_logits = self.charge_head(node_out)

        edge_sym = 0.5 * (edge_h + edge_h.transpose(1, 2))  # belt and braces; updates are already symmetric
        bond_logits = self.bond_head(self.edge_out_norm(edge_sym))

        # The accumulated coordinate displacement *is* the noise prediction. It inherits
        # rotation equivariance and translation invariance from the update rule above.
        eps_pos = (pos_h - pos_in) * self.eps_scale * node_f

        return atom_logits, charge_logits, bond_logits, eps_pos


# --------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------


def build_model(cfg, vocab: ChemVocab) -> GraphDiffusionTransformer:
    model_cfg = cfg.model
    cond_cfg = cfg.get("data", {}).get("conditioning", {})

    cond_dim = 0
    if cond_cfg.get("enabled", False):
        cond_dim = len(cond_cfg.get("properties", []))
        if cond_dim == 0:
            raise ValueError("data.conditioning.enabled is true but data.conditioning.properties is empty.")

    model = GraphDiffusionTransformer(
        vocab=vocab,
        d_model=int(model_cfg.get("d_model", 256)),
        edge_dim=int(model_cfg.get("edge_dim", 64)),
        num_layers=int(model_cfg.get("num_layers", 8)),
        num_heads=int(model_cfg.get("num_heads", 8)),
        num_rbf=int(model_cfg.get("num_rbf", 32)),
        rbf_cutoff=float(model_cfg.get("rbf_cutoff", 15.0)),
        ffn_mult=float(model_cfg.get("ffn_mult", 4.0)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        edge_node_dim=int(model_cfg.get("edge_node_dim", 32)),
        coord_scale=float(model_cfg.get("coord_scale", 1.0)),
        update_coords_every_layer=bool(model_cfg.get("update_coords_every_layer", True)),
        cond_dim=cond_dim,
        cond_dropout_prob=float(cond_cfg.get("dropout_prob", 0.1)),
        layer_checkpointing=bool(model_cfg.get("layer_checkpointing", False)),
    )
    return model
