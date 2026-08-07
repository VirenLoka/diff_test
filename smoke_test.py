"""Fast end-to-end sanity check on synthetic data -- no GEOM download required.

Run this **first** on the GPU box, before committing time to preprocessing or training.
It takes a few seconds and catches shape errors, broken equivariance and dead gradients::

    python smoke_test.py
    python smoke_test.py --device cuda --num-atoms 24 --batch-size 4

What it checks:
  1. denoiser forward shapes
  2. E(3) equivariance -- rotating the input rotates the predicted noise, translating it
     leaves the prediction unchanged (this is the property that lets us skip augmentation)
  3. bond-head symmetry
  4. rollout objective: one backward through the whole unrolled chain reaches every
     parameter with a finite gradient
  5. ``backprop.mode: per_step`` also runs
  6. sampling produces molecules and the RDKit metrics pipeline works
"""

from __future__ import annotations

import argparse
import logging
import math
from typing import Dict

import numpy as np
import torch

from chem import ChemVocab, evaluate_molecules
from config import Config
from dataset import DataStatistics
from diffusion import MolecularDiffusion
from model import build_model
from utils import count_parameters, set_seed, setup_logging

logger = logging.getLogger(__name__)


def _tiny_config() -> Config:
    return Config({
        "data": {
            "atom_types": ["C", "N", "O", "F"],
            "charges": [-1, 0, 1],
            "kekulize": True,
            "conditioning": {"enabled": False, "properties": [], "dropout_prob": 0.0},
        },
        "model": {"d_model": 64, "edge_dim": 32, "num_layers": 2, "num_heads": 4,
                  "num_rbf": 16, "dropout": 0.0},
        "diffusion": {"num_timesteps": 100, "schedule": "cosine", "discrete_prior": "marginal"},
        "rollout": {"steps": 3, "schedule": "strided_to_zero", "categorical_sampler": "gumbel_st",
                    "grad_checkpointing": True, "detach_intermediate": False},
        "backprop": {"mode": "every_n_steps"},
        "loss": {"valency_weight": 0.1, "isolated_weight": 0.1},
        "training": {"mode": "rollout"},
    })


def _synthetic_batch(batch_size: int, num_atoms: int, vocab: ChemVocab, device) -> Dict[str, torch.Tensor]:
    """A ragged batch of random 'molecules' -- valid tensors, not valid chemistry."""
    sizes = torch.randint(max(num_atoms - 4, 2), num_atoms + 1, (batch_size,))
    node_mask = torch.arange(num_atoms).unsqueeze(0) < sizes.unsqueeze(1)
    node_mask = node_mask.to(device)

    atom_types = torch.randint(0, vocab.num_atom_types, (batch_size, num_atoms), device=device)
    charges = torch.full((batch_size, num_atoms), vocab.charge_index[0], device=device, dtype=torch.long)
    pos = torch.randn(batch_size, num_atoms, 3, device=device) * 2.0

    # A random symmetric, diagonal-free bond matrix, sparse enough to look molecular.
    raw = torch.randint(0, vocab.num_bond_types, (batch_size, num_atoms, num_atoms), device=device)
    keep = torch.rand(batch_size, num_atoms, num_atoms, device=device) < 0.15
    bonds = torch.where(keep, raw, torch.zeros_like(raw))
    bonds = torch.triu(bonds, diagonal=1)
    bonds = bonds + bonds.transpose(1, 2)

    return {
        "atom_types": atom_types * node_mask,
        "charges": charges * node_mask,
        "pos": pos * node_mask.unsqueeze(-1),
        "bond_types": bonds,
        "node_mask": node_mask,
        "num_atoms": sizes.to(device),
    }


def _random_rotation(device) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.to(device=device, dtype=torch.float32)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic-data smoke test for the GEOM diffusion model.")
    parser.add_argument("--device", default="cpu", help="cpu | cuda | cuda:0 ...")
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--num-atoms", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    setup_logging(level="INFO")
    set_seed(args.seed, deterministic=True)
    device = torch.device(args.device)
    failures = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        if condition:
            logger.info("PASS  %s %s", name, detail)
        else:
            logger.error("FAIL  %s %s", name, detail)
            failures.append(name)

    cfg = _tiny_config()
    vocab = ChemVocab.from_config(cfg)
    size_low = max(args.num_atoms // 2, 2)
    sizes = torch.arange(size_low, args.num_atoms + 1)
    statistics = DataStatistics.from_state_dict({
        "atom_type_marginals": torch.tensor([0.7, 0.15, 0.13, 0.02]),
        "charge_marginals": torch.tensor([0.02, 0.96, 0.02]),
        "bond_type_marginals": torch.tensor([0.90, 0.07, 0.02, 0.01]),
        "num_atoms_values": sizes,
        "num_atoms_probs": torch.ones(sizes.numel()) / sizes.numel(),
    }, vocab)

    model = build_model(cfg, vocab).to(device)
    diffusion = MolecularDiffusion(cfg, vocab, statistics).to(device)
    logger.info("Denoiser parameters: %s | device: %s", f"{count_parameters(model):,}", device)

    batch = _synthetic_batch(args.batch_size, args.num_atoms, vocab, device)

    # ---------------------------------------------------------------- 1. forward shapes
    model.eval()
    t = torch.full((args.batch_size,), 50, device=device, dtype=torch.long)
    state = diffusion.q_sample(batch, t)
    with torch.no_grad():
        out = diffusion.denoise(model, state, t, None)
    b, n = args.batch_size, args.num_atoms
    check("forward shapes",
          out.atom_logits.shape == (b, n, vocab.num_atom_types)
          and out.charge_logits.shape == (b, n, vocab.num_charges)
          and out.bond_logits.shape == (b, n, n, vocab.num_bond_types)
          and out.eps_pos.shape == (b, n, 3),
          f"atoms={tuple(out.atom_logits.shape)} bonds={tuple(out.bond_logits.shape)} eps={tuple(out.eps_pos.shape)}")
    check("outputs finite", bool(torch.isfinite(out.eps_pos).all() and torch.isfinite(out.bond_logits).all()))

    # ---------------------------------------------------------------- 2. equivariance
    rot = _random_rotation(device)
    rotated = type(state)(
        pos=torch.einsum("bnj,ij->bni", state.pos, rot),
        atom_probs=state.atom_probs, charge_probs=state.charge_probs,
        bond_probs=state.bond_probs, node_mask=state.node_mask,
    ).masked()
    with torch.no_grad():
        out_rot = diffusion.denoise(model, rotated, t, None)
    expected = torch.einsum("bnj,ij->bni", out.eps_pos, rot)
    rot_err = (out_rot.eps_pos - expected).abs().max().item()
    scale = out.eps_pos.abs().max().item() + 1e-8
    check("E(3) rotation equivariance", rot_err / scale < 1e-3, f"relative error {rot_err / scale:.2e}")

    shifted = type(state)(
        pos=state.pos + torch.randn(1, 1, 3, device=device) * 5.0,
        atom_probs=state.atom_probs, charge_probs=state.charge_probs,
        bond_probs=state.bond_probs, node_mask=state.node_mask,
    ).masked()
    with torch.no_grad():
        out_shift = diffusion.denoise(model, shifted, t, None)
    shift_err = (out_shift.eps_pos - out.eps_pos).abs().max().item()
    check("translation invariance", shift_err / scale < 1e-3, f"relative error {shift_err / scale:.2e}")

    logit_sym = (out.bond_logits - out.bond_logits.transpose(1, 2)).abs().max().item()
    check("bond head is symmetric", logit_sym < 1e-4, f"max asymmetry {logit_sym:.2e}")

    # ---------------------------------------------------------------- 3. rollout + BPTT
    model.train()
    model.zero_grad(set_to_none=True)
    loss, logs, final_state = diffusion.training_losses(model, batch, None)
    check("rollout loss is finite", math.isfinite(logs["loss"]), f"loss={logs['loss']:.4f} keys={sorted(logs)}")
    loss.backward()

    grads = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
    missing = [name for name, g in grads.items() if g is None]
    nonfinite = [name for name, g in grads.items() if g is not None and not torch.isfinite(g).all()]
    total_norm = math.sqrt(sum(float(g.pow(2).sum()) for g in grads.values() if g is not None))
    check("every parameter receives a gradient", not missing,
          f"{len(grads) - len(missing)}/{len(grads)} params" + (f", missing: {missing[:3]}" if missing else ""))
    check("gradients are finite", not nonfinite, f"global grad norm {total_norm:.4f}")
    check("gradient is non-zero", total_norm > 0)

    # The coordinate track must be reached too -- a silent zero here means the geometry
    # branch is detached and only the graph heads are learning.
    coord_params = [g for name, g in grads.items() if "coord_mlp" in name and g is not None]
    coord_norm = math.sqrt(sum(float(g.pow(2).sum()) for g in coord_params))
    check("coordinate branch is in the graph", coord_norm > 0, f"coord grad norm {coord_norm:.2e}")

    # ------------------------------------------------- 3b. trajectory stays bounded at t=T
    # Regression guard: reconstructing x0 divides by sqrt(alpha_bar_t), which at t = T is a
    # ~300x amplification. Unclamped, the very first reverse step throws coordinates to
    # ~1e3 A, the run diverges, and every loss goes NaN. The zero-init coordinate head makes
    # this deterministic at step 0 (eps_pos == 0), so the check is exact, not statistical.
    model.eval()
    with torch.no_grad():
        t_max = torch.full((args.batch_size,), diffusion.num_timesteps, device=device, dtype=torch.long)
        traj = diffusion.q_sample(batch, t_max)
        start_extent = traj.pos.abs().max().item()
        peak = start_extent
        steps_to_zero = torch.linspace(diffusion.num_timesteps, 0, cfg.rollout.steps + 1).round().long()
        for i in range(cfg.rollout.steps):
            t_i = torch.full((args.batch_size,), int(steps_to_zero[i]), device=device, dtype=torch.long)
            s_i = torch.full((args.batch_size,), int(steps_to_zero[i + 1]), device=device, dtype=torch.long)
            out_i = diffusion.denoise(model, traj, t_i, None)
            traj = diffusion.reverse_step(traj, out_i, t_i, s_i, sampler="hard")
            peak = max(peak, traj.pos.abs().max().item())
    bound = diffusion.x0_clip * diffusion.pos_scale
    check("reverse trajectory stays bounded at t=T",
          math.isfinite(peak) and peak <= bound * 1.5 + 1.0,
          f"start {start_extent:.2f} A -> peak {peak:.2f} A (x0_clip={bound:g} A)")
    model.train()

    # ---------------------------------------------------------------- 4. per_step mode
    model.zero_grad(set_to_none=True)
    seen = []

    def callback(step_loss, index, is_last):
        seen.append(float(step_loss.detach()))
        step_loss.backward()

    per_step_logs, _ = diffusion.rollout_per_step(model, batch, None, callback)
    check("backprop.mode=per_step runs",
          len(seen) == cfg.rollout.steps and all(math.isfinite(v) for v in seen),
          f"{len(seen)} step losses, mean {np.mean(seen):.4f}")

    # ---------------------------------------------------------------- 5. single_step mode
    cfg.training.mode = "single_step"
    model.zero_grad(set_to_none=True)
    loss_ss, logs_ss, _ = diffusion.training_losses(model, batch, None)
    loss_ss.backward()
    check("training.mode=single_step runs", math.isfinite(logs_ss["loss"]), f"loss={logs_ss['loss']:.4f}")
    cfg.training.mode = "rollout"

    # ---------------------------------------------------------------- 6. sampling
    from inference import generate_molecules

    samples = generate_molecules(
        model, diffusion, statistics, num_samples=8, batch_size=4,
        device=device, num_steps=10, progress=False)
    check("sampling returns molecules", len(samples) == 8, f"{len(samples)} samples")
    shapes_ok = all(a.ndim == 1 and c.ndim == 1 and bd.shape == (a.shape[0], a.shape[0]) and p.shape == (a.shape[0], 3)
                    for a, c, bd, p in samples)
    check("sample array shapes are consistent", shapes_ok)

    try:
        metrics, _, _ = evaluate_molecules(samples, vocab)
        check("RDKit metrics pipeline runs", "validity" in metrics,
              f"validity={metrics['validity']:.2f} (an untrained model is expected to score ~0)")
    except ImportError as exc:
        logger.warning("SKIP  RDKit metrics (%s)", exc)

    # ---------------------------------------------------------------- summary
    if failures:
        logger.error("%d check(s) FAILED: %s", len(failures), ", ".join(failures))
        return 1
    logger.info("All smoke-test checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
