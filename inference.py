"""Sampling from a trained checkpoint.

Also exposes :func:`generate_molecules`, which :mod:`geom_diffusion.train` calls to run
validity checks during training.

Usage::

    python -m geom_diffusion.inference --checkpoint runs/geom/best.pt --num-samples 1000
    python -m geom_diffusion.inference --checkpoint runs/geom/best.pt \
        --set sampling.num_steps=250 sampling.guidance_scale=2.0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm.auto import tqdm

from .chem import ChemVocab, build_molecule, evaluate_molecules, mol_to_smiles
from .config import Config, add_config_args, load_config
from .dataset import DataStatistics
from .diffusion import MolState, MolecularDiffusion
from .model import build_model
from .utils import load_checkpoint, resolve_device, set_seed, setup_logging

logger = logging.getLogger(__name__)

Sample = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


# --------------------------------------------------------------------------------------
# Sampling helpers
# --------------------------------------------------------------------------------------


def make_node_mask(num_atoms: Sequence[int], device: torch.device) -> torch.Tensor:
    """Build a ``[B, N_max]`` boolean mask for a list of molecule sizes."""
    sizes = torch.as_tensor(list(num_atoms), dtype=torch.long)
    max_atoms = int(sizes.max().item())
    ar = torch.arange(max_atoms, device=device).unsqueeze(0)
    return ar < sizes.to(device).unsqueeze(1)


def state_to_samples(state: MolState) -> List[Sample]:
    """Strip padding and return per-molecule numpy arrays."""
    hard = state.hard_indices()
    node_mask = hard["node_mask"].cpu().numpy()
    atom_types = hard["atom_types"].cpu().numpy()
    charges = hard["charges"].cpu().numpy()
    bonds = hard["bond_types"].cpu().numpy()
    pos = hard["pos"].float().cpu().numpy()

    samples: List[Sample] = []
    for b in range(node_mask.shape[0]):
        keep = node_mask[b]
        n = int(keep.sum())
        if n == 0:
            continue
        idx = np.nonzero(keep)[0]
        samples.append((
            atom_types[b][idx],
            charges[b][idx],
            bonds[b][np.ix_(idx, idx)],
            pos[b][idx],
        ))
    return samples


@torch.no_grad()
def generate_molecules(
    model: torch.nn.Module,
    diffusion: MolecularDiffusion,
    statistics: DataStatistics,
    num_samples: int,
    batch_size: int,
    device: torch.device,
    num_steps: Optional[int] = None,
    cond: Optional[torch.Tensor] = None,
    guidance_scale: float = 1.0,
    fixed_num_atoms: Optional[int] = None,
    progress: bool = True,
    generator: Optional[torch.Generator] = None,
) -> List[Sample]:
    """Draw ``num_samples`` molecules, batching sizes together for efficiency."""
    model.eval()
    samples: List[Sample] = []

    bar = tqdm(total=num_samples, desc="generate", unit="mol", disable=not progress, dynamic_ncols=True)
    try:
        while len(samples) < num_samples:
            current = min(batch_size, num_samples - len(samples))
            if fixed_num_atoms is not None:
                sizes = [int(fixed_num_atoms)] * current
            else:
                sizes = statistics.sample_num_atoms(current, generator=generator).tolist()

            node_mask = make_node_mask(sizes, device)
            batch_cond = None
            if cond is not None:
                batch_cond = cond[: current].to(device) if cond.shape[0] >= current else \
                    cond[:1].expand(current, -1).to(device)

            state, _ = diffusion.sample(
                model, node_mask,
                num_steps=num_steps,
                cond=batch_cond,
                guidance_scale=guidance_scale,
                progress=False,
                generator=generator,
            )
            new_samples = state_to_samples(state)
            samples.extend(new_samples)
            bar.update(len(new_samples))
    finally:
        bar.close()

    return samples[:num_samples]


def write_outputs(
    samples: Sequence[Sample],
    vocab: ChemVocab,
    output_dir: str,
    write_sdf: bool = True,
) -> Dict[str, Any]:
    """Write valid molecules to ``samples.sdf`` / ``samples.smi`` and return counts."""
    os.makedirs(output_dir, exist_ok=True)
    smiles_path = os.path.join(output_dir, "samples.smi")
    sdf_path = os.path.join(output_dir, "samples.sdf")

    writer = None
    if write_sdf:
        try:
            from rdkit import Chem

            writer = Chem.SDWriter(sdf_path)
        except Exception as exc:
            logger.warning("Could not open SDF writer (%s); writing SMILES only.", exc)
            writer = None

    written = 0
    with open(smiles_path, "w") as handle:
        for atom_types, charges, bonds, pos in samples:
            mol = build_molecule(atom_types, charges, bonds, vocab, positions=pos, sanitize=True)
            if mol is None:
                continue
            smiles = mol_to_smiles(mol)
            if not smiles:
                continue
            handle.write(smiles + "\n")
            if writer is not None:
                try:
                    writer.write(mol)
                except Exception:
                    pass
            written += 1
    if writer is not None:
        writer.close()

    logger.info("Wrote %d valid molecules to %s", written, output_dir)
    return {"num_written": written, "smiles_path": smiles_path, "sdf_path": sdf_path if writer else None}


# --------------------------------------------------------------------------------------
# Checkpoint loading
# --------------------------------------------------------------------------------------


def load_for_inference(checkpoint_path: str, device: torch.device, overrides: Optional[Sequence[str]] = None,
                       use_ema: bool = True) -> Tuple[torch.nn.Module, MolecularDiffusion, DataStatistics, ChemVocab, Config]:
    """Rebuild model + diffusion from a checkpoint, without needing the data cache."""
    payload = load_checkpoint(checkpoint_path, map_location=device)
    cfg: Config = payload["config"] if isinstance(payload.get("config"), Config) else Config(payload["config"])
    for override in overrides or []:
        key, _, value = override.partition("=")
        import yaml

        cfg.set_path(key.strip(), yaml.safe_load(value.strip()))

    vocab = ChemVocab.from_config(cfg)
    statistics = DataStatistics.from_state_dict(payload["statistics"], vocab)

    model = build_model(cfg, vocab).to(device)
    state_dict = payload["model"]
    if use_ema and payload.get("ema") is not None:
        shadow = payload["ema"]["shadow"]
        missing = [k for k in state_dict if k not in shadow]
        state_dict = {**state_dict, **shadow}
        if missing:
            logger.debug("EMA has no entry for %d buffers/params; kept raw weights.", len(missing))
        logger.info("Loaded EMA weights.")
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    diffusion = MolecularDiffusion(cfg, vocab, statistics).to(device)
    logger.info("Loaded checkpoint from %s (epoch %s, step %s)",
                checkpoint_path, payload.get("epoch", "?"), payload.get("global_step", "?"))
    return model, diffusion, statistics, vocab, cfg


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Sample molecules from a trained diffusion checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a .pt checkpoint.")
    parser.add_argument("--output-dir", type=str, default=None, help="Where to write samples (default: <ckpt>/samples).")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-atoms", type=int, default=None, help="Force every molecule to this size.")
    parser.add_argument("--no-ema", action="store_true", help="Use raw weights instead of the EMA shadow.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", type=str, default=None, help="Unused; config is read from the checkpoint.")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY.PATH=VALUE")
    args = parser.parse_args(argv)

    setup_logging(level="INFO")
    device = resolve_device("auto")

    model, diffusion, statistics, vocab, cfg = load_for_inference(
        args.checkpoint, device, overrides=args.overrides, use_ema=not args.no_ema)

    sampling_cfg = cfg.get("sampling", {})
    seed = args.seed if args.seed is not None else int(sampling_cfg.get("seed", 0))
    set_seed(seed)

    num_samples = int(args.num_samples or sampling_cfg.get("num_samples", 1000))
    batch_size = int(args.batch_size or sampling_cfg.get("batch_size", 64))
    num_steps = sampling_cfg.get("num_steps", None)
    guidance_scale = float(sampling_cfg.get("guidance_scale", 1.0))

    output_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "samples")

    logger.info("Sampling %d molecules (batch=%d, steps=%s) on %s",
                num_samples, batch_size, num_steps or diffusion.num_timesteps, device)

    samples = generate_molecules(
        model, diffusion, statistics,
        num_samples=num_samples,
        batch_size=batch_size,
        device=device,
        num_steps=num_steps,
        guidance_scale=guidance_scale,
        fixed_num_atoms=args.num_atoms,
        progress=True,
    )

    metrics, smiles, _ = evaluate_molecules(samples, vocab)
    logger.info("validity=%.4f uniqueness=%.4f connectivity=%.4f (%d/%d valid)",
                metrics["validity"], metrics["uniqueness"], metrics["connectivity"],
                int(metrics["num_valid"]), int(metrics["num_generated"]))

    info = write_outputs(samples, vocab, output_dir)
    with open(os.path.join(output_dir, "metrics.json"), "w") as handle:
        json.dump({**metrics, **{k: v for k, v in info.items() if isinstance(v, (int, str, float))}}, handle, indent=2)


if __name__ == "__main__":
    main()
