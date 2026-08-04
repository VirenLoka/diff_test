"""Training entry point.

Two things here are non-standard for a diffusion model and worth calling out:

**Multi-step rollout with a single backward pass.** With ``training.mode: rollout`` and
``backprop.mode: every_n_steps`` (both defaults), each optimizer step unrolls
``rollout.steps`` reverse diffusion steps with the autograd graph kept live across all of
them, then backpropagates once through the entire chain. Gradients from the terminal
chemistry penalty therefore reach every step of the trajectory, which is what pushes the
denoiser toward trajectories that *land on* a chemically valid molecule rather than ones
that merely denoise well locally. ``backprop.mode: per_step`` is the cheaper fallback.

**Gradient checkpointing inside the rollout.** Keeping ``n`` full transformer forwards
live is what makes this memory hungry, so each step's forward is recomputed during the
backward pass instead of being stored (``rollout.grad_checkpointing``).

Usage::

    python -m geom_diffusion.train --config geom_diffusion/configs/default.yaml
    python -m geom_diffusion.train --set backprop.mode=per_step rollout.steps=3
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from typing import Any, Dict, Optional

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm.auto import tqdm

from .chem import ChemVocab, evaluate_molecules
from .config import Config, add_config_args, load_config
from .dataset import build_dataloaders, move_batch, normalize_conditioning
from .diffusion import MolecularDiffusion
from .model import build_model
from .utils import (
    EMA,
    MetricDict,
    MetricTracker,
    build_lr_lambda,
    count_parameters,
    load_checkpoint,
    resolve_amp_dtype,
    resolve_device,
    save_checkpoint,
    set_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------


class Trainer:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        train_cfg = cfg.training

        self.run_dir = os.path.abspath(os.path.expanduser(
            os.path.join(cfg.logging.get("dir", "runs"), cfg.logging.get("run_name", "geom_diffusion"))))
        os.makedirs(self.run_dir, exist_ok=True)
        setup_logging(self.run_dir, level=cfg.logging.get("level", "INFO"), filename="train.log")

        set_seed(int(train_cfg.get("seed", 0)), deterministic=bool(train_cfg.get("deterministic", False)))
        self.device = resolve_device(str(train_cfg.get("device", "auto")))
        self.amp_dtype = resolve_amp_dtype(train_cfg.get("amp", "bf16"))

        logger.info("Run directory: %s", self.run_dir)
        logger.info("Device: %s | AMP: %s", self.device, self.amp_dtype or "off")
        cfg.dump(os.path.join(self.run_dir, "config.yaml"))

        # --- data ---
        self.vocab = ChemVocab.from_config(cfg)
        self.loaders, self.datasets, self.statistics = build_dataloaders(cfg, self.vocab)
        self.train_loader = self.loaders["train"]
        self.val_loader = self.loaders.get("val")

        # --- model + process ---
        self.model = build_model(cfg, self.vocab).to(self.device)
        self.diffusion = MolecularDiffusion(cfg, self.vocab, self.statistics).to(self.device)
        logger.info("Denoiser parameters: %s", f"{count_parameters(self.model):,}")
        logger.info("Diffusion: T=%d schedule=%s prior=%s",
                    self.diffusion.num_timesteps,
                    cfg.diffusion.get("schedule", "cosine"),
                    cfg.diffusion.get("discrete_prior", "marginal"))

        self.backprop_mode = str(cfg.get("backprop", {}).get("mode", "every_n_steps"))
        if self.backprop_mode not in ("every_n_steps", "per_step"):
            raise ValueError(f"backprop.mode must be 'every_n_steps' or 'per_step', got {self.backprop_mode!r}")
        if str(train_cfg.get("mode", "rollout")) == "rollout":
            roll_cfg = cfg.get("rollout", {})
            logger.info("Training mode: rollout | %d steps | backprop=%s | schedule=%s",
                        int(roll_cfg.get("steps", 5)), self.backprop_mode,
                        roll_cfg.get("schedule", "strided_to_zero"))
        else:
            logger.info("Training mode: single_step (standard DDPM objective)")

        # --- optimisation ---
        self.epochs = int(train_cfg.get("epochs", 100))
        self.accum_steps = max(int(train_cfg.get("gradient_accumulation_steps", 1)), 1)
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(train_cfg.get("learning_rate", 2e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 1e-12)),
            betas=tuple(train_cfg.get("betas", [0.9, 0.999])),
            eps=float(train_cfg.get("adam_eps", 1e-8)),
        )
        steps_per_epoch = max(len(self.train_loader) // self.accum_steps, 1)
        if self.backprop_mode == "per_step" and str(train_cfg.get("mode", "rollout")) == "rollout":
            # per_step takes one optimizer step per *reverse* step, not per batch.
            steps_per_epoch = max(len(self.train_loader), 1) * int(cfg.get("rollout", {}).get("steps", 5))
        self.total_steps = steps_per_epoch * self.epochs
        self.scheduler = LambdaLR(self.optimizer, build_lr_lambda(
            warmup_steps=int(train_cfg.get("warmup_steps", 1000)),
            total_steps=self.total_steps,
            schedule=str(train_cfg.get("lr_schedule", "cosine")),
            min_lr_ratio=float(train_cfg.get("min_lr_ratio", 0.05)),
        ))
        self.scaler = torch.amp.GradScaler(
            device=self.device.type, enabled=(self.amp_dtype == torch.float16))

        self.ema: Optional[EMA] = None
        if bool(train_cfg.get("ema", True)):
            self.ema = EMA(self.model, decay=float(train_cfg.get("ema_decay", 0.999)))

        self.tracker = MetricTracker(cfg, self.run_dir)
        self.global_step = 0
        self.start_epoch = 0
        self.best_metric = math.inf

        if train_cfg.get("resume"):
            self._resume(str(train_cfg["resume"]))

        self._train_smiles: Optional[set] = None

    # ----------------------------------------------------------------------------------
    # Checkpointing
    # ----------------------------------------------------------------------------------

    def _checkpoint_payload(self, epoch: int) -> Dict[str, Any]:
        return {
            "config": self.cfg,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "statistics": self.statistics.state_dict(),
            "epoch": epoch,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
        }

    def _resume(self, path: str) -> None:
        if not os.path.exists(path):
            logger.warning("training.resume points at %s, which does not exist. Starting fresh.", path)
            return
        payload = load_checkpoint(path, map_location=self.device)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        if payload.get("scaler"):
            self.scaler.load_state_dict(payload["scaler"])
        if self.ema is not None and payload.get("ema"):
            self.ema.load_state_dict(payload["ema"])
        self.global_step = int(payload.get("global_step", 0))
        self.start_epoch = int(payload.get("epoch", 0)) + 1
        self.best_metric = float(payload.get("best_metric", math.inf))
        logger.info("Resumed from %s at epoch %d (step %d)", path, self.start_epoch, self.global_step)

    # ----------------------------------------------------------------------------------
    # One optimizer update
    # ----------------------------------------------------------------------------------

    def _autocast(self):
        return torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                                  enabled=self.amp_dtype is not None)

    def _clip_and_step(self) -> float:
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip).item() \
            if self.grad_clip > 0 else 0.0
        if self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return grad_norm

    def _update_every_n_steps(self, batch, cond, is_accum_boundary: bool) -> Dict[str, float]:
        """Default path: unroll the whole rollout, then a single backward through it."""
        with self._autocast():
            loss, logs, _ = self.diffusion.training_losses(self.model, batch, cond)
        self.scaler.scale(loss / self.accum_steps).backward()

        if is_accum_boundary:
            logs["grad_norm"] = self._clip_and_step()
            self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.model)
            self.global_step += 1
        return logs

    def _update_per_step(self, batch, cond) -> Dict[str, float]:
        """Fallback path: one backward + optimizer step per reverse step."""

        def step_callback(loss: torch.Tensor, index: int, is_last: bool) -> None:
            # backward() must run outside autocast, and the rollout body is inside it.
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                self.scaler.scale(loss).backward()
                self._clip_and_step()
            self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.model)
            self.global_step += 1

        with self._autocast():
            logs, _ = self.diffusion.rollout_per_step(self.model, batch, cond, step_callback)
        return logs

    # ----------------------------------------------------------------------------------
    # Epoch loops
    # ----------------------------------------------------------------------------------

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        meters = MetricDict()
        self.optimizer.zero_grad(set_to_none=True)

        num_batches = len(self.train_loader)
        bar = tqdm(self.train_loader, desc=f"epoch {epoch + 1}/{self.epochs} [train]",
                   dynamic_ncols=True, leave=False)
        log_every = int(self.cfg.logging.get("log_every_steps", 50))

        for i, batch in enumerate(bar):
            batch = move_batch(batch, self.device)
            cond = normalize_conditioning(batch, self.statistics)

            if self.backprop_mode == "per_step" and str(self.cfg.training.get("mode", "rollout")) == "rollout":
                logs = self._update_per_step(batch, cond)
            else:
                is_boundary = ((i + 1) % self.accum_steps == 0) or (i + 1 == num_batches)
                logs = self._update_every_n_steps(batch, cond, is_boundary)

            meters.update(logs, n=batch["pos"].shape[0])
            bar.set_postfix(
                loss=f"{logs.get('loss', 0.0):.4f}",
                bond=f"{logs.get('bond_ce', 0.0):.3f}",
                pos=f"{logs.get('pos_mse', 0.0):.3f}",
                val=f"{logs.get('valency', 0.0):.3f}",
                lr=f"{self.scheduler.get_last_lr()[0]:.2e}",
                refresh=False,
            )
            if self.global_step % log_every == 0 and self.global_step > 0:
                self.tracker.log({**logs, "lr": self.scheduler.get_last_lr()[0]}, self.global_step, prefix="train/")

        bar.close()
        return meters.averages()

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        if self.val_loader is None:
            return {}
        self.model.eval()
        if self.ema is not None:
            self.ema.apply_to(self.model)
        meters = MetricDict()

        max_batches = int(self.cfg.training.get("max_val_batches", 0)) or len(self.val_loader)
        bar = tqdm(self.val_loader, desc=f"epoch {epoch + 1}/{self.epochs} [val]",
                   total=min(max_batches, len(self.val_loader)), dynamic_ncols=True, leave=False)
        try:
            for i, batch in enumerate(bar):
                if i >= max_batches:
                    break
                batch = move_batch(batch, self.device)
                cond = normalize_conditioning(batch, self.statistics)
                with self._autocast():
                    _, logs, _ = self.diffusion.training_losses(self.model, batch, cond)
                meters.update(logs, n=batch["pos"].shape[0])
                bar.set_postfix(loss=f"{logs.get('loss', 0.0):.4f}", refresh=False)
        finally:
            bar.close()
            if self.ema is not None:
                self.ema.restore(self.model)
        return meters.averages()

    def sample_and_score(self, epoch: int) -> Dict[str, float]:
        """Generate a small batch and report RDKit validity / uniqueness / novelty."""
        from .inference import generate_molecules

        num_samples = int(self.cfg.training.get("num_eval_samples", 128))
        if num_samples <= 0:
            return {}

        if self.ema is not None:
            self.ema.apply_to(self.model)
        try:
            samples = generate_molecules(
                self.model, self.diffusion, self.statistics,
                num_samples=num_samples,
                batch_size=int(self.cfg.training.get("eval_batch_size", 64)),
                device=self.device,
                num_steps=self.cfg.get("sampling", {}).get("num_steps", None),
                progress=True,
            )
            if self._train_smiles is None and bool(self.cfg.training.get("compute_novelty", True)):
                logger.info("Loading training SMILES for the novelty metric ...")
                self._train_smiles = self.datasets["train"].unique_smiles()
            metrics, _, _ = evaluate_molecules(samples, self.vocab, training_smiles=self._train_smiles)
        except ImportError as exc:
            logger.warning("Skipping sample metrics: %s", exc)
            return {}
        except Exception as exc:
            logger.warning("Sample evaluation failed at epoch %d: %s", epoch + 1, exc)
            return {}
        finally:
            if self.ema is not None:
                self.ema.restore(self.model)
        return metrics

    # ----------------------------------------------------------------------------------
    # Driver
    # ----------------------------------------------------------------------------------

    def fit(self) -> None:
        sample_every = int(self.cfg.training.get("sample_every_epochs", 5))
        save_every = int(self.cfg.training.get("save_every_epochs", 1))
        monitor = str(self.cfg.training.get("monitor", "loss"))

        logger.info("Training for %d epochs (%d optimizer steps planned)", self.epochs, self.total_steps)
        epoch_bar = tqdm(range(self.start_epoch, self.epochs), desc="training", unit="epoch",
                         initial=self.start_epoch, total=self.epochs, dynamic_ncols=True)

        for epoch in epoch_bar:
            started = time.perf_counter()
            train_metrics = self.train_epoch(epoch)
            self.tracker.log(train_metrics, self.global_step, prefix="train_epoch/")

            val_metrics = self.validate(epoch)
            if val_metrics:
                self.tracker.log(val_metrics, self.global_step, prefix="val/")

            sample_metrics: Dict[str, float] = {}
            if sample_every > 0 and (epoch + 1) % sample_every == 0:
                sample_metrics = self.sample_and_score(epoch)
                if sample_metrics:
                    self.tracker.log(sample_metrics, self.global_step, prefix="sample/")

            elapsed = time.perf_counter() - started
            logger.info(
                "epoch %d/%d (%.1fs) | train loss %.4f | val loss %s | validity %s",
                epoch + 1, self.epochs, elapsed,
                train_metrics.get("loss", float("nan")),
                f"{val_metrics.get('loss'):.4f}" if val_metrics.get("loss") is not None else "n/a",
                f"{sample_metrics.get('validity'):.3f}" if sample_metrics.get("validity") is not None else "n/a",
            )
            epoch_bar.set_postfix(train=f"{train_metrics.get('loss', 0.0):.4f}",
                                  val=f"{val_metrics.get('loss', float('nan')):.4f}", refresh=False)

            current = val_metrics.get(monitor, train_metrics.get(monitor, math.inf))
            if save_every > 0 and (epoch + 1) % save_every == 0:
                save_checkpoint(os.path.join(self.run_dir, "last.pt"), self._checkpoint_payload(epoch))
            if current < self.best_metric:
                self.best_metric = current
                save_checkpoint(os.path.join(self.run_dir, "best.pt"), self._checkpoint_payload(epoch))

            with open(os.path.join(self.run_dir, "history.jsonl"), "a") as handle:
                handle.write(json.dumps({
                    "epoch": epoch + 1, "global_step": self.global_step, "seconds": elapsed,
                    "train": train_metrics, "val": val_metrics, "sample": sample_metrics,
                }) + "\n")

        epoch_bar.close()
        save_checkpoint(os.path.join(self.run_dir, "last.pt"), self._checkpoint_payload(self.epochs - 1))
        self.tracker.close()
        logger.info("Training complete. Best %s = %.4f", monitor, self.best_metric)


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Train the GEOM joint 3D+graph diffusion model.")
    add_config_args(parser)
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    Trainer(cfg).fit()


if __name__ == "__main__":
    main()
