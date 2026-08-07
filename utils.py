"""Logging, seeding, EMA, checkpointing and LR scheduling helpers."""

from __future__ import annotations

import csv
import logging
import math
import os
import random
import sys
import time
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_dir: Optional[str] = None, level: str = "INFO", filename: str = "run.log") -> logging.Logger:
    """Configure the root logger for console + optional file output.

    Uses ``tqdm.write`` under the hood so log lines never smear an active progress bar.
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console = _TqdmLoggingHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(os.path.join(log_dir, filename))
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    # RDKit and matplotlib are chatty at DEBUG level.
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    return root


class _TqdmLoggingHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover - IO wrapper
        try:
            from tqdm.auto import tqdm

            tqdm.write(self.format(record), file=sys.stderr)
        except Exception:
            sys.stderr.write(self.format(record) + "\n")


class CSVLogger:
    """Append-only metrics CSV; the header is inferred from the first row."""

    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._fieldnames: Optional[list] = None
        if os.path.exists(path):
            try:
                with open(path, newline="") as handle:
                    reader = csv.reader(handle)
                    self._fieldnames = next(reader, None)
            except Exception:
                self._fieldnames = None

    def log(self, row: Dict[str, Any]) -> None:
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
            with open(self.path, "w", newline="") as handle:
                csv.writer(handle).writerow(self._fieldnames)
        # Columns absent from this row stay blank; keys not in the header are dropped, so
        # the file remains readable even as the logged metric set changes mid-run.
        with open(self.path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames, extrasaction="ignore")
            writer.writerow({key: row.get(key, "") for key in self._fieldnames})


class MetricTracker:
    """Experiment-tracker facade over TensorBoard / Weights & Biases / CSV.

    All three backends are optional and import-guarded so training never hard-fails on a
    missing tracker dependency.
    """

    def __init__(self, cfg, run_dir: str) -> None:
        log_cfg = cfg.get("logging", {})
        self.run_dir = run_dir
        self.writer = None
        self.wandb = None
        self.csv = CSVLogger(os.path.join(run_dir, log_cfg.get("csv_name", "metrics.csv")))

        if log_cfg.get("tensorboard", True):
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(os.path.join(run_dir, "tb"))
            except Exception as exc:
                logger.warning("TensorBoard disabled (%s)", exc)

        if log_cfg.get("wandb", False):
            try:
                import wandb

                wandb.init(
                    project=log_cfg.get("wandb_project", "geom-diffusion"),
                    name=log_cfg.get("run_name") or os.path.basename(run_dir),
                    dir=run_dir,
                    config=cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg),
                )
                self.wandb = wandb
            except Exception as exc:
                logger.warning("Weights & Biases disabled (%s)", exc)

    def log(self, metrics: Dict[str, Any], step: int, prefix: str = "") -> None:
        tagged = {f"{prefix}{key}": value for key, value in metrics.items()}
        if self.writer is not None:
            for key, value in tagged.items():
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    self.writer.add_scalar(key, float(value), step)
        if self.wandb is not None:
            self.wandb.log(tagged, step=step)
        self.csv.log({"step": step, **tagged})

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        if self.wandb is not None:
            self.wandb.finish()


class AverageMeter:
    """Running mean of a scalar, reset per epoch."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0
        self.skipped = 0

    def update(self, value: float, n: int = 1) -> None:
        if value is None or not math.isfinite(float(value)):
            self.skipped += 1
            return
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        # Averaging over zero finite samples means *everything* was NaN/inf. Reporting 0.0
        # there reads as a perfect score and hides a dead run, so surface the NaN instead.
        if self.count:
            return self.total / self.count
        return float("nan") if self.skipped else 0.0


class MetricDict:
    """A dict of :class:`AverageMeter`, created on demand."""

    def __init__(self) -> None:
        self._meters: Dict[str, AverageMeter] = {}

    def update(self, values: Dict[str, Any], n: int = 1) -> None:
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().item() if value.numel() == 1 else value.detach().mean().item()
            if not isinstance(value, (int, float)):
                continue
            self._meters.setdefault(key, AverageMeter()).update(float(value), n)

    def averages(self) -> Dict[str, float]:
        return {key: meter.avg for key, meter in self._meters.items()}

    @property
    def nonfinite(self) -> int:
        """How many non-finite ``loss`` values were dropped this epoch."""
        meter = self._meters.get("loss")
        return meter.skipped if meter is not None else 0

    def reset(self) -> None:
        for meter in self._meters.values():
            meter.reset()


# --------------------------------------------------------------------------------------
# Reproducibility & devices
# --------------------------------------------------------------------------------------


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def resolve_device(spec: str = "auto") -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp_dtype(name: str) -> Optional[torch.dtype]:
    mapping = {"bf16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16,
               "bfloat16": torch.bfloat16, "none": None, "fp32": None, "off": None}
    key = str(name).lower()
    if key not in mapping:
        raise ValueError(f"Unknown amp dtype {name!r}; expected one of {sorted(mapping)}")
    return mapping[key]


def count_parameters(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# --------------------------------------------------------------------------------------
# EMA
# --------------------------------------------------------------------------------------


class EMA:
    """Exponential moving average of model parameters, kept on the model's device."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = {name: param.detach().clone() for name, param in model.named_parameters() if param.requires_grad}
        self.backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            shadow = self.shadow.get(name)
            if shadow is None:
                self.shadow[name] = param.detach().clone()
            else:
                shadow.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module) -> None:
        """Swap EMA weights in, stashing the live ones for :meth:`restore`."""
        self.backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = state.get("decay", self.decay)
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}


# --------------------------------------------------------------------------------------
# Optimisation schedule
# --------------------------------------------------------------------------------------


def build_lr_lambda(warmup_steps: int, total_steps: int, schedule: str = "cosine", min_lr_ratio: float = 0.05):
    """Return an LR multiplier function for ``LambdaLR``."""
    warmup_steps = max(int(warmup_steps), 0)
    total_steps = max(int(total_steps), warmup_steps + 1)

    def lr_lambda(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        if schedule == "constant":
            return 1.0
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        if schedule == "linear":
            factor = 1.0 - progress
        elif schedule == "cosine":
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            raise ValueError(f"Unknown lr schedule {schedule!r}")
        return min_lr_ratio + (1.0 - min_lr_ratio) * factor

    return lr_lambda


# --------------------------------------------------------------------------------------
# Checkpointing
# --------------------------------------------------------------------------------------


def save_checkpoint(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)  # atomic, so an interrupted save never corrupts the file
    logger.info("Saved checkpoint -> %s", path)


def load_checkpoint(path: str, map_location: Any = "cpu") -> Dict[str, Any]:
    # weights_only=False: our checkpoints carry the Config object alongside the tensors.
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # torch < 2.0 has no weights_only kwarg
        return torch.load(path, map_location=map_location)


class Timer:
    """Context manager returning elapsed wall-clock seconds."""

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self.start
