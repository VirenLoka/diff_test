"""Dataset, dense collation and dataset statistics for the preprocessed GEOM cache.

Batches are dense and padded rather than sparse: the denoiser is a full graph-attention
transformer that already attends over every atom pair, and a dense ``[B, N, N, ...]``
bond tensor is exactly what the discrete bond diffusion needs. That also keeps the whole
package free of a ``torch_geometric`` dependency.

Run :mod:`geom_diffusion.preprocess` first to build the cache this module reads.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .chem import ChemVocab

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


class DataStatistics:
    """Marginal distributions and size histogram produced by preprocessing.

    The marginals double as the limit distribution of the discrete diffusion: noising all
    the way to ``t = T`` lands on the dataset marginals rather than on uniform noise,
    which is a much better starting point for sampling.
    """

    def __init__(self, cache_dir: str, vocab: ChemVocab) -> None:
        self.cache_dir = cache_dir
        self.vocab = vocab
        stats_path = os.path.join(cache_dir, "statistics.json")
        if os.path.exists(stats_path):
            with open(stats_path) as handle:
                raw = json.load(handle)
        else:
            logger.warning("No statistics.json in %s; falling back to uniform marginals.", cache_dir)
            raw = {}

        self.atom_type_marginals = self._as_tensor(
            raw.get("atom_type_marginals"), vocab.num_atom_types)
        self.charge_marginals = self._as_tensor(
            raw.get("charge_marginals"), vocab.num_charges)
        self.bond_type_marginals = self._as_tensor(
            raw.get("bond_type_marginals"), vocab.num_bond_types)

        sizes = raw.get("num_atoms_values")
        probs = raw.get("num_atoms_probs")
        if sizes and probs:
            self.num_atoms_values = torch.tensor(sizes, dtype=torch.long)
            self.num_atoms_probs = torch.tensor(probs, dtype=torch.float32)
            self.num_atoms_probs = self.num_atoms_probs / self.num_atoms_probs.sum()
        else:
            self.num_atoms_values = torch.arange(2, 65, dtype=torch.long)
            self.num_atoms_probs = torch.full((self.num_atoms_values.numel(),), 1.0 / self.num_atoms_values.numel())

        self.property_mean: Optional[torch.Tensor] = None
        self.property_std: Optional[torch.Tensor] = None

    @staticmethod
    def _as_tensor(values: Optional[Sequence[float]], expected: int) -> torch.Tensor:
        if not values or len(values) != expected:
            return torch.full((expected,), 1.0 / expected, dtype=torch.float32)
        tensor = torch.tensor(values, dtype=torch.float32).clamp_min(1e-8)
        return tensor / tensor.sum()

    @property
    def max_num_atoms(self) -> int:
        return int(self.num_atoms_values.max().item())

    def sample_num_atoms(self, n: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Draw molecule sizes from the empirical training histogram."""
        idx = torch.multinomial(self.num_atoms_probs, n, replacement=True, generator=generator)
        return self.num_atoms_values[idx]

    def set_property_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.property_mean = mean
        self.property_std = std.clamp_min(1e-6)

    # -- checkpoint round-trip ---------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        """Everything sampling needs, so inference never has to touch the data cache."""
        return {
            "atom_type_marginals": self.atom_type_marginals,
            "charge_marginals": self.charge_marginals,
            "bond_type_marginals": self.bond_type_marginals,
            "num_atoms_values": self.num_atoms_values,
            "num_atoms_probs": self.num_atoms_probs,
            "property_mean": self.property_mean,
            "property_std": self.property_std,
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any], vocab: ChemVocab) -> "DataStatistics":
        obj = cls.__new__(cls)
        obj.cache_dir = ""
        obj.vocab = vocab
        obj.atom_type_marginals = state["atom_type_marginals"].float()
        obj.charge_marginals = state["charge_marginals"].float()
        obj.bond_type_marginals = state["bond_type_marginals"].float()
        obj.num_atoms_values = state["num_atoms_values"].long()
        obj.num_atoms_probs = state["num_atoms_probs"].float()
        obj.property_mean = state.get("property_mean")
        obj.property_std = state.get("property_std")
        return obj

    def describe(self) -> str:
        pairs = ", ".join(
            f"{sym}={p:.3f}" for sym, p in zip(self.vocab.atom_types, self.atom_type_marginals.tolist()))
        bonds = ", ".join(
            f"{name}={p:.4f}" for name, p in zip(self.vocab.bond_types, self.bond_type_marginals.tolist()))
        return (f"atom marginals: {pairs}\n  bond marginals: {bonds}\n  "
                f"sizes: {int(self.num_atoms_values.min())}..{self.max_num_atoms}")


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------


class GeomDataset(Dataset):
    """Random access over one split of the preprocessed cache.

    Memmaps are opened lazily and per-process, so ``num_workers > 0`` with ``fork`` does
    not inherit (and corrupt) file handles from the parent.
    """

    def __init__(
        self,
        cache_dir: str,
        split: str,
        vocab: ChemVocab,
        conditioning_properties: Optional[Sequence[str]] = None,
        random_rotation: bool = False,
        max_atoms: Optional[int] = None,
    ) -> None:
        self.cache_dir = os.path.abspath(os.path.expanduser(cache_dir))
        self.split = split
        self.vocab = vocab
        self.random_rotation = random_rotation

        meta_path = os.path.join(self.cache_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"No preprocessed cache at {self.cache_dir}. Run:\n"
                f"  python -m geom_diffusion.preprocess --config <your-config>.yaml"
            )
        with open(meta_path) as handle:
            self.meta = json.load(handle)

        self._check_vocab_compatibility()

        split_meta = self.meta["splits"].get(split)
        if split_meta is None:
            raise KeyError(f"Split {split!r} not found in cache; available: {sorted(self.meta['splits'])}")
        self.num_records = int(split_meta["num_records"])
        self.num_atoms_total = int(split_meta["num_atoms_total"])
        self.num_bonds_total = int(split_meta["num_bonds_total"])
        self.property_names: List[str] = list(self.meta.get("property_names", []))
        self.max_atoms = int(max_atoms or self.meta.get("max_atoms", 72))

        self.property_indices: List[int] = []
        for name in conditioning_properties or []:
            if name not in self.property_names:
                raise ValueError(
                    f"Conditioning property {name!r} was not stored during preprocessing; "
                    f"available: {self.property_names}")
            self.property_indices.append(self.property_names.index(name))

        self._root = os.path.join(self.cache_dir, split)
        self._arrays: Optional[Dict[str, np.ndarray]] = None
        self._owner_pid: Optional[int] = None
        self._smiles: Optional[List[str]] = None

    # -- lazy memmaps ------------------------------------------------------------------
    def _check_vocab_compatibility(self) -> None:
        cached_atoms = self.meta.get("atom_types")
        if cached_atoms is not None and list(cached_atoms) != list(self.vocab.atom_types):
            raise ValueError(
                "Cache/config mismatch on data.atom_types.\n"
                f"  cache : {cached_atoms}\n  config: {self.vocab.atom_types}\n"
                "Rebuild the cache with data.overwrite_cache=true or align the config.")
        cached_bonds = self.meta.get("bond_types")
        if cached_bonds is not None and list(cached_bonds) != list(self.vocab.bond_types):
            raise ValueError(
                "Cache/config mismatch on data.kekulize (bond vocabulary differs).\n"
                f"  cache : {cached_bonds}\n  config: {self.vocab.bond_types}")

    def _open(self) -> Dict[str, np.ndarray]:
        pid = os.getpid()
        if self._arrays is not None and self._owner_pid == pid:
            return self._arrays

        def _memmap(name: str, dtype: str, count: int, trailing: Tuple[int, ...]) -> np.ndarray:
            path = os.path.join(self._root, f"{name}.bin")
            shape = (count,) + trailing
            if count == 0:
                return np.zeros(shape, dtype=dtype)
            return np.memmap(path, dtype=dtype, mode="r", shape=shape)

        arrays = {
            "atom_ptr": np.fromfile(os.path.join(self._root, "atom_ptr.bin"), dtype=np.int64),
            "bond_ptr": np.fromfile(os.path.join(self._root, "bond_ptr.bin"), dtype=np.int64),
            "atom_type": _memmap("atom_type", "int8", self.num_atoms_total, ()),
            "charge": _memmap("charge", "int8", self.num_atoms_total, ()),
            "pos": _memmap("pos", "float32", self.num_atoms_total, (3,)),
            "bond_index": _memmap("bond_index", "int16", self.num_bonds_total, (2,)),
            "bond_type": _memmap("bond_type", "int8", self.num_bonds_total, ()),
            "props": _memmap("props", "float32", self.num_records, (len(self.property_names),)),
        }
        self._arrays = arrays
        self._owner_pid = pid
        return arrays

    # -- public helpers ----------------------------------------------------------------
    @property
    def smiles(self) -> List[str]:
        """Per-record canonical SMILES (loaded once; used for the novelty metric)."""
        if self._smiles is None:
            path = os.path.join(self._root, "smiles.txt")
            with open(path) as handle:
                self._smiles = [line.rstrip("\n") for line in handle]
        return self._smiles

    def unique_smiles(self) -> set:
        return set(self.smiles)

    def property_statistics(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mean/std of the stored scalar properties, for conditioning normalization."""
        arrays = self._open()
        props = np.asarray(arrays["props"], dtype=np.float64)
        if props.size == 0:
            width = len(self.property_names)
            return torch.zeros(width), torch.ones(width)
        return (torch.tensor(props.mean(axis=0), dtype=torch.float32),
                torch.tensor(props.std(axis=0), dtype=torch.float32))

    def __len__(self) -> int:
        return self.num_records

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        arrays = self._open()
        a0, a1 = int(arrays["atom_ptr"][index]), int(arrays["atom_ptr"][index + 1])
        b0, b1 = int(arrays["bond_ptr"][index]), int(arrays["bond_ptr"][index + 1])

        pos = np.array(arrays["pos"][a0:a1], dtype=np.float32)
        pos = pos - pos.mean(axis=0, keepdims=True)  # re-centre defensively
        if self.random_rotation:
            pos = pos @ _random_rotation_matrix().T

        item = {
            "atom_types": torch.from_numpy(np.array(arrays["atom_type"][a0:a1], dtype=np.int64)),
            "charges": torch.from_numpy(np.array(arrays["charge"][a0:a1], dtype=np.int64)),
            "pos": torch.from_numpy(pos),
            "bond_index": torch.from_numpy(np.array(arrays["bond_index"][b0:b1], dtype=np.int64)),
            "bond_type": torch.from_numpy(np.array(arrays["bond_type"][b0:b1], dtype=np.int64)),
            "index": torch.tensor(index, dtype=torch.long),
        }
        if self.property_indices:
            raw = np.array(arrays["props"][index], dtype=np.float32)
            item["cond_raw"] = torch.from_numpy(raw[self.property_indices].copy())
        return item


def _random_rotation_matrix() -> np.ndarray:
    """Uniform random rotation via QR of a Gaussian matrix (det forced to +1)."""
    q, r = np.linalg.qr(np.random.randn(3, 3))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.astype(np.float32)


# --------------------------------------------------------------------------------------
# Collation
# --------------------------------------------------------------------------------------


def collate_molecules(items: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Pad a list of variable-size molecules into dense tensors.

    Returns a batch dict with:
      ``atom_types`` ``[B, N]``, ``charges`` ``[B, N]``, ``pos`` ``[B, N, 3]``,
      ``bond_types`` ``[B, N, N]``, ``node_mask`` ``[B, N]``, ``num_atoms`` ``[B]``.
    """
    batch_size = len(items)
    sizes = [int(item["atom_types"].numel()) for item in items]
    max_atoms = max(sizes)

    atom_types = torch.zeros(batch_size, max_atoms, dtype=torch.long)
    charges = torch.zeros(batch_size, max_atoms, dtype=torch.long)
    pos = torch.zeros(batch_size, max_atoms, 3, dtype=torch.float32)
    bond_types = torch.zeros(batch_size, max_atoms, max_atoms, dtype=torch.long)
    node_mask = torch.zeros(batch_size, max_atoms, dtype=torch.bool)

    for b, item in enumerate(items):
        n = sizes[b]
        atom_types[b, :n] = item["atom_types"]
        charges[b, :n] = item["charges"]
        pos[b, :n] = item["pos"]
        node_mask[b, :n] = True
        bond_index = item["bond_index"]
        if bond_index.numel():
            src, dst = bond_index[:, 0], bond_index[:, 1]
            bond_types[b, src, dst] = item["bond_type"]
            bond_types[b, dst, src] = item["bond_type"]  # bonds are symmetric

    batch = {
        "atom_types": atom_types,
        "charges": charges,
        "pos": pos,
        "bond_types": bond_types,
        "node_mask": node_mask,
        "num_atoms": torch.tensor(sizes, dtype=torch.long),
        "index": torch.stack([item["index"] for item in items]),
    }
    if "cond_raw" in items[0]:
        batch["cond_raw"] = torch.stack([item["cond_raw"] for item in items])
    return batch


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device, non_blocking: bool = True) -> Dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=non_blocking) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


# --------------------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------------------


def build_datasets(cfg, vocab: ChemVocab) -> Dict[str, GeomDataset]:
    data_cfg = cfg.data
    cond_cfg = data_cfg.get("conditioning", {})
    properties = list(cond_cfg.get("properties", [])) if cond_cfg.get("enabled", False) else []

    datasets: Dict[str, GeomDataset] = {}
    for split in ("train", "val", "test"):
        try:
            dataset = GeomDataset(
                cache_dir=data_cfg.cache_dir,
                split=split,
                vocab=vocab,
                conditioning_properties=properties,
                random_rotation=bool(data_cfg.get("random_rotation", False)) and split == "train",
                max_atoms=data_cfg.get("max_atoms", None),
            )
        except KeyError:
            logger.warning("Split %s missing from cache; skipping.", split)
            continue
        if len(dataset) == 0:
            logger.warning("Split %s is empty; skipping.", split)
            continue
        datasets[split] = dataset
        logger.info("Split %-5s: %s conformers", split, f"{len(dataset):,}")
    if "train" not in datasets:
        raise RuntimeError("Preprocessed cache contains no training records.")
    return datasets


def build_dataloader(dataset: GeomDataset, cfg, split: str) -> DataLoader:
    train_cfg = cfg.training
    is_train = split == "train"
    batch_size = int(train_cfg.batch_size if is_train else train_cfg.get("eval_batch_size", train_cfg.batch_size))
    num_workers = int(cfg.data.get("num_workers", 4))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        collate_fn=collate_molecules,
        pin_memory=bool(cfg.data.get("pin_memory", True)),
        drop_last=is_train,
        persistent_workers=num_workers > 0,
        prefetch_factor=int(cfg.data.get("prefetch_factor", 2)) if num_workers > 0 else None,
    )


def build_dataloaders(cfg, vocab: ChemVocab) -> Tuple[Dict[str, DataLoader], Dict[str, GeomDataset], DataStatistics]:
    datasets = build_datasets(cfg, vocab)
    statistics = DataStatistics(cfg.data.cache_dir, vocab)

    cond_cfg = cfg.data.get("conditioning", {})
    if cond_cfg.get("enabled", False) and cond_cfg.get("normalize", True):
        mean, std = datasets["train"].property_statistics()
        indices = datasets["train"].property_indices
        statistics.set_property_normalization(mean[indices], std[indices])
        logger.info("Conditioning normalization: mean=%s std=%s",
                    statistics.property_mean.tolist(), statistics.property_std.tolist())

    loaders = {split: build_dataloader(dataset, cfg, split) for split, dataset in datasets.items()}
    logger.info("Dataset statistics:\n  %s", statistics.describe())
    return loaders, datasets, statistics


def normalize_conditioning(batch: Dict[str, torch.Tensor], statistics: DataStatistics) -> Optional[torch.Tensor]:
    """Standardize the raw property vector; returns ``None`` when unconditional."""
    raw = batch.get("cond_raw")
    if raw is None:
        return None
    if statistics.property_mean is None:
        return raw
    mean = statistics.property_mean.to(raw.device)
    std = statistics.property_std.to(raw.device)
    return (raw - mean) / std
