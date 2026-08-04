"""Convert the GEOM ``rdkit_folder`` release into a compact, memmap-friendly cache.

The archive downloaded from Harvard Dataverse (datafile ``4327252``) unpacks to::

    rdkit_folder/
        summary_drugs.json      # smiles -> {"pickle_path": "drugs/xxx.pickle", ...}
        summary_qm9.json
        drugs/*.pickle          # {"conformers": [{"rd_mol": <Mol>, "boltzmannweight": ..}, ..]}
        qm9/*.pickle

Reading ~300k pickles per epoch would dominate training time, so this script does a
single streaming pass and writes flat binary arrays that :mod:`geom_diffusion.dataset`
opens with ``np.memmap``. Nothing is ever fully materialised in RAM, so the pass runs in
a few GB regardless of how large the source archive is.

Usage::

    tar -xzf 4327252                     # produces ./rdkit_folder
    python -m geom_diffusion.preprocess --config geom_diffusion/configs/default.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing as mp
import os
import pickle
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from tqdm.auto import tqdm

from .chem import ChemVocab
from .config import Config, add_config_args, load_config
from .utils import setup_logging

logger = logging.getLogger(__name__)

#: Per-record scalar properties carried through preprocessing. These are what a future
#: conditional model can condition on without re-running this script.
PROPERTY_NAMES: List[str] = ["relativeenergy", "boltzmannweight", "totalenergy", "ensembleenergy"]

SPLITS = ("train", "val", "test")

# Per-split array layout: name -> (dtype, trailing shape, which pointer array indexes it)
_ARRAY_SPEC: Dict[str, Tuple[str, Tuple[int, ...], str]] = {
    "atom_type": ("int8", (), "atom_ptr"),
    "charge": ("int8", (), "atom_ptr"),
    "pos": ("float32", (3,), "atom_ptr"),
    "bond_index": ("int16", (2,), "bond_ptr"),
    "bond_type": ("int8", (), "bond_ptr"),
}


# --------------------------------------------------------------------------------------
# Worker globals (set once per process by ``_init_worker``)
# --------------------------------------------------------------------------------------

_G: Dict[str, Any] = {}


def _init_worker(options: Dict[str, Any]) -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    _G.update(options)
    _G["vocab"] = ChemVocab(
        atom_types=options["atom_types"],
        charges=options["charges"],
        kekulize=options["kekulize"],
    )


def _split_for(smiles: str, ratios: Sequence[float]) -> str:
    """Deterministic molecule-level split so conformers never leak across splits."""
    digest = hashlib.md5(smiles.encode("utf-8")).hexdigest()
    frac = int(digest[:8], 16) / 0xFFFFFFFF
    train_end = ratios[0]
    val_end = ratios[0] + ratios[1]
    if frac < train_end:
        return "train"
    if frac < val_end:
        return "val"
    return "test"


def _process_entry(task: Tuple[str, str]) -> Optional[Dict[str, Any]]:
    """Load one molecule pickle and emit up to ``max_conformers`` records.

    Exceptions are swallowed (and counted by the caller) because a handful of GEOM
    pickles are malformed, and one bad file should not abort a multi-hour pass.
    """
    from rdkit import Chem

    smiles_key, pickle_path = task
    vocab: ChemVocab = _G["vocab"]

    try:
        with open(pickle_path, "rb") as handle:
            payload = pickle.load(handle)
    except Exception:
        return {"status": "read_error", "records": []}

    conformers = payload.get("conformers") or []
    if not conformers:
        return {"status": "no_conformers", "records": []}

    # Highest Boltzmann weight first: the most physically relevant conformers.
    conformers = sorted(conformers, key=lambda c: -float(c.get("boltzmannweight", 0.0) or 0.0))
    conformers = conformers[: _G["max_conformers"]]

    ensemble_energy = float(payload.get("ensembleenergy", 0.0) or 0.0)
    records: List[Dict[str, Any]] = []
    canonical_smiles: Optional[str] = None

    for conformer in conformers:
        mol = conformer.get("rd_mol")
        if mol is None:
            continue
        try:
            mol = Chem.Mol(mol)  # defensive copy; we mutate aromaticity flags below
            if _G["remove_hs"]:
                mol = Chem.RemoveHs(mol)
            Chem.SanitizeMol(mol)
            if _G["kekulize"]:
                Chem.Kekulize(mol, clearAromaticFlags=True)
        except Exception:
            continue

        num_atoms = mol.GetNumAtoms()
        if num_atoms < _G["min_atoms"] or num_atoms > _G["max_atoms"]:
            continue
        if mol.GetNumConformers() == 0:
            continue

        atom_type = np.empty(num_atoms, dtype=np.int8)
        charge = np.empty(num_atoms, dtype=np.int8)
        ok = True
        for i, atom in enumerate(mol.GetAtoms()):
            symbol = atom.GetSymbol()
            formal = atom.GetFormalCharge()
            if symbol not in vocab.atom_index or formal not in vocab.charge_index:
                ok = False
                break
            atom_type[i] = vocab.atom_index[symbol]
            charge[i] = vocab.charge_index[formal]
        if not ok:
            continue

        try:
            pos = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
        except Exception:
            continue
        if pos.shape != (num_atoms, 3) or not np.isfinite(pos).all():
            continue
        pos = pos - pos.mean(axis=0, keepdims=True)  # zero centre-of-mass, as the model expects

        bond_index = np.empty((mol.GetNumBonds(), 2), dtype=np.int16)
        bond_type = np.empty(mol.GetNumBonds(), dtype=np.int8)
        ok = True
        for i, bond in enumerate(mol.GetBonds()):
            name = str(bond.GetBondType())
            if name not in vocab.bond_types:
                ok = False
                break
            bond_index[i, 0] = bond.GetBeginAtomIdx()
            bond_index[i, 1] = bond.GetEndAtomIdx()
            bond_type[i] = vocab.bond_types.index(name)
        if not ok:
            continue

        if canonical_smiles is None:
            canonical_smiles = Chem.MolToSmiles(mol) or smiles_key

        records.append(
            {
                "atom_type": atom_type,
                "charge": charge,
                "pos": pos,
                "bond_index": bond_index,
                "bond_type": bond_type,
                "props": np.asarray(
                    [
                        float(conformer.get("relativeenergy", 0.0) or 0.0),
                        float(conformer.get("boltzmannweight", 0.0) or 0.0),
                        float(conformer.get("totalenergy", 0.0) or 0.0),
                        ensemble_energy,
                    ],
                    dtype=np.float32,
                ),
            }
        )

    if not records:
        return {"status": "filtered", "records": []}

    return {
        "status": "ok",
        "split": _split_for(smiles_key, _G["split_ratios"]),
        "smiles": canonical_smiles or smiles_key,
        "records": records,
    }


# --------------------------------------------------------------------------------------
# Streaming writer
# --------------------------------------------------------------------------------------


class SplitWriter:
    """Appends records to flat binary files, tracking per-record offsets."""

    def __init__(self, root: str, num_properties: int) -> None:
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.handles = {name: open(os.path.join(root, f"{name}.bin"), "wb") for name in _ARRAY_SPEC}
        self.handles["props"] = open(os.path.join(root, "props.bin"), "wb")
        self.smiles_handle = open(os.path.join(root, "smiles.txt"), "w")

        self.atom_ptr: List[int] = [0]
        self.bond_ptr: List[int] = [0]
        self.num_records = 0
        self.num_properties = num_properties
        self._atom_total = 0
        self._bond_total = 0

    def add(self, record: Dict[str, np.ndarray], smiles: str) -> None:
        for name, (dtype, trailing, _) in _ARRAY_SPEC.items():
            array = np.ascontiguousarray(record[name], dtype=dtype)
            self.handles[name].write(array.tobytes())
        self.handles["props"].write(np.ascontiguousarray(record["props"], dtype="float32").tobytes())

        self._atom_total += int(record["atom_type"].shape[0])
        self._bond_total += int(record["bond_index"].shape[0])
        self.atom_ptr.append(self._atom_total)
        self.bond_ptr.append(self._bond_total)
        # One SMILES line per record keeps the file index-aligned with the arrays.
        self.smiles_handle.write(smiles.replace("\n", " ") + "\n")
        self.num_records += 1

    def close(self) -> Dict[str, Any]:
        for handle in self.handles.values():
            handle.close()
        self.smiles_handle.close()
        np.asarray(self.atom_ptr, dtype=np.int64).tofile(os.path.join(self.root, "atom_ptr.bin"))
        np.asarray(self.bond_ptr, dtype=np.int64).tofile(os.path.join(self.root, "bond_ptr.bin"))
        return {
            "num_records": self.num_records,
            "num_atoms_total": self._atom_total,
            "num_bonds_total": self._bond_total,
            "num_properties": self.num_properties,
        }


# --------------------------------------------------------------------------------------
# Statistics (needed by the discrete diffusion priors and by size sampling)
# --------------------------------------------------------------------------------------


class StatisticsAccumulator:
    """Collects the marginal distributions used as the discrete diffusion limit prior."""

    def __init__(self, vocab: ChemVocab) -> None:
        self.vocab = vocab
        self.atom_counts = np.zeros(vocab.num_atom_types, dtype=np.float64)
        self.charge_counts = np.zeros(vocab.num_charges, dtype=np.float64)
        self.bond_counts = np.zeros(vocab.num_bond_types, dtype=np.float64)
        self.size_counts: Dict[int, int] = {}

    def add(self, record: Dict[str, np.ndarray]) -> None:
        num_atoms = int(record["atom_type"].shape[0])
        self.atom_counts += np.bincount(record["atom_type"].astype(np.int64), minlength=len(self.atom_counts))
        self.charge_counts += np.bincount(record["charge"].astype(np.int64), minlength=len(self.charge_counts))

        bonded = np.bincount(record["bond_type"].astype(np.int64), minlength=len(self.bond_counts)).astype(np.float64)
        bonded[0] = 0.0  # class 0 means "no bond"; real bonds never carry it
        num_pairs = num_atoms * (num_atoms - 1) / 2.0
        self.bond_counts += bonded
        self.bond_counts[0] += max(num_pairs - bonded.sum(), 0.0)

        self.size_counts[num_atoms] = self.size_counts.get(num_atoms, 0) + 1

    def finalize(self, smoothing: float = 1e-6) -> Dict[str, Any]:
        def _norm(counts: np.ndarray) -> List[float]:
            smoothed = counts + smoothing * max(counts.sum(), 1.0)
            return (smoothed / smoothed.sum()).tolist()

        sizes = sorted(self.size_counts)
        size_total = float(sum(self.size_counts.values())) or 1.0
        return {
            "atom_type_marginals": _norm(self.atom_counts),
            "charge_marginals": _norm(self.charge_counts),
            "bond_type_marginals": _norm(self.bond_counts),
            "num_atoms_values": sizes,
            "num_atoms_probs": [self.size_counts[n] / size_total for n in sizes],
            "atom_type_counts": self.atom_counts.tolist(),
            "charge_counts": self.charge_counts.tolist(),
            "bond_type_counts": self.bond_counts.tolist(),
        }


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def resolve_geom_root(path: str) -> str:
    """Accept either ``.../rdkit_folder`` or its parent directory."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(os.path.join(path, "rdkit_folder")):
        return os.path.join(path, "rdkit_folder")
    return path


def build_task_list(geom_root: str, subsets: Sequence[str], limit: Optional[int]) -> List[Tuple[str, str]]:
    """Collect ``(smiles, absolute_pickle_path)`` for every usable summary entry.

    The summary JSONs are large (hundreds of MB for ``drugs``), so they are read exactly
    once and only the two fields we actually need are retained.
    """
    tasks: List[Tuple[str, str]] = []
    for subset in subsets:
        summary_path = os.path.join(geom_root, f"summary_{subset}.json")
        if not os.path.exists(summary_path):
            raise FileNotFoundError(
                f"Missing {summary_path}. Extract the download first: `tar -xzf 4327252` "
                f"and point data.geom_root at the resulting rdkit_folder."
            )
        logger.info("Reading %s ...", summary_path)
        with open(summary_path) as handle:
            summary = json.load(handle)
        logger.info("  %s entries in %s", f"{len(summary):,}", os.path.basename(summary_path))

        for smiles, entry in summary.items():
            if not isinstance(entry, dict):
                continue
            relative = entry.get("pickle_path")
            if not relative:
                continue  # a small fraction of entries have no conformers on disk
            tasks.append((smiles, os.path.join(geom_root, relative)))
            if limit is not None and len(tasks) >= limit:
                return tasks
        del summary
    return tasks


def run_preprocessing(cfg: Config) -> str:
    data_cfg = cfg.data
    vocab = ChemVocab.from_config(cfg)

    geom_root = resolve_geom_root(data_cfg.geom_root)
    cache_dir = os.path.abspath(os.path.expanduser(data_cfg.cache_dir))
    subsets = list(data_cfg.get("subsets", ["drugs"]))
    limit = data_cfg.get("limit_molecules", None)
    ratios = list(data_cfg.get("split_ratios", [0.8, 0.1, 0.1]))
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"data.split_ratios must sum to 1, got {ratios}")

    if os.path.exists(os.path.join(cache_dir, "meta.json")) and not data_cfg.get("overwrite_cache", False):
        logger.info("Cache already present at %s (set data.overwrite_cache=true to rebuild).", cache_dir)
        return cache_dir

    os.makedirs(cache_dir, exist_ok=True)
    logger.info("GEOM root : %s", geom_root)
    logger.info("Cache dir : %s", cache_dir)
    logger.info("Subsets   : %s", subsets)
    logger.info("Vocab     : %s", vocab)

    worker_options = {
        "atom_types": vocab.atom_types,
        "charges": vocab.charges,
        "kekulize": vocab.kekulize,
        "remove_hs": bool(data_cfg.get("remove_hydrogens", True)),
        "max_conformers": int(data_cfg.get("max_conformers_per_molecule", 5)),
        "min_atoms": int(data_cfg.get("min_atoms", 2)),
        "max_atoms": int(data_cfg.get("max_atoms", 72)),
        "split_ratios": ratios,
    }

    writers = {split: SplitWriter(os.path.join(cache_dir, split), len(PROPERTY_NAMES)) for split in SPLITS}
    stats = StatisticsAccumulator(vocab)

    num_workers = int(data_cfg.get("preprocess_workers", max(mp.cpu_count() - 1, 1)))
    chunksize = int(data_cfg.get("preprocess_chunksize", 16))
    tasks = build_task_list(geom_root, subsets, limit)
    total = len(tasks)
    logger.info("Processing %s molecules with %d workers ...", f"{total:,}", num_workers)

    counters = {"ok": 0, "filtered": 0, "read_error": 0, "no_conformers": 0}

    def _consume(result: Optional[Dict[str, Any]]) -> None:
        if result is None:
            return
        counters[result["status"]] = counters.get(result["status"], 0) + 1
        if result["status"] != "ok":
            return
        split = result["split"]
        writer = writers[split]
        for record in result["records"]:
            writer.add(record, result["smiles"])
            if split == "train":
                stats.add(record)

    progress = tqdm(total=total, desc="preprocess", unit="mol", dynamic_ncols=True)
    try:
        if num_workers <= 1:
            _init_worker(worker_options)
            for task in tasks:
                _consume(_process_entry(task))
                progress.update(1)
                progress.set_postfix(records=sum(w.num_records for w in writers.values()), refresh=False)
        else:
            ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
            with ctx.Pool(num_workers, initializer=_init_worker, initargs=(worker_options,)) as pool:
                for result in pool.imap_unordered(_process_entry, tasks, chunksize=chunksize):
                    _consume(result)
                    progress.update(1)
                    if progress.n % 500 == 0:
                        progress.set_postfix(records=sum(w.num_records for w in writers.values()), refresh=False)
    finally:
        progress.close()

    split_meta = {split: writer.close() for split, writer in writers.items()}
    statistics = stats.finalize()

    meta = {
        "geom_root": geom_root,
        "subsets": subsets,
        "splits": split_meta,
        "property_names": PROPERTY_NAMES,
        "atom_types": vocab.atom_types,
        "charges": vocab.charges,
        "bond_types": vocab.bond_types,
        "kekulize": vocab.kekulize,
        "remove_hydrogens": worker_options["remove_hs"],
        "max_atoms": worker_options["max_atoms"],
        "min_atoms": worker_options["min_atoms"],
        "max_conformers_per_molecule": worker_options["max_conformers"],
        "split_ratios": ratios,
        "counters": counters,
        "array_spec": {name: [spec[0], list(spec[1]), spec[2]] for name, spec in _ARRAY_SPEC.items()},
    }
    with open(os.path.join(cache_dir, "meta.json"), "w") as handle:
        json.dump(meta, handle, indent=2)
    with open(os.path.join(cache_dir, "statistics.json"), "w") as handle:
        json.dump(statistics, handle, indent=2)

    logger.info("Done. molecules: ok=%d filtered=%d read_error=%d no_conformers=%d",
                counters.get("ok", 0), counters.get("filtered", 0),
                counters.get("read_error", 0), counters.get("no_conformers", 0))
    for split, info in split_meta.items():
        logger.info("  %-5s %10s conformers  %12s atoms", split,
                    f"{info['num_records']:,}", f"{info['num_atoms_total']:,}")
    logger.info("Wrote meta.json and statistics.json to %s", cache_dir)
    return cache_dir


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Preprocess the GEOM rdkit_folder release.")
    add_config_args(parser)
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    setup_logging(cfg.get("logging", {}).get("dir", "runs"), level=cfg.get("logging", {}).get("level", "INFO"),
                  filename="preprocess.log")
    run_preprocessing(cfg)


if __name__ == "__main__":
    main()
