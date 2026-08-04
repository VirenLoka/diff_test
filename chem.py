"""Chemistry vocabularies, RDKit interop and the differentiable valency objective.

This module is the single place that knows how a tensor triple
``(atom_types, formal_charges, bond_matrix)`` maps onto an actual molecule, so the
model, the dataset and the samplers never need to import RDKit directly.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Vocabularies
# --------------------------------------------------------------------------------------

#: Heavy-atom vocabulary that covers ~99.9% of GEOM-Drugs. Configure via ``data.atom_types``.
DEFAULT_ATOM_TYPES: List[str] = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B", "Si", "Se"]

#: Formal charges kept as an explicit categorical variable.
DEFAULT_CHARGES: List[int] = [-2, -1, 0, 1, 2]

#: Maximum covalent valence used by the soft valency penalty and by RDKit repair.
MAX_VALENCE: Dict[str, int] = {
    "H": 1, "B": 3, "C": 4, "N": 3, "O": 2, "F": 1, "Al": 3, "Si": 4, "P": 5,
    "S": 6, "Cl": 1, "As": 5, "Se": 6, "Br": 1, "I": 1, "Hg": 2, "Bi": 5,
}

#: Bond vocabulary when ``data.kekulize`` is true (recommended: valence stays integral).
KEKULIZED_BONDS: List[str] = ["NONE", "SINGLE", "DOUBLE", "TRIPLE"]
KEKULIZED_ORDERS: List[float] = [0.0, 1.0, 2.0, 3.0]

#: Bond vocabulary when aromatic bonds are preserved instead of kekulized.
AROMATIC_BONDS: List[str] = ["NONE", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]
AROMATIC_ORDERS: List[float] = [0.0, 1.0, 2.0, 3.0, 1.5]


class ChemVocab:
    """Bundles the atom / charge / bond vocabularies derived from a config."""

    def __init__(
        self,
        atom_types: Sequence[str] = tuple(DEFAULT_ATOM_TYPES),
        charges: Sequence[int] = tuple(DEFAULT_CHARGES),
        kekulize: bool = True,
    ) -> None:
        self.atom_types: List[str] = list(atom_types)
        self.charges: List[int] = [int(c) for c in charges]
        self.kekulize = bool(kekulize)
        self.bond_types: List[str] = list(KEKULIZED_BONDS if kekulize else AROMATIC_BONDS)
        self.bond_orders: List[float] = list(KEKULIZED_ORDERS if kekulize else AROMATIC_ORDERS)

        self.atom_index: Dict[str, int] = {sym: i for i, sym in enumerate(self.atom_types)}
        self.charge_index: Dict[int, int] = {c: i for i, c in enumerate(self.charges)}

        missing = [sym for sym in self.atom_types if sym not in MAX_VALENCE]
        if missing:
            raise ValueError(f"No valence entry for atom types {missing}; extend chem.MAX_VALENCE.")
        self.max_valence: List[int] = [MAX_VALENCE[sym] for sym in self.atom_types]

    # -- sizes -------------------------------------------------------------------------
    @property
    def num_atom_types(self) -> int:
        return len(self.atom_types)

    @property
    def num_charges(self) -> int:
        return len(self.charges)

    @property
    def num_bond_types(self) -> int:
        return len(self.bond_types)

    # -- construction ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg) -> "ChemVocab":
        data_cfg = cfg.get("data", {})
        return cls(
            atom_types=data_cfg.get("atom_types", DEFAULT_ATOM_TYPES),
            charges=data_cfg.get("charges", DEFAULT_CHARGES),
            kekulize=data_cfg.get("kekulize", True),
        )

    def bond_order_array(self) -> np.ndarray:
        return np.asarray(self.bond_orders, dtype=np.float32)

    def max_valence_array(self) -> np.ndarray:
        return np.asarray(self.max_valence, dtype=np.float32)

    def charge_value_array(self) -> np.ndarray:
        return np.asarray(self.charges, dtype=np.float32)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"ChemVocab(atoms={self.num_atom_types}, charges={self.num_charges}, "
            f"bonds={self.num_bond_types}, kekulize={self.kekulize})"
        )


# --------------------------------------------------------------------------------------
# RDKit interop
# --------------------------------------------------------------------------------------


def _rdkit():
    """Import RDKit lazily so that non-chemistry code paths stay importable without it."""
    try:
        from rdkit import Chem, RDLogger
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "RDKit is required for molecule construction. Install with "
            "`conda install -c conda-forge rdkit` or `pip install rdkit`."
        ) from exc
    RDLogger.DisableLog("rdApp.*")
    return Chem


def bond_type_to_rdkit(name: str):
    Chem = _rdkit()
    return {
        "SINGLE": Chem.BondType.SINGLE,
        "DOUBLE": Chem.BondType.DOUBLE,
        "TRIPLE": Chem.BondType.TRIPLE,
        "AROMATIC": Chem.BondType.AROMATIC,
    }[name]


def build_molecule(
    atom_types: np.ndarray,
    charges: np.ndarray,
    bond_matrix: np.ndarray,
    vocab: ChemVocab,
    positions: Optional[np.ndarray] = None,
    sanitize: bool = True,
):
    """Assemble an RDKit ``Mol`` from index arrays.

    Args:
        atom_types: ``[N]`` indices into ``vocab.atom_types``.
        charges: ``[N]`` indices into ``vocab.charges``.
        bond_matrix: ``[N, N]`` indices into ``vocab.bond_types`` (0 == no bond).
        positions: optional ``[N, 3]`` coordinates attached as a conformer.

    Returns:
        The molecule, or ``None`` if it could not be sanitized (only when ``sanitize``).
    """
    Chem = _rdkit()
    num_atoms = int(atom_types.shape[0])
    mol = Chem.RWMol()
    for i in range(num_atoms):
        atom = Chem.Atom(vocab.atom_types[int(atom_types[i])])
        atom.SetFormalCharge(int(vocab.charges[int(charges[i])]))
        mol.AddAtom(atom)

    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            bond_idx = int(bond_matrix[i, j])
            if bond_idx == 0:
                continue
            mol.AddBond(i, j, bond_type_to_rdkit(vocab.bond_types[bond_idx]))

    mol = mol.GetMol()

    if positions is not None:
        conformer = Chem.Conformer(num_atoms)
        for i in range(num_atoms):
            conformer.SetAtomPosition(i, [float(x) for x in positions[i]])
        mol.AddConformer(conformer, assignId=True)

    if not sanitize:
        return mol
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def mol_to_smiles(mol, canonical: bool = True) -> Optional[str]:
    Chem = _rdkit()
    try:
        return Chem.MolToSmiles(mol, canonical=canonical)
    except Exception:
        return None


def largest_fragment(mol):
    """Return the biggest connected component, used for the connectivity metric."""
    Chem = _rdkit()
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    except Exception:
        return mol
    if not frags:
        return mol
    return max(frags, key=lambda m: m.GetNumAtoms())


def evaluate_molecules(
    samples: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]],
    vocab: ChemVocab,
    training_smiles: Optional[set] = None,
) -> Tuple[Dict[str, float], List[str], List[object]]:
    """Score a batch of generated graphs.

    Args:
        samples: iterable of ``(atom_types, charges, bond_matrix, positions)`` arrays.
        training_smiles: canonical SMILES seen during training, for the novelty metric.

    Returns:
        ``(metrics, smiles_list, mols)`` where ``smiles_list``/``mols`` only contain the
        molecules that sanitized successfully.
    """
    total = len(samples)
    valid_smiles: List[str] = []
    valid_mols: List[object] = []
    connected = 0

    for atom_types, charges, bond_matrix, positions in samples:
        mol = build_molecule(atom_types, charges, bond_matrix, vocab, positions=positions, sanitize=True)
        if mol is None:
            continue
        smiles = mol_to_smiles(mol)
        if smiles is None or smiles == "":
            continue
        valid_smiles.append(smiles)
        valid_mols.append(mol)
        if "." not in smiles:
            connected += 1

    num_valid = len(valid_smiles)
    unique = set(valid_smiles)
    metrics = {
        "validity": num_valid / total if total else 0.0,
        "uniqueness": len(unique) / num_valid if num_valid else 0.0,
        "connectivity": connected / total if total else 0.0,
        "num_generated": float(total),
        "num_valid": float(num_valid),
    }
    if training_smiles is not None and num_valid:
        novel = sum(1 for s in unique if s not in training_smiles)
        metrics["novelty"] = novel / len(unique) if unique else 0.0
    return metrics, valid_smiles, valid_mols


# --------------------------------------------------------------------------------------
# Differentiable valency objective
# --------------------------------------------------------------------------------------


def valency_penalty(
    atom_probs,
    charge_probs,
    bond_probs,
    node_mask,
    vocab: ChemVocab,
    allow_charge_relief: bool = True,
):
    """Soft penalty for exceeding the allowed valence, differentiable end-to-end.

    Operating on probabilities rather than hard indices is what lets this term flow
    gradients back through the whole unrolled reverse trajectory.

    Expected valence of atom *i* is ``sum_j sum_b p(bond_ij = b) * order(b)``. The
    allowed valence is the type-expectation of :data:`MAX_VALENCE`, optionally shifted by
    the expected formal charge (``N+`` may take 4 bonds, ``O-`` only 1). Only the excess
    is penalized, so correctly-unsaturated atoms are never pushed toward saturation.

    Args:
        atom_probs: ``[B, N, Ka]``
        charge_probs: ``[B, N, Kc]``
        bond_probs: ``[B, N, N, Kb]``
        node_mask: ``[B, N]`` boolean, True for real atoms.

    Returns:
        Scalar tensor: mean squared valence excess over real atoms.
    """
    import torch

    device = bond_probs.device
    dtype = bond_probs.dtype

    orders = torch.as_tensor(vocab.bond_order_array(), device=device, dtype=dtype)  # [Kb]
    max_val = torch.as_tensor(vocab.max_valence_array(), device=device, dtype=dtype)  # [Ka]
    charge_vals = torch.as_tensor(vocab.charge_value_array(), device=device, dtype=dtype)  # [Kc]

    pair_mask = (node_mask.unsqueeze(1) & node_mask.unsqueeze(2)).to(dtype)  # [B, N, N]
    eye = torch.eye(node_mask.shape[1], device=device, dtype=dtype).unsqueeze(0)
    pair_mask = pair_mask * (1.0 - eye)  # no self bonds

    expected_order = (bond_probs * orders).sum(-1) * pair_mask  # [B, N, N]
    expected_valence = expected_order.sum(-1)  # [B, N]

    allowed = (atom_probs * max_val).sum(-1)  # [B, N]
    if allow_charge_relief:
        allowed = allowed + (charge_probs * charge_vals).sum(-1)
    allowed = allowed.clamp(min=1.0)

    excess = torch.relu(expected_valence - allowed)
    excess = excess * node_mask.to(dtype)

    denom = node_mask.to(dtype).sum().clamp(min=1.0)
    return (excess.pow(2).sum() / denom)


def isolated_atom_penalty(bond_probs, node_mask):
    """Encourage every atom to make at least one bond (fights fragmented samples).

    Returns the mean squared shortfall of ``P(at least one bond)`` below 1, which is
    ``prod_j P(bond_ij = none)`` in expectation under an independence assumption.
    """
    import torch

    dtype = bond_probs.dtype
    pair_mask = (node_mask.unsqueeze(1) & node_mask.unsqueeze(2)).to(dtype)
    eye = torch.eye(node_mask.shape[1], device=bond_probs.device, dtype=dtype).unsqueeze(0)
    pair_mask = pair_mask * (1.0 - eye)

    p_no_bond = bond_probs[..., 0].clamp(1e-6, 1.0 - 1e-6)
    # Masked-out pairs contribute log(1) = 0.
    log_none = torch.log(p_no_bond) * pair_mask
    p_isolated = torch.exp(log_none.sum(-1))  # [B, N]
    p_isolated = p_isolated * node_mask.to(dtype)

    denom = node_mask.to(dtype).sum().clamp(min=1.0)
    return p_isolated.pow(2).sum() / denom
