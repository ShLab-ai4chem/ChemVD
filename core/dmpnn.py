"""Trainable directed message-passing encoder for reagent molecular graphs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .reagent_sentinels import none_category_from_key


ATOM_NUM_CHOICES = list(range(1, 101))
DEGREE_CHOICES = list(range(6))
FORMAL_CHARGE_CHOICES = [-2, -1, 0, 1, 2]
CHIRAL_TAG_CHOICES = list(range(4))
TOTAL_H_CHOICES = list(range(5))
HYBRIDIZATION_CHOICES = list(range(7))
STEREO_CHOICES = list(range(6))


def _one_hot_with_unknown(value: int, choices: Sequence[int]) -> List[float]:
    encoding = [0.0] * (len(choices) + 1)
    try:
        encoding[choices.index(value)] = 1.0
    except ValueError:
        encoding[-1] = 1.0
    return encoding


def _atom_features(atom) -> List[float]:
    return (
        _one_hot_with_unknown(atom.GetAtomicNum(), ATOM_NUM_CHOICES)
        + _one_hot_with_unknown(atom.GetTotalDegree(), DEGREE_CHOICES)
        + _one_hot_with_unknown(atom.GetFormalCharge(), FORMAL_CHARGE_CHOICES)
        + _one_hot_with_unknown(int(atom.GetChiralTag()), CHIRAL_TAG_CHOICES)
        + _one_hot_with_unknown(atom.GetTotalNumHs(), TOTAL_H_CHOICES)
        + _one_hot_with_unknown(int(atom.GetHybridization()), HYBRIDIZATION_CHOICES)
        + [float(atom.GetIsAromatic()), float(atom.GetMass()) * 0.01]
    )


def _bond_features(bond) -> List[float]:
    from rdkit.Chem import rdchem

    bond_type = bond.GetBondType()
    return [
        float(bond_type == rdchem.BondType.SINGLE),
        float(bond_type == rdchem.BondType.DOUBLE),
        float(bond_type == rdchem.BondType.TRIPLE),
        float(bond_type == rdchem.BondType.AROMATIC),
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
        *_one_hot_with_unknown(int(bond.GetStereo()), STEREO_CHOICES),
    ]


ATOM_FEATURE_DIM = (
    len(ATOM_NUM_CHOICES)
    + len(DEGREE_CHOICES)
    + len(FORMAL_CHARGE_CHOICES)
    + len(CHIRAL_TAG_CHOICES)
    + len(TOTAL_H_CHOICES)
    + len(HYBRIDIZATION_CHOICES)
    + 8  # one unknown bucket per categorical feature, aromaticity, and scaled mass
)
BOND_FEATURE_DIM = 6 + len(STEREO_CHOICES) + 1


def batch_molecule_graphs(smiles: Iterable[str]) -> Dict[str, torch.Tensor]:
    """Convert SMILES into a disconnected batch of directed molecular graphs.

    ``none::<category>`` values denote an absent reagent.  Represent them with
    one zero-feature pseudo atom so they remain part of the batch without being
    passed to RDKit, matching the zero-feature convention used by Morgan.
    """
    from rdkit import Chem

    atom_features: List[List[float]] = []
    bond_features: List[List[float]] = []
    bond_sources: List[int] = []
    bond_targets: List[int] = []
    reverse_bonds: List[int] = []
    atom_to_graph: List[int] = []

    smiles_values = [str(value).strip() for value in smiles]
    if not smiles_values:
        raise ValueError("D-MPNN encoding requires at least one SMILES value.")

    for graph_index, value in enumerate(smiles_values):
        if none_category_from_key(value) is not None:
            atom_features.append([0.0] * ATOM_FEATURE_DIM)
            atom_to_graph.append(graph_index)
            continue
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"Invalid reagent SMILES for D-MPNN encoding: {value!r}")
        if molecule.GetNumAtoms() == 0:
            raise ValueError(f"Empty reagent molecule for D-MPNN encoding: {value!r}")

        atom_offset = len(atom_features)
        for atom in molecule.GetAtoms():
            atom_features.append(_atom_features(atom))
            atom_to_graph.append(graph_index)

        for bond in molecule.GetBonds():
            begin = atom_offset + bond.GetBeginAtomIdx()
            end = atom_offset + bond.GetEndAtomIdx()
            features = _bond_features(bond)
            forward_index = len(bond_features)
            reverse_index = forward_index + 1
            bond_features.extend((features, features))
            bond_sources.extend((begin, end))
            bond_targets.extend((end, begin))
            reverse_bonds.extend((reverse_index, forward_index))

    return {
        "atom_features": torch.tensor(atom_features, dtype=torch.float32),
        "bond_features": torch.tensor(bond_features, dtype=torch.float32).reshape(
            -1, BOND_FEATURE_DIM
        ),
        "bond_sources": torch.tensor(bond_sources, dtype=torch.long),
        "bond_targets": torch.tensor(bond_targets, dtype=torch.long),
        "reverse_bonds": torch.tensor(reverse_bonds, dtype=torch.long),
        "atom_to_graph": torch.tensor(atom_to_graph, dtype=torch.long),
        "num_graphs": len(smiles_values),
    }


class DirectedMessagePassingEncoder(nn.Module):
    """D-MPNN operating on directed bonds and returning one vector per molecule."""

    def __init__(self, hidden_size: int = 300, depth: int = 3, dropout: float = 0.0):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("dmpnn_hidden_size must be positive.")
        if depth <= 0:
            raise ValueError("dmpnn_depth must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dmpnn_dropout must be in [0.0, 1.0).")

        self.hidden_size = int(hidden_size)
        self.depth = int(depth)
        self.dropout = nn.Dropout(float(dropout))
        self.input_layer = nn.Linear(ATOM_FEATURE_DIM + BOND_FEATURE_DIM, hidden_size, bias=False)
        self.message_layer = nn.Linear(hidden_size, hidden_size, bias=False)
        self.atom_layer = nn.Linear(ATOM_FEATURE_DIM + hidden_size, hidden_size)
        # Match the interface expected by HierarchicalConditionRetriever.
        self.config = SimpleNamespace(d_model=hidden_size, hidden_size=hidden_size)

    def forward(
        self,
        atom_features: torch.Tensor,
        bond_features: torch.Tensor,
        bond_sources: torch.Tensor,
        bond_targets: torch.Tensor,
        reverse_bonds: torch.Tensor,
        atom_to_graph: torch.Tensor,
        num_graphs: int,
    ):
        num_atoms = atom_features.shape[0]
        num_molecules = int(num_graphs)

        if bond_features.shape[0] == 0:
            incoming = atom_features.new_zeros((num_atoms, self.hidden_size))
        else:
            initial = F.relu(
                self.input_layer(torch.cat([atom_features[bond_sources], bond_features], dim=-1))
            )
            messages = initial
            for _ in range(self.depth - 1):
                atom_messages = messages.new_zeros((num_atoms, self.hidden_size))
                atom_messages.index_add_(0, bond_targets, messages)
                incoming_without_reverse = atom_messages[bond_sources] - messages[reverse_bonds]
                messages = F.relu(initial + self.message_layer(incoming_without_reverse))
                messages = self.dropout(messages)
            incoming = messages.new_zeros((num_atoms, self.hidden_size))
            incoming.index_add_(0, bond_targets, messages)

        atom_hidden = F.relu(self.atom_layer(torch.cat([atom_features, incoming], dim=-1)))
        atom_hidden = self.dropout(atom_hidden)
        graph_hidden = atom_hidden.new_zeros((num_molecules, self.hidden_size))
        graph_hidden.index_add_(0, atom_to_graph, atom_hidden)
        graph_sizes = torch.bincount(atom_to_graph, minlength=num_molecules).clamp_min(1)
        graph_hidden = graph_hidden / graph_sizes.to(graph_hidden.dtype).unsqueeze(-1)
        return SimpleNamespace(last_hidden_state=graph_hidden.unsqueeze(1))
