"""Versioned, deterministic prompt rendering without label/condition leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


REACTION_TEMPLATES = {
    "R0": "{reaction_smiles}",
    "R1": "Reaction SMILES:\n{reaction_smiles}",
    "R2": (
        "Represent this chemical transformation for reaction-condition retrieval.\n\n"
        "Reactants:\n{canonical_reactant_smiles}\n\nProducts:\n{canonical_product_smiles}"
    ),
    "R3": (
        "Create a representation of this chemical reaction for retrieving suitable\n"
        "catalysts, ligands, bases, solvents and other reaction conditions.\n"
        "Focus on bond changes, reacting functional groups, coupling partners\n"
        "and transformation type.\n\nReactants: {canonical_reactant_smiles}\n"
        "Products: {canonical_product_smiles}"
    ),
}

CATEGORY_TEMPLATES = {
    "C_LEGACY": "Category: {category_name}.\nInclusion: {inclusion}\nNotes: {notes}",
    "C0": "{category_name}",
    "C1": "Condition category: {category_name}\nIncludes: {inclusion}\nBoundary notes: {notes}",
    "C2": (
        "Represent this reaction-condition category for matching it to chemical\n"
        "reactions that require this type of condition.\n\nCategory: {category_name}\n"
        "Definition: {inclusion}\nBoundary notes: {notes}"
    ),
}

REAGENT_TEMPLATES = {
    "G_LEGACY": "IUPAC: {iupac}.\nSMILES: {canonical_smiles}.",
    "G0": "{canonical_smiles}",
    "G1": "Chemical reagent\nIUPAC name: {iupac}\nSMILES: {canonical_smiles}",
    "G2": (
        "Represent this chemical reagent for reaction-condition retrieval.\n\n"
        "IUPAC name: {iupac}\nSMILES: {canonical_smiles}\nMolecular formula: {formula}\n"
        "Molecular weight: {molecular_weight}\nFormal charge: {formal_charge}\n"
        "Hydrogen-bond donors: {hbd}\nHydrogen-bond acceptors: {hba}"
    ),
}


def _split_reaction(reaction_smiles: str) -> tuple[str, str]:
    parts = str(reaction_smiles).split(">")
    if len(parts) != 3:
        raise ValueError("Reaction SMILES must use reactants>agents>products syntax.")
    return parts[0].strip(), parts[2].strip()


def _canonical_smiles(smiles: str) -> str:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True)


def _canonical_side(side: str) -> str:
    fragments = [_canonical_smiles(fragment) for fragment in str(side).split(".") if fragment]
    return ".".join(sorted(fragments))


def _reagent_properties(smiles: str) -> dict[str, Any]:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

    if not str(smiles).strip():
        return {
            "canonical_smiles": "Unknown", "formula": "N/A", "molecular_weight": "N/A",
            "formal_charge": "N/A", "hbd": "N/A", "hba": "N/A",
        }
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid reagent SMILES: {smiles!r}")
    return {
        "canonical_smiles": Chem.MolToSmiles(mol, canonical=True),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "molecular_weight": f"{Descriptors.MolWt(mol):.3f}",
        "formal_charge": int(Chem.GetFormalCharge(mol)),
        "hbd": int(Lipinski.NumHDonors(mol)),
        "hba": int(Lipinski.NumHAcceptors(mol)),
    }


@dataclass(frozen=True)
class PromptRenderer:
    reaction_version: str = "R0"
    category_version: str = "C_LEGACY"
    reagent_version: str = "G_LEGACY"

    def __post_init__(self) -> None:
        if self.reaction_version not in REACTION_TEMPLATES:
            raise ValueError(f"Unknown reaction prompt: {self.reaction_version}")
        if self.category_version not in CATEGORY_TEMPLATES:
            raise ValueError(f"Unknown category prompt: {self.category_version}")
        if self.reagent_version not in REAGENT_TEMPLATES:
            raise ValueError(f"Unknown reagent prompt: {self.reagent_version}")

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> "PromptRenderer":
        config = dict(config or {})
        return cls(
            reaction_version=str(config.get("reaction", "R0")).upper(),
            category_version=str(config.get("category", "C_LEGACY")).upper(),
            reagent_version=str(config.get("reagent", "G_LEGACY")).upper(),
        )

    def render_reaction(self, reaction_smiles: str) -> str:
        reaction_smiles = str(reaction_smiles).strip()
        if self.reaction_version in {"R0", "R1"}:
            return REACTION_TEMPLATES[self.reaction_version].format(reaction_smiles=reaction_smiles)
        reactants, products = _split_reaction(reaction_smiles)
        values = {
            "reaction_smiles": reaction_smiles,
            "canonical_reactant_smiles": _canonical_side(reactants),
            "canonical_product_smiles": _canonical_side(products),
        }
        return REACTION_TEMPLATES[self.reaction_version].format(**values)

    def render_category(self, name: str, inclusion: str = "", notes: str = "") -> str:
        return CATEGORY_TEMPLATES[self.category_version].format(
            category_name=str(name).strip(),
            inclusion=str(inclusion).strip() or "N/A",
            notes=str(notes).strip() or "N/A",
        )

    def render_reagent(self, iupac: str, smiles: str) -> str:
        properties = _reagent_properties(smiles)
        return REAGENT_TEMPLATES[self.reagent_version].format(
            iupac=str(iupac).strip() or "Unknown",
            **properties,
        )
