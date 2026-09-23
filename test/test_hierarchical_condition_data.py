import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import core.hierarchical_condition_data as hierarchical_condition_data
from core.hierarchical_condition_data import (
    HierarchicalConditionDataset,
    HierarchicalConditionRegistry,
)


def test_dataset_canonicalizes_entity_smiles_before_registry_ingestion(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hierarchical_condition_data,
        "canonicalize_smiles",
        lambda smiles: {"C(C)(=O)O": "CC(=O)O"}.get(smiles, smiles),
    )
    data_path = tmp_path / "samples.jsonl"
    sample = {
        "reaction": "C(C)(=O)O>>CC(=O)O",
        "positive_reagents_by_category": {
            "base": [
                {"iupac": "Acetic acid", "smiles": "C(C)(=O)O"},
                {"iupac": "Acetic acid duplicate", "smiles": "CC(=O)O"},
            ],
        }
    }
    data_path.write_text(json.dumps(sample) + "\n", encoding="utf-8")

    dataset = HierarchicalConditionDataset(str(data_path))

    reagents = dataset.data[0]["positive_reagents_by_category"]["base"]
    assert [reagent["smiles"] for reagent in reagents] == ["CC(=O)O"]
    assert dataset.registry is not None
    assert len(dataset.registry.reagent_records) == 1
    assert dataset.registry.reagent_records[0].smiles == "CC(=O)O"


def test_registry_reagent_key_uses_already_normalized_smiles_without_rdkit():
    assert HierarchicalConditionRegistry.reagent_key("Acetic acid", "C(C)(=O)O") == "smiles::C(C)(=O)O"
