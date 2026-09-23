import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.dmpnn import DirectedMessagePassingEncoder, batch_molecule_graphs
from core.hierarchical_condition_data import (
    HierarchicalConditionDataCollator,
    HierarchicalConditionRegistry,
)
from core.hierarchical_condition_retriever import HierarchicalConditionRetriever
from core.prompt_renderer import PromptRenderer


class ToyTokenizer:
    def __call__(self, texts, **kwargs):
        del kwargs
        return {
            "input_ids": torch.ones((len(texts), 2), dtype=torch.long),
            "attention_mask": torch.ones((len(texts), 2), dtype=torch.long),
        }


class DummyT5Encoder(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.config = SimpleNamespace(d_model=hidden_size)
        self.anchor = nn.Parameter(torch.zeros(()))


def _sample_and_registry(tmp_path):
    categories_path = tmp_path / "categories.json"
    categories_path.write_text(
        json.dumps({"base": {"inclusion": "Bases.", "notes": "N/A"}}),
        encoding="utf-8",
    )
    sample = {
        "reaction": "CCO>>CC=O",
        "reaction_text": "CCO>>CC=O",
        "positive_categories": ["base"],
        "positive_reagents_by_category": {
            "base": [{"iupac": "potassium carbonate", "smiles": "O=C([O-])[O-].[K+].[K+]"}],
        },
    }
    registry = HierarchicalConditionRegistry.from_samples(
        [sample],
        categories_path=str(categories_path),
        prompt_renderer=PromptRenderer(reaction_version="R0"),
    )
    return sample, registry


def test_graph_batch_builds_paired_directed_bonds_and_keeps_fragments():
    batch = batch_molecule_graphs(["CCO", "[Na+].[Cl-]"])

    assert batch["num_graphs"] == 2
    assert batch["atom_features"].shape[0] == 5
    assert batch["bond_features"].shape[0] == 4
    assert torch.equal(batch["reverse_bonds"], torch.tensor([1, 0, 3, 2]))
    assert torch.equal(batch["atom_to_graph"], torch.tensor([0, 0, 0, 1, 1]))


def test_dmpnn_handles_bonded_and_single_atom_molecules_with_gradients():
    graph_batch = batch_molecule_graphs(["CCO", "[Na+]"])
    encoder = DirectedMessagePassingEncoder(hidden_size=32, depth=3, dropout=0.0)

    embeddings = encoder(**graph_batch).last_hidden_state.squeeze(1)
    embeddings.sum().backward()

    assert embeddings.shape == (2, 32)
    assert encoder.input_layer.weight.grad is not None
    assert torch.isfinite(embeddings).all()


def test_dmpnn_uses_zero_feature_pseudo_atom_for_none_reagents():
    batch = batch_molecule_graphs(["none::ligand", "CCO", "none::base"])

    assert batch["num_graphs"] == 3
    none_atom_rows = torch.tensor([0, 4])
    assert torch.count_nonzero(batch["atom_features"][none_atom_rows]).item() == 0
    assert torch.equal(batch["atom_to_graph"], torch.tensor([0, 1, 1, 1, 2]))


def test_collator_emits_dmpnn_graph_tensors(tmp_path):
    sample, registry = _sample_and_registry(tmp_path)
    collator = HierarchicalConditionDataCollator(
        tokenizer=ToyTokenizer(),
        registry=registry,
        reagent_encoder_type="dmpnn",
    )

    batch = collator([sample])

    assert "backbone_features" not in batch["reagents"]
    assert batch["reagents"]["num_graphs"] == 1
    assert batch["reagents"]["atom_features"].shape[0] == 6


def test_config_switch_uses_trainable_dmpnn_without_reagent_text_encoder(monkeypatch):
    monkeypatch.setattr(
        "core.hierarchical_condition_retriever.T5EncoderModel.from_pretrained",
        lambda *args, **kwargs: DummyT5Encoder(),
    )
    model = HierarchicalConditionRetriever(
        model_path="unused",
        reaction_encoder_type="drfp",
        reagent_encoder_type="dmpnn",
        reaction_prompt="R0",
        drfp_fingerprint_size=128,
        dmpnn_hidden_size=48,
        dmpnn_depth=2,
        embedding_dim=32,
        projection_hidden_dim=16,
        freeze_encoders=True,
    )

    embeddings = model.encode_reagents(
        [
            {"iupac": "ethanol", "smiles": "CCO"},
            {"iupac": "sodium chloride", "smiles": "[Na+].[Cl-]"},
        ]
    )

    model.validate_trainable_strategy()
    assert isinstance(model.reagent_encoder, DirectedMessagePassingEncoder)
    assert model.config.reagent_prompt == "G0"
    assert model.prompt_renderer.reagent_version == "G0"
    assert any(parameter.requires_grad for parameter in model.reagent_encoder.parameters())
    assert embeddings.shape == (2, 32)
    assert torch.allclose(embeddings.norm(dim=-1), torch.ones(2), atol=1e-5)
