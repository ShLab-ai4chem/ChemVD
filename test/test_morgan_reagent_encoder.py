import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.hierarchical_condition_data import (
    HierarchicalConditionDataCollator,
    HierarchicalConditionDataset,
    HierarchicalConditionRegistry,
)
from core.hierarchical_condition_retriever import HierarchicalConditionRetriever
from core.prompt_renderer import PromptRenderer
from core.reaction_features import encode_morgan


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


def test_encode_morgan_returns_deterministic_float_features():
    smiles = ["CCO", "O=C([O-])[O-].[K+].[K+]"]
    first = encode_morgan(smiles, fingerprint_size=128, radius=2)
    second = encode_morgan(smiles, fingerprint_size=128, radius=2)

    assert first.shape == (2, 128)
    assert first.dtype == torch.float32
    assert torch.equal(first, second)
    assert set(torch.unique(first).tolist()) <= {0.0, 1.0}


def test_encode_morgan_uses_zero_features_for_none_without_rdkit_parsing():
    features = encode_morgan(
        ["none::ligand", "CCO", "none::base"],
        fingerprint_size=128,
        radius=2,
    )

    assert features.shape == (3, 128)
    assert torch.count_nonzero(features[0]).item() == 0
    assert torch.count_nonzero(features[1]).item() > 0
    assert torch.count_nonzero(features[2]).item() == 0


def test_training_like_raw_nothing_is_canonicalized_by_category(tmp_path, monkeypatch):
    processor_globals = HierarchicalConditionDataset._process_sample.__globals__
    monkeypatch.setitem(
        processor_globals,
        "canonicalize_smiles",
        lambda smiles: str(smiles or "").strip(),
    )
    monkeypatch.setitem(
        processor_globals,
        "create_reaction_smiles",
        lambda reactants_smiles, products_smiles: (
            f"{'.'.join(reactants_smiles)}>>{'.'.join(products_smiles)}"
        ),
    )
    categories_path = tmp_path / "categories.json"
    categories_path.write_text(
        json.dumps({"ligand": {"inclusion": "Ligands.", "notes": "N/A"}}),
        encoding="utf-8",
    )
    raw_sample = {
        "positive": {
            "Reactant": [{"iupac": "reactant", "smiles": "R"}],
            "Product": [{"iupac": "product", "smiles": "P"}],
            "Ligand": [{"iupac": "Nothing", "smiles": ""}],
        }
    }

    processed, _ = HierarchicalConditionDataset.build_sample_like_training(
        raw_sample,
        categories_path=str(categories_path),
    )

    assert processed is not None
    assert processed["positive_reagents_by_category"]["ligand"] == [
        {"iupac": "No ligand", "smiles": ""}
    ]


def test_collator_emits_morgan_backbone_features(tmp_path):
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
            "base": [{"iupac": "water", "smiles": "O"}],
        },
    }
    registry = HierarchicalConditionRegistry.from_samples(
        [sample],
        categories_path=str(categories_path),
        prompt_renderer=PromptRenderer(reaction_version="R0"),
    )
    collator = HierarchicalConditionDataCollator(
        tokenizer=ToyTokenizer(),
        registry=registry,
        reagent_encoder_type="morgan",
        morgan_fingerprint_size=128,
        morgan_radius=2,
    )

    batch = collator([sample])

    assert set(batch["reagents"]) == {"backbone_features"}
    assert batch["reagents"]["backbone_features"].shape == (1, 128)


def test_collator_emits_zero_morgan_features_for_none_reagent(tmp_path):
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
            "base": [{"iupac": "No base", "smiles": ""}],
        },
    }
    registry = HierarchicalConditionRegistry.from_samples(
        [sample],
        categories_path=str(categories_path),
        prompt_renderer=PromptRenderer(reaction_version="R0"),
    )
    collator = HierarchicalConditionDataCollator(
        tokenizer=ToyTokenizer(),
        registry=registry,
        reagent_encoder_type="morgan",
        morgan_fingerprint_size=128,
        morgan_radius=2,
    )

    batch = collator([sample])

    assert registry.reagent_key("No base", "") == "none::base"
    assert batch["reagents"]["backbone_features"].shape == (1, 128)
    assert torch.count_nonzero(batch["reagents"]["backbone_features"]).item() == 0


def test_model_uses_morgan_without_reagent_text_encoder(monkeypatch):
    monkeypatch.setattr(
        "core.hierarchical_condition_retriever.T5EncoderModel.from_pretrained",
        lambda *args, **kwargs: DummyT5Encoder(),
    )
    model = HierarchicalConditionRetriever(
        model_path="unused",
        reaction_encoder_type="drfp",
        reagent_encoder_type="morgan",
        reaction_prompt="R0",
        drfp_fingerprint_size=128,
        morgan_fingerprint_size=128,
        embedding_dim=32,
        projection_hidden_dim=16,
        freeze_encoders=True,
    )

    embeddings = model.encode_reagents([{"iupac": "ethanol", "smiles": "CCO"}])

    assert model.config.reagent_prompt == "G0"
    assert model.prompt_renderer.reagent_version == "G0"
    assert embeddings.shape == (1, 32)
    assert torch.allclose(embeddings.norm(dim=-1), torch.ones(1), atol=1e-5)


def test_model_projects_zero_morgan_none_features(monkeypatch):
    monkeypatch.setattr(
        "core.hierarchical_condition_retriever.T5EncoderModel.from_pretrained",
        lambda *args, **kwargs: DummyT5Encoder(),
    )
    model = HierarchicalConditionRetriever(
        model_path="unused",
        reaction_encoder_type="drfp",
        reagent_encoder_type="morgan",
        reaction_prompt="R0",
        drfp_fingerprint_size=128,
        morgan_fingerprint_size=128,
        embedding_dim=32,
        projection_hidden_dim=16,
        freeze_encoders=True,
    )
    projected_inputs = []
    hook = model.reagent_proj.register_forward_pre_hook(
        lambda module, args: projected_inputs.append(args[0].detach().clone())
    )

    try:
        embedding = model.encode_reagents([{"iupac": "No ligand", "smiles": ""}])
    finally:
        hook.remove()

    assert len(projected_inputs) == 1
    assert projected_inputs[0].shape == (1, 128)
    assert torch.count_nonzero(projected_inputs[0]).item() == 0
    assert embedding.shape == (1, 32)
    assert torch.allclose(embedding.norm(dim=-1), torch.ones(1), atol=1e-5)


def test_model_uses_record_smiles_for_morgan(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "core.hierarchical_condition_retriever.T5EncoderModel.from_pretrained",
        lambda *args, **kwargs: DummyT5Encoder(),
    )
    categories_path = tmp_path / "categories.json"
    categories_path.write_text(
        json.dumps({"base": {"inclusion": "Bases.", "notes": "N/A"}}),
        encoding="utf-8",
    )
    sample = {
        "positive_reagents_by_category": {
            "base": [{"iupac": "ethanol", "smiles": "CCO"}],
        },
    }
    registry = HierarchicalConditionRegistry.from_samples(
        [sample],
        categories_path=str(categories_path),
        prompt_renderer=PromptRenderer(),
    )
    reagent_record = registry.get_reagent_record(0)
    assert reagent_record.text.startswith("IUPAC:")
    text_model = SimpleNamespace(
        prompt_renderer=PromptRenderer(reagent_version="G1"),
    )
    assert HierarchicalConditionRetriever._reagent_to_text(
        text_model,
        reagent_record,
    ).startswith("Chemical reagent")

    model = HierarchicalConditionRetriever(
        model_path="unused",
        reagent_encoder_type="morgan",
        morgan_fingerprint_size=128,
        embedding_dim=32,
        projection_hidden_dim=16,
        freeze_encoders=True,
    )

    embeddings = model.encode_reagents([reagent_record])

    assert embeddings.shape == (1, 32)
