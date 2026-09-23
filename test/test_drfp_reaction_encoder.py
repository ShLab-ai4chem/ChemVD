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
    HierarchicalConditionRegistry,
)
from core.hierarchical_condition_retriever import HierarchicalConditionRetriever
from core.reaction_features import encode_drfp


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


def test_encode_drfp_returns_deterministic_float_features():
    reactions = ["CCO>>CC=O", "CCBr.B(O)O>>CCB"]
    first = encode_drfp(reactions, fingerprint_size=128, radius=3)
    second = encode_drfp(reactions, fingerprint_size=128, radius=3)

    assert first.shape == (2, 128)
    assert first.dtype == torch.float32
    assert torch.equal(first, second)
    assert set(torch.unique(first).tolist()) <= {0.0, 1.0}


def test_collator_emits_drfp_backbone_features(tmp_path):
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
    )
    collator = HierarchicalConditionDataCollator(
        tokenizer=ToyTokenizer(),
        registry=registry,
        reaction_encoder_type="drfp",
        drfp_fingerprint_size=128,
        drfp_radius=3,
    )

    batch = collator([sample])

    assert set(batch["reactions"]) == {"backbone_features"}
    assert batch["reactions"]["backbone_features"].shape == (1, 128)


def test_model_uses_drfp_without_calling_reaction_text_encoder(monkeypatch):
    monkeypatch.setattr(
        "core.hierarchical_condition_retriever.T5EncoderModel.from_pretrained",
        lambda *args, **kwargs: DummyT5Encoder(),
    )
    model = HierarchicalConditionRetriever(
        model_path="unused",
        reaction_encoder_type="drfp",
        drfp_fingerprint_size=128,
        drfp_radius=3,
        embedding_dim=32,
        projection_hidden_dim=16,
        freeze_encoders=True,
    )

    embeddings = model.encode_reactions(["CCO>>CC=O"])

    assert embeddings.shape == (1, 32)
    assert torch.allclose(embeddings.norm(dim=-1), torch.ones(1), atol=1e-5)
