import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from transformers import BertConfig, BertModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.hierarchical_condition_data import (
    HierarchicalConditionDataCollator,
    HierarchicalConditionRegistry,
)
from core.hierarchical_condition_retriever import HierarchicalConditionRetriever
from core.rxnfp import RXNFPTokenizer


RXNFP_MODEL_PATH = PROJECT_ROOT / "test" / "assets" / "rxnfp"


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


def _build_rxnfp_bert_checkpoint(directory: Path) -> Path:
    """Materialize a tiny randomly initialized BERT checkpoint for RXNFP tests.

    The published RXNFP BERT weights are a downloadable model artifact and are
    deliberately not committed to this repository, so the encoder tests build a
    throwaway checkpoint that reuses the committed vocabulary.
    """
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RXNFP_MODEL_PATH / "vocab.txt", directory / "vocab.txt")
    writer = BertModel(
        BertConfig(
            vocab_size=len((RXNFP_MODEL_PATH / "vocab.txt").read_text(encoding="utf-8").splitlines()),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=64,
        )
    )
    writer.save_pretrained(directory)
    return directory


def test_rxnfp_tokenizer_uses_smiles_tokens_and_special_tokens():
    tokenizer = RXNFPTokenizer.from_pretrained(RXNFP_MODEL_PATH)
    encoded = tokenizer(["CCO>>CC=O", "BrC>>C"], padding=True, return_tensors="pt")

    first_tokens = [
        tokenizer.vocab_list[token_id]
        for token_id in encoded["input_ids"][0][encoded["attention_mask"][0].bool()].tolist()
    ]
    assert first_tokens == ["[CLS]", "C", "C", "O", ">>", "C", "C", "=", "O", "[SEP]"]
    assert encoded["input_ids"].shape == encoded["attention_mask"].shape
    assert encoded["token_type_ids"].shape == encoded["input_ids"].shape


def test_rxnfp_tokenizer_treats_none_reagent_keys_as_empty_chemical_sequences(tmp_path):
    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\nn\n:\n", encoding="utf-8")
    tokenizer = RXNFPTokenizer(str(vocab_path))
    encoded = tokenizer(["none::ligand", "none::base"], padding=True, return_tensors="pt")

    active_tokens = [
        [
            tokenizer.vocab_list[token_id]
            for token_id in row[mask.bool()].tolist()
        ]
        for row, mask in zip(encoded["input_ids"], encoded["attention_mask"])
    ]
    assert active_tokens == [["[CLS]", "[SEP]"], ["[CLS]", "[SEP]"]]


def test_collator_emits_rxnfp_token_ids(tmp_path):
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
        reaction_encoder_type="rxnfp",
        rxnfp_model_path=str(RXNFP_MODEL_PATH),
    )

    batch = collator([sample])

    assert set(batch["reactions"]) == {"input_ids", "attention_mask", "token_type_ids"}
    assert batch["reactions"]["input_ids"].shape[0] == 1
    assert batch["reactions"]["input_ids"][0, 0].item() == 12  # [CLS]


def test_model_runs_rxnfp_in_current_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "core.hierarchical_condition_retriever.T5EncoderModel.from_pretrained",
        lambda *args, **kwargs: DummyT5Encoder(),
    )
    model = HierarchicalConditionRetriever(
        model_path="unused",
        backbone_type="t5",
        reaction_encoder_type="rxnfp",
        rxnfp_model_path=str(_build_rxnfp_bert_checkpoint(tmp_path / "rxnfp")),
        pooling_type="last",
        embedding_dim=32,
        projection_hidden_dim=16,
        freeze_encoders=True,
    )

    embeddings = model.encode_reactions(["CCO>>CC=O"])

    assert embeddings.shape == (1, 32)
    assert torch.allclose(embeddings.norm(dim=-1), torch.ones(1), atol=1e-5)
    assert all(not parameter.requires_grad for parameter in model.reaction_encoder.parameters())
