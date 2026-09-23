import json

import pytest

from evaluate_category_fixed_label import (
    FIXED_LABELS,
    load_checkpoint_model_definition,
    load_examples,
    summarize_results,
)


def test_load_suzuki_uses_only_positive_reactants_and_products(tmp_path):
    path = tmp_path / "suzuki.jsonl"
    path.write_text(
        json.dumps(
            {
                "original_index": 7,
                "positive": {
                    "Reactant": [{"smiles": "CC"}, {"smiles": "O"}],
                    "Product": [{"smiles": "CCO"}],
                    "Catalyst": [{"smiles": "[Pd]"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    example = load_examples(path, "Suzuki")[0]

    assert example.reaction == "CC.O>>CCO"
    assert example.original_index == 7
    assert example.truth_categories == FIXED_LABELS["Suzuki"]


def test_load_buchwald_drops_agents(tmp_path):
    path = tmp_path / "buchwald.jsonl"
    path.write_text(
        json.dumps({"data": {"smiles": "CC.N>[Pd].O>CCN"}}) + "\n",
        encoding="utf-8",
    )

    example = load_examples(path, "Buchwald")[0]

    assert example.reaction == "CC.N>>CCN"
    assert example.truth_categories == FIXED_LABELS["Buchwald"]


def test_summarize_results_reports_topk_truth_coverage():
    results = [
        {"truth_count": 4, "truth_hits": 3, "truth_coverage": 0.75, "top_categories": [1] * 5},
        {"truth_count": 4, "truth_hits": 4, "truth_coverage": 1.0, "top_categories": [1] * 5},
    ]

    metrics = summarize_results(results, 5)

    assert metrics["truth_coverage@5"] == pytest.approx(7 / 8)
    assert metrics["macro_truth_coverage@5"] == pytest.approx(0.875)
    assert metrics["precision@5"] == pytest.approx(0.7)
    assert metrics["all_truth_hit_rate@5"] == pytest.approx(0.5)


def test_checkpoint_model_definition_selects_saved_architecture(tmp_path):
    model_type = "HierarchicalConditionRetriever"
    expected_arch = "hierarchical"
    checkpoint_dir = tmp_path / "checkpoint-10"
    checkpoint_dir.mkdir()
    weights = checkpoint_dir / "trainable_weights.safetensors"
    weights.write_bytes(b"weights")
    metadata = {
        "model_type": model_type,
        "model_config": {"model_path": "/models/checkpoint-specific"},
    }
    (checkpoint_dir / "model_config.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )

    model_cfg, model_arch, resolved_weights = load_checkpoint_model_definition(weights)

    assert model_cfg == metadata["model_config"]
    assert model_arch == expected_arch
    assert resolved_weights == weights


def test_checkpoint_model_definition_rejects_unsupported_model_type(tmp_path):
    checkpoint_dir = tmp_path / "checkpoint-10"
    checkpoint_dir.mkdir()
    weights = checkpoint_dir / "trainable_weights.safetensors"
    weights.write_bytes(b"weights")
    (checkpoint_dir / "model_config.json").write_text(
        json.dumps({"model_type": "TriModalConditionRetriever", "model_config": {}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported model_type"):
        load_checkpoint_model_definition(weights)


def test_checkpoint_model_definition_requires_saved_metadata(tmp_path):
    weights = tmp_path / "trainable_weights.safetensors"
    weights.write_bytes(b"weights")

    with pytest.raises(FileNotFoundError, match="model_config.json"):
        load_checkpoint_model_definition(weights)
