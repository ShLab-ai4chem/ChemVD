from types import SimpleNamespace

import pytest
import torch

from core.utils.closed_csv_space_metrics import (
    evaluate_closed_csv_subspace,
    score_closed_candidate_pool,
    select_reagent_count,
)
from core.utils.manual_csv_eval_data import (
    CandidatePool,
    ManualCsvDataset,
    ReagentCandidate,
    build_observed_only_csv_pool,
)


def _dataset(*, missing_last_yield: bool = False) -> ManualCsvDataset:
    rows = []
    yields = [80, 90, 20, 95, 10, 20, 30, 40]
    index = 0
    for base in ("A", "B", "C", "D"):
        for catalyst in ("X", "Y"):
            is_negative = base == "D"
            value = "" if missing_last_yield and index == 7 else str(yields[index])
            rows.append(
                {
                    "Base": base,
                    "Catalyst": catalyst,
                    "Yield": value,
                    "is_explicit_negative": "1" if is_negative else "0",
                    "negative_dimensions": '["Base"]' if is_negative else "[]",
                    "negative_reagents": '{"Base":"D"}' if is_negative else "{}",
                }
            )
            index += 1
    return ManualCsvDataset(
        entry=SimpleNamespace(dataset_id="toy", reaction_type="", name="toy"),
        rows=rows,
        smiles_rows=[],
        columns=["Base", "Catalyst", "Yield"],
        condition_columns=["Base", "Catalyst"],
        identity_columns=[],
        target_columns=["Yield"],
        normalized_categories={"Base": "Base", "Catalyst": "Catalyst"},
        reaction="",
        reagent_smiles_by_column_value={},
    )


def _ranking():
    return {
        "Base": [
            {"key": f"iupac::{name.lower()}", "name": name, "score": 1.0 - index / 10}
            for index, name in enumerate(("A", "B", "C", "D"))
        ],
        "Catalyst": [
            {"key": f"iupac::{name.lower()}", "name": name, "score": 1.0 - index / 10}
            for index, name in enumerate(("X", "Y"))
        ],
    }


def test_budget_uses_round_half_up_and_never_selects_zero():
    assert select_reagent_count(4, 0.8) == 3
    assert select_reagent_count(10, 0.5) == 5
    assert select_reagent_count(4, 0.1) == 1
    assert select_reagent_count(5, 0.5) == 3


def test_scoring_uses_given_categories_without_category_prediction(monkeypatch):
    candidates = {
        "Base": [
            ReagentCandidate("Base", "A"),
            ReagentCandidate("Base", "B"),
            ReagentCandidate("base", "No base"),
        ],
        "Catalyst": [ReagentCandidate("Catalyst", "X")],
    }
    pool = CandidatePool(
        pool_name="closed",
        dataset_id="toy",
        candidates_by_category=candidates,
        observed_keys_by_category={
            category: {candidate.key for candidate in values}
            for category, values in candidates.items()
        },
        distractor_source="none",
    )

    class FakeModel:
        def build_inference_index(self, **kwargs):
            return {}

        def encode_reactions(self, *args, **kwargs):
            return torch.tensor([[1.0]])

        def retrieve_reagents_for_category(self, *, category, **kwargs):
            return [
                {"iupac": candidate.name, "smiles": candidate.smiles, "score": 1.0 - index}
                for index, candidate in enumerate(candidates[category])
            ]

        def hierarchical_predict(self, **kwargs):
            raise AssertionError("closed-space scoring must not infer categories")

    monkeypatch.setattr(
        "core.utils.closed_csv_space_metrics.pool_to_registry", lambda **kwargs: object()
    )
    ranked = score_closed_candidate_pool(
        pool=pool,
        reaction="reaction",
        model=FakeModel(),
        tokenizer=object(),
        categories_path="categories.json",
        device=torch.device("cpu"),
    )

    assert list(ranked) == ["Base", "Catalyst"]
    assert [item["key"] for item in ranked["Base"]] == [
        "iupac::a",
        "iupac::b",
        "none::base",
    ]


def test_closed_pool_uses_all_given_csv_categories_even_if_processed_samples_omit_one():
    dataset = _dataset()
    dataset.processed_samples = [
        {
            "original_index": 0,
            "positive_reagents_by_category": {
                "Base": [{"iupac": "A", "smiles": ""}],
            },
        }
    ]

    pool = build_observed_only_csv_pool(dataset)

    assert set(pool.candidates_by_category) == {"Base", "Catalyst"}
    assert {item.name for item in pool.candidates_by_category["Base"]} == {
        "A", "B", "C", "D",
    }
    assert {item.name for item in pool.candidates_by_category["Catalyst"]} == {"X", "Y"}


def test_closed_pool_reuses_processed_canonical_smiles_used_by_recorded_combos():
    dataset = ManualCsvDataset(
        entry=SimpleNamespace(dataset_id="cartesian", reaction_type="", name="cartesian"),
        rows=[
            {"Ligand": ligand, "Base": base, "Yield": "50"}
            for ligand in ("raw-ligand-a", "raw-ligand-b")
            for base in ("raw-base-a", "raw-base-b")
        ],
        smiles_rows=[],
        columns=["Ligand", "Base", "Yield"],
        condition_columns=["Ligand", "Base"],
        identity_columns=[],
        target_columns=["Yield"],
        normalized_categories={"Ligand": "Ligand", "Base": "Base"},
        reaction="",
        reagent_smiles_by_column_value={
            ("Ligand", "raw-ligand-a"): "C1=CC=CC=C1",
            ("Ligand", "raw-ligand-b"): "C1=CC=CN=C1",
            ("Base", "raw-base-a"): "[Na+].[OH-]",
            ("Base", "raw-base-b"): "[K+].[OH-]",
        },
    )
    dataset.processed_samples = [
        {
            "original_index": index,
            "yield": 0.5,
            "positive_reagents_by_category": {
                "Ligand": [{"iupac": ligand, "smiles": ligand_smiles}],
                "Base": [{"iupac": base, "smiles": base_smiles}],
            },
        }
        for index, (ligand, ligand_smiles, base, base_smiles) in enumerate(
            (
                ("ligand a", "c1ccccc1", "base a", "[OH-].[Na+]"),
                ("ligand a", "c1ccccc1", "base b", "[OH-].[K+]"),
                ("ligand b", "c1ccncc1", "base a", "[OH-].[Na+]"),
                ("ligand b", "c1ccncc1", "base b", "[OH-].[K+]"),
            )
        )
    ]

    pool = build_observed_only_csv_pool(dataset)
    pool_keys = {
        category: {candidate.key for candidate in candidates}
        for category, candidates in pool.candidates_by_category.items()
    }
    combo_keys = {
        category: {
            combo["reagents_by_category"][category].key
            for combo in dataset.recorded_combos()
        }
        for category in ("Ligand", "Base")
    }

    assert pool_keys == combo_keys
    assert {len(values) for values in pool_keys.values()} == {2}


def test_closed_metrics_match_cartesian_space_definitions():
    report = evaluate_closed_csv_subspace(
        dataset=_dataset(),
        ranked_by_category=_ranking(),
        reagent_budget_multiplier=1.0,
        high_yield_threshold=0.7,
    )

    assert set(report["metrics"]) == {
        "negative_sample_coverage",
        "high_yield_coverage",
        "yield_quality",
        "average_yield",
    }
    assert report["metrics"]["negative_sample_coverage"] == {
        "negative_combination_count": 2,
        "subspace_size": 8,
        "rate": pytest.approx(0.25),
    }
    assert report["metrics"]["high_yield_coverage"] == {
        "threshold": 0.7,
        "high_yield_combination_count": 3,
        "global_high_yield_combination_count": 3,
        "subspace_size": 8,
        "rate": pytest.approx(3 / 8),
        "recall": pytest.approx(1.0),
    }
    assert report["metrics"]["yield_quality"] == {
        "selected_space_max_yield": pytest.approx(0.95),
        "dataset_max_yield": pytest.approx(0.95),
        "selected_space_max_yield_ratio_to_dataset_max": pytest.approx(1.0),
    }
    assert report["metrics"]["average_yield"]["value"] == pytest.approx(0.48125)
    assert report["metrics"]["average_yield"]["complete"] is True


def test_average_yield_is_not_reported_from_an_incomplete_subspace():
    report = evaluate_closed_csv_subspace(
        dataset=_dataset(missing_last_yield=True),
        ranked_by_category=_ranking(),
        reagent_budget_multiplier=1.0,
        high_yield_threshold=0.7,
    )

    average = report["metrics"]["average_yield"]
    assert average["value"] is None
    assert average["complete"] is False
    assert average["missing_yield_count"] == 1
    assert report["metrics"]["high_yield_coverage"]["subspace_size"] == 8
