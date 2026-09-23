import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import core.hierarchical_condition_data as hierarchical_condition_data
from core.utils.manual_csv_eval_data import (
    CsvEvalEntry,
    ManualCsvDataset,
    build_observed_only_csv_pool,
    load_info_entries,
    load_manual_csv_datasets,
    pool_to_registry,
)


def _write_csv(path: Path, rows):
    header = list(rows[0].keys())
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(str(row.get(column, "")) for column in header))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_reaction_types_manifest_uses_group_key_for_dataset_reaction_type(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    info_path = tmp_path / "info.json"
    info_path.write_text(
        json.dumps(
            {
                "reaction_types": {
                    "suzuki": {
                        "type": "Suzuki Coupling",
                        "datasets": {
                            "sub-1": {
                                "path": str(dataset_dir),
                                "name": "Suzuki Sub 1",
                                "file": "reaction_dataset.csv",
                            }
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    entry = load_info_entries(str(info_path), require_reaction_types=True)[0]

    assert entry.dataset_id == "suzuki:sub-1"
    assert entry.reaction_type == "suzuki"
    assert entry.reaction_type_label == "Suzuki Coupling"


def test_closed_space_manifest_requires_reaction_types(tmp_path):
    info_path = tmp_path / "info.json"
    info_path.write_text(
        json.dumps({"datasets": {"case": {"path": str(tmp_path), "file": "reaction_dataset.csv"}}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="reaction_types"):
        load_info_entries(str(info_path), require_reaction_types=True)


def test_manual_csv_preserves_nothing_as_explicit_zero_morgan_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(hierarchical_condition_data, "canonicalize_smiles", lambda smiles: str(smiles or "").strip())
    monkeypatch.setattr(
        hierarchical_condition_data,
        "create_reaction_smiles",
        lambda reactants_smiles, products_smiles: f"{'.'.join(reactants_smiles)}>>{'.'.join(products_smiles)}",
    )

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    rows = [
        {
            "Reactant1": "Reactant A",
            "Reactant2": "Nothing",
            "Product": "Product A",
            "Ligand": "Nothing",
            "Base": "Base A",
            "Solvent": "Solvent A",
            "Yield": "75",
            "is_explicit_negative": "0",
        },
        {
            "Reactant1": "Reactant A",
            "Reactant2": "Nothing",
            "Product": "Product A",
            "Ligand": "Ligand A",
            "Base": "Base A",
            "Solvent": "Solvent A",
            "Yield": "80",
            "is_explicit_negative": "0",
        },
        {
            "Reactant1": "Reactant A",
            "Reactant2": "Nothing",
            "Product": "Product A",
            "Ligand": "Ligand A",
            "Base": "",
            "Solvent": "Solvent A",
            "Yield": "70",
            "is_explicit_negative": "0",
        },
    ]
    smiles_rows = [
        {
            "Reactant1": "R",
            "Reactant2": "Nothing",
            "Product": "P",
            "Ligand": "Nothing",
            "Base": "B",
            "Solvent": "S",
            "Yield": "75",
            "is_explicit_negative": "0",
        },
        {
            "Reactant1": "R",
            "Reactant2": "Nothing",
            "Product": "P",
            "Ligand": "L",
            "Base": "B",
            "Solvent": "S",
            "Yield": "80",
            "is_explicit_negative": "0",
        },
        {
            "Reactant1": "R",
            "Reactant2": "Nothing",
            "Product": "P",
            "Ligand": "L",
            "Base": "",
            "Solvent": "S",
            "Yield": "70",
            "is_explicit_negative": "0",
        },
    ]
    _write_csv(dataset_dir / "reaction_dataset.csv", rows)
    _write_csv(dataset_dir / "reaction_dataset_smiles.csv", smiles_rows)
    (dataset_dir / "names_maps.json").write_text(
        json.dumps({"L": "Ligand A", "B": "Base A", "S": "Solvent A"}),
        encoding="utf-8",
    )
    info_path = tmp_path / "info.json"
    info_path.write_text(
        json.dumps(
            {
                "datasets": {
                    "case": {
                        "path": str(dataset_dir),
                        "file": "reaction_dataset.csv",
                        "smiles_file": "reaction_dataset_smiles.csv",
                        "names_maps_file": "names_maps.json",
                        "identity_columns": ["Reactant1", "Reactant2", "Product"],
                        "target_columns": ["Yield"],
                        "exclude_cols": ["is_explicit_negative"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    datasets = load_manual_csv_datasets(
        info_json_path=str(info_path),
        categories_path=str(PROJECT_ROOT / "candidates/categories/categories.json"),
        strict_names_map=True,
    )

    dataset = datasets[0]
    assert dataset.rows[0]["Reactant2"] == ""
    assert dataset.rows[0]["Ligand"] == "No ligand"
    assert dataset.smiles_rows[0]["Reactant2"] == ""
    assert dataset.smiles_rows[0]["Ligand"] == "No ligand"
    assert dataset.metadata["missing_names_from_map"] == 0
    assert "is_explicit_negative" not in dataset.condition_columns
    assert dataset.reaction == "R>>P"

    first_sample = dataset.processed_samples[0]
    assert first_sample["positive_categories"] == ["base", "ligand", "solvent"]
    assert first_sample["positive_reagents_by_category"]["ligand"] == [
        {"iupac": "No ligand", "smiles": ""}
    ]

    first_combo = dataset.recorded_combos()[0]
    assert set(first_combo["reagents_by_category"]) == {"base", "ligand", "solvent"}
    assert first_combo["reagents_by_category"]["ligand"].key == "none::ligand"

    observed = dataset.observed_candidates_by_category()
    assert {candidate.name for candidate in observed["ligand"]} == {"Ligand A", "No ligand"}
    assert {candidate.name for candidate in observed["base"]} == {"Base A", "No base"}
    none_ligand = next(candidate for candidate in observed["ligand"] if candidate.key == "none::ligand")
    assert none_ligand.smiles == ""
    none_base = next(candidate for candidate in observed["base"] if candidate.key == "none::base")
    assert none_base.smiles == ""


def test_recorded_combos_fallback_preserves_empty_none_capable_categories():
    dataset = ManualCsvDataset(
        entry=CsvEvalEntry(dataset_id="case", path=".", name="case"),
        rows=[{"Ligand": "", "Base": "Base A", "Solvent": "Solvent A"}],
        smiles_rows=[],
        columns=["Ligand", "Base", "Solvent"],
        condition_columns=["Ligand", "Base", "Solvent"],
        identity_columns=[],
        target_columns=[],
        normalized_categories={"Ligand": "ligand", "Base": "base", "Solvent": "solvent"},
        reaction="R>>P",
        reagent_smiles_by_column_value={},
        processed_samples=[],
    )

    combos = dataset.recorded_combos()

    assert len(combos) == 1
    assert set(combos[0]["reagents_by_category"]) == {"ligand", "base", "solvent"}
    assert combos[0]["reagents_by_category"]["ligand"].key == "none::ligand"


def test_observed_only_csv_pool_uses_exact_dataset_candidates():
    dataset = ManualCsvDataset(
        entry=CsvEvalEntry(dataset_id="case", path=".", name="case"),
        rows=[
            {"Ligand": "Ligand B", "Base": "Base A"},
            {"Ligand": "Ligand A", "Base": "Base A"},
        ],
        smiles_rows=[],
        columns=["Ligand", "Base"],
        condition_columns=["Ligand", "Base"],
        identity_columns=[],
        target_columns=[],
        normalized_categories={"Ligand": "ligand", "Base": "base"},
        reaction="R>>P",
        reagent_smiles_by_column_value={},
        processed_samples=[],
    )

    pool = build_observed_only_csv_pool(dataset)

    assert pool.pool_name == "closed_csv_observed_pool"
    assert pool.metadata["eval_mode"] == "closed_csv_space"
    assert pool.metadata["candidate_pool_policy"] == "observed_only"
    assert set(pool.candidates_by_category) == {"ligand", "base"}
    assert {
        candidate.key
        for candidate in pool.candidates_by_category["ligand"]
    } == pool.observed_keys_by_category["ligand"]
    assert {
        candidate.key
        for candidates in pool.candidates_by_category.values()
        for candidate in candidates
    } == {
        key
        for keys in pool.observed_keys_by_category.values()
        for key in keys
    }


def test_manual_csv_preserves_unknown_condition_category(tmp_path, monkeypatch):
    monkeypatch.setattr(hierarchical_condition_data, "canonicalize_smiles", lambda smiles: str(smiles or "").strip())
    monkeypatch.setattr(
        hierarchical_condition_data,
        "create_reaction_smiles",
        lambda reactants_smiles, products_smiles: f"{'.'.join(reactants_smiles)}>>{'.'.join(products_smiles)}",
    )

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    rows = [
        {
            "Reactant1": "Reactant A",
            "Product": "Product A",
            "New Activator": "Activator A",
            "Yield": "80",
        }
    ]
    smiles_rows = [
        {
            "Reactant1": "R",
            "Product": "P",
            "New Activator": "A",
            "Yield": "80",
        }
    ]
    _write_csv(dataset_dir / "reaction_dataset.csv", rows)
    _write_csv(dataset_dir / "reaction_dataset_smiles.csv", smiles_rows)
    (dataset_dir / "names_maps.json").write_text(
        json.dumps({"A": "Activator A"}),
        encoding="utf-8",
    )
    info_path = tmp_path / "info.json"
    info_path.write_text(
        json.dumps(
            {
                "datasets": {
                    "case": {
                        "path": str(dataset_dir),
                        "file": "reaction_dataset.csv",
                        "smiles_file": "reaction_dataset_smiles.csv",
                        "names_maps_file": "names_maps.json",
                        "identity_columns": ["Reactant1", "Product"],
                        "target_columns": ["Yield"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    dataset = load_manual_csv_datasets(
        info_json_path=str(info_path),
        categories_path=str(PROJECT_ROOT / "candidates/categories/categories.json"),
        strict_names_map=True,
    )[0]
    assert dataset.normalized_categories["New Activator"] == "new_activator"
    assert dataset.processed_samples[0]["positive_categories"] == ["new_activator"]

    pool = build_observed_only_csv_pool(dataset)
    registry = pool_to_registry(
        pool=pool,
        categories_path=str(PROJECT_ROOT / "candidates/categories/categories.json"),
    )

    assert "new_activator" in pool.candidates_by_category
    assert registry.get_category_record("new_activator").name == "new_activator"
