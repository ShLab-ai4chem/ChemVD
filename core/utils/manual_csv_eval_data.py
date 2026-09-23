from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from core.hierarchical_condition_data import HierarchicalConditionDataset, HierarchicalConditionRegistry
from core.reagent_sentinels import (
    is_none_source_value,
    none_category_from_name,
    none_reagent_key,
    none_reagent_name,
    normalize_none_category,
)


IGNORED_IDENTITY_LIKE_COLUMNS = {"reagent", "substrate", "electrophile", "nucleophile"}
DEFAULT_TARGET_COLUMNS = {"yield", "y", "score", "conversion", "selectivity"}
REACTION_GROUPING_CHOICES = {"strict_single", "split", "first"}
MISSING_CSV_TOKENS = {"", "nothing", "none", "nan", "na", "n/a", "null"}


def load_manifest_evaluation_output_dirs(path: str) -> Dict[str, str]:
    """Load optional evaluation output directories declared by a CSV manifest."""
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    metadata = payload.get("metadata") if isinstance(payload, Mapping) else None
    configured = (
        metadata.get("evaluation_output_dirs")
        if isinstance(metadata, Mapping)
        else None
    )
    if configured is None:
        return {}
    if not isinstance(configured, Mapping):
        raise ValueError("metadata.evaluation_output_dirs must be a JSON object.")
    return {
        str(key): str(value)
        for key, value in configured.items()
        if str(value).strip()
    }


def _normalize_csv_cell(value: object) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in MISSING_CSV_TOKENS else text


@dataclass(frozen=True)
class CsvEvalEntry:
    dataset_id: str
    path: str
    name: str
    reaction_type: str = ""
    reaction_type_label: str = ""
    file: Optional[str] = None
    smiles_file: Optional[str] = None
    names_maps_file: Optional[str] = None
    condition_columns: Optional[List[str]] = None
    exclude_cols: List[str] = field(default_factory=list)
    target_columns: List[str] = field(default_factory=list)
    identity_columns: List[str] = field(default_factory=list)

    @property
    def csv_path(self) -> Optional[str]:
        if not self.file:
            return None
        return os.path.join(self.path, self.file)

    @property
    def smiles_csv_path(self) -> Optional[str]:
        if not self.smiles_file:
            return None
        path = os.path.join(self.path, self.smiles_file)
        return path if os.path.isfile(path) else None

    @property
    def names_map_path(self) -> Optional[str]:
        if not self.names_maps_file:
            return None
        path = os.path.join(self.path, self.names_maps_file)
        return path if os.path.isfile(path) else None


@dataclass(frozen=True)
class ReagentCandidate:
    category: str
    name: str
    smiles: str = ""
    source_dataset_ids: Tuple[str, ...] = ()
    source_reaction_types: Tuple[str, ...] = ()

    @property
    def key(self) -> str:
        none_category = none_category_from_name(self.name)
        if (
            none_category is not None
            and none_category == normalize_none_category(self.category)
            and not self.smiles.strip()
        ):
            return str(none_reagent_key(none_category))
        smiles = self.smiles.strip()
        if smiles:
            return f"smiles::{smiles}"
        return f"iupac::{self.name.strip().lower()}"

    @property
    def encoding_type(self) -> str:
        return "zero_morgan" if self.key.startswith("none::") else "molecule"

    def to_registry_reagent(self) -> Dict[str, str]:
        return {"iupac": self.name.strip(), "smiles": self.smiles.strip()}


@dataclass
class ManualCsvDataset:
    entry: CsvEvalEntry
    rows: List[Dict[str, str]]
    smiles_rows: List[Dict[str, str]]
    columns: List[str]
    condition_columns: List[str]
    identity_columns: List[str]
    target_columns: List[str]
    normalized_categories: Dict[str, str]
    reaction: str
    reagent_smiles_by_column_value: Dict[Tuple[str, str], str]
    processed_samples: List[Dict[str, object]] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)

    def observed_candidates_by_category(self) -> Dict[str, List[ReagentCandidate]]:
        candidates: Dict[str, Dict[str, ReagentCandidate]] = {}
        if self.processed_samples:
            for sample in self.processed_samples:
                raw_reagents = sample.get("positive_reagents_by_category", {})
                if not isinstance(raw_reagents, Mapping):
                    continue
                for category, reagents in raw_reagents.items():
                    bucket = candidates.setdefault(str(category), {})
                    for reagent in reagents:
                        if not isinstance(reagent, Mapping):
                            continue
                        candidate = ReagentCandidate(
                            category=str(category),
                            name=str(reagent.get("iupac", "") or "").strip(),
                            smiles=str(reagent.get("smiles", "") or "").strip(),
                            source_dataset_ids=(self.entry.dataset_id,),
                            source_reaction_types=(self.entry.reaction_type,),
                        )
                        bucket.setdefault(candidate.key, candidate)
            return {category: list(bucket.values()) for category, bucket in candidates.items()}

        for column in self.condition_columns:
            category = self.normalized_categories[column]
            bucket = candidates.setdefault(category, {})
            for row in self.rows:
                value = _normalize_csv_cell(row.get(column, ""))
                if not value:
                    value = str(none_reagent_name(category) or "")
                    if not value:
                        continue
                smiles = self.reagent_smiles_by_column_value.get((column, value), "")
                candidate = ReagentCandidate(
                    category=category,
                    name=value,
                    smiles=smiles,
                    source_dataset_ids=(self.entry.dataset_id,),
                    source_reaction_types=(self.entry.reaction_type,),
                )
                bucket.setdefault(candidate.key, candidate)
        return {category: list(bucket.values()) for category, bucket in candidates.items()}

    def recorded_combos(self) -> List[Dict[str, object]]:
        combos: List[Dict[str, object]] = []
        samples_by_index = {
            int(sample.get("original_index", index)): sample
            for index, sample in enumerate(self.processed_samples)
        }
        for row_index, row in enumerate(self.rows):
            processed_sample = samples_by_index.get(row_index)
            reagents_by_category: Dict[str, ReagentCandidate] = {}
            skip = False
            if processed_sample is not None:
                raw_reagents = processed_sample.get("positive_reagents_by_category", {})
                if isinstance(raw_reagents, Mapping):
                    for category, reagents in raw_reagents.items():
                        if not reagents:
                            skip = True
                            break
                        reagent = list(reagents)[0]
                        if not isinstance(reagent, Mapping):
                            skip = True
                            break
                        reagents_by_category[str(category)] = ReagentCandidate(
                            category=str(category),
                            name=str(reagent.get("iupac", "") or "").strip(),
                            smiles=str(reagent.get("smiles", "") or "").strip(),
                            source_dataset_ids=(self.entry.dataset_id,),
                            source_reaction_types=(self.entry.reaction_type,),
                        )
            else:
                for column in self.condition_columns:
                    value = _normalize_csv_cell(row.get(column, ""))
                    if not value:
                        category = self.normalized_categories[column]
                        value = str(none_reagent_name(category) or "")
                        if not value:
                            continue
                    category = self.normalized_categories[column]
                    smiles = self.reagent_smiles_by_column_value.get((column, value), "")
                    candidate = ReagentCandidate(
                        category=category,
                        name=value,
                        smiles=smiles,
                        source_dataset_ids=(self.entry.dataset_id,),
                        source_reaction_types=(self.entry.reaction_type,),
                    )
                    reagents_by_category[category] = candidate
            if skip:
                continue
            if not reagents_by_category:
                continue
            yield_value = None
            if processed_sample is not None and "yield" in processed_sample:
                yield_value = processed_sample.get("yield")
            for column in self.target_columns:
                if yield_value is None and column in row and str(row[column]).strip():
                    yield_value = row[column]
                    break
            combos.append(
                {
                    "row_index": row_index,
                    "yield": yield_value,
                    "reaction": str(processed_sample.get("reaction", "") if processed_sample else ""),
                    "is_explicit_negative": _normalize_csv_cell(
                        row.get("is_explicit_negative", "")
                    ) == "1",
                    "is_unmeasured": _normalize_csv_cell(row.get("is_unmeasured", "")) == "1",
                    "negative_dimensions": _normalize_csv_cell(
                        row.get("negative_dimensions", "")
                    ),
                    "negative_reagents": _normalize_csv_cell(row.get("negative_reagents", "")),
                    "reagents_by_category": reagents_by_category,
                    "signature": combo_signature(reagents_by_category),
                }
            )
        return combos


@dataclass
class CandidatePool:
    pool_name: str
    dataset_id: str
    candidates_by_category: Dict[str, List[ReagentCandidate]]
    observed_keys_by_category: Dict[str, Set[str]]
    distractor_source: str
    metadata: Dict[str, object] = field(default_factory=dict)


def combo_signature(reagents_by_category: Mapping[str, ReagentCandidate]) -> Tuple[Tuple[str, str], ...]:
    return tuple(sorted((category, candidate.key) for category, candidate in reagents_by_category.items()))


def _read_csv_rows(path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            normalized_row: Dict[str, str] = {}
            for key, value in row.items():
                column = str(key)
                none_category = normalize_none_category(column)
                if none_category is not None and is_none_source_value(value):
                    normalized_row[column] = str(none_reagent_name(none_category))
                else:
                    normalized_row[column] = _normalize_csv_cell(value)
            rows.append(normalized_row)
        return list(reader.fieldnames or []), rows


def _load_names_map(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, Mapping):
        for key in ("smiles_to_name", "names_map", "name_map", "names_maps"):
            nested = payload.get(key)
            if isinstance(nested, Mapping):
                payload = nested
                break
    if not isinstance(payload, Mapping):
        raise ValueError(f"names_maps_file must contain a JSON object: {path}")
    return {
        _normalize_csv_cell(smiles): _normalize_csv_cell(name)
        for smiles, name in payload.items()
        if _normalize_csv_cell(smiles)
    }


def _build_name_rows_from_smiles(
    smiles_rows: Sequence[Mapping[str, str]],
    names_map: Mapping[str, str],
    fallback_rows: Optional[Sequence[Mapping[str, str]]] = None,
    strict_names_map: bool = False,
    dataset_id: str = "",
    ignored_columns: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, str]], int]:
    name_rows: List[Dict[str, str]] = []
    missing_name_count = 0
    missing_examples: List[str] = []
    ignored_columns = set(ignored_columns or set())
    for row_index, smiles_row in enumerate(smiles_rows):
        fallback_row = fallback_rows[row_index] if fallback_rows and row_index < len(fallback_rows) else {}
        name_row: Dict[str, str] = {}
        for column, raw_smiles in smiles_row.items():
            smiles = _normalize_csv_cell(raw_smiles)
            fallback_name = _normalize_csv_cell(fallback_row.get(column, ""))
            none_category = normalize_none_category(column)
            if (
                none_category is not None
                and none_category_from_name(smiles) == none_category
            ):
                name_row[str(column)] = str(none_reagent_name(none_category))
                continue
            name = _normalize_csv_cell(names_map.get(smiles, ""))
            if not name:
                name = fallback_name or smiles
                if smiles and column not in ignored_columns:
                    missing_name_count += 1
                    if len(missing_examples) < 10:
                        missing_examples.append(
                            f"row_index={row_index}, column={column}, smiles={smiles}"
                        )
            name_row[str(column)] = name
        name_rows.append(name_row)
    if strict_names_map and missing_name_count:
        raise ValueError(
            f"{dataset_id}: {missing_name_count} non-empty SMILES cells are missing from names_maps_file. "
            f"Examples: {missing_examples}"
        )
    return name_rows, missing_name_count


def _entry_from_mapping(
    dataset_id: str,
    raw_entry: Mapping[str, object],
    defaults: Mapping[str, object],
) -> CsvEvalEntry:
    merged = {**dict(defaults), **dict(raw_entry)}
    return CsvEvalEntry(
        dataset_id=str(dataset_id),
        path=str(merged["path"]),
        name=str(merged.get("name", dataset_id)),
        reaction_type=str(merged.get("type", merged.get("reaction_type", ""))),
        reaction_type_label=str(merged.get("reaction_type_label", "")),
        file=str(merged["file"]) if merged.get("file") else None,
        smiles_file=str(merged["smiles_file"]) if merged.get("smiles_file") else None,
        names_maps_file=str(merged["names_maps_file"]) if merged.get("names_maps_file") else None,
        condition_columns=list(merged["condition_columns"]) if merged.get("condition_columns") else None,
        exclude_cols=list(merged.get("exclude_cols") or []),
        target_columns=list(merged.get("target_columns") or []),
        identity_columns=list(merged.get("identity_columns") or []),
    )


def _append_entries_from_datasets(
    entries: List[CsvEvalEntry],
    raw_datasets: Mapping[str, object],
    defaults: Mapping[str, object],
    dataset_id_prefix: str = "",
    reaction_type_key: Optional[str] = None,
) -> None:
    for dataset_id, raw_entry in raw_datasets.items():
        if dataset_id in {"defaults", "metadata", "reaction_types"}:
            continue
        if not isinstance(raw_entry, Mapping):
            raise ValueError(f"Dataset entry {dataset_id!r} must be an object.")
        normalized_id = f"{dataset_id_prefix}{dataset_id}"
        if reaction_type_key is not None:
            raw_type = raw_entry.get("reaction_type", raw_entry.get("type"))
            if raw_type is not None and str(raw_type) != reaction_type_key:
                raise ValueError(
                    f"Dataset entry {normalized_id!r} belongs to reaction_types.{reaction_type_key} "
                    f"but declares reaction_type/type={raw_type!r}."
                )
        entry = _entry_from_mapping(str(normalized_id), raw_entry, defaults)
        if reaction_type_key is not None:
            entry = replace(entry, reaction_type=reaction_type_key)
        entries.append(entry)


def load_info_entries(path: str, require_reaction_types: bool = False) -> List[CsvEvalEntry]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, Mapping):
        raise ValueError("info JSON must be an object.")

    root_defaults = dict(payload.get("defaults") or {})
    entries: List[CsvEvalEntry] = []

    raw_reaction_types = payload.get("reaction_types")
    if raw_reaction_types is not None:
        if not isinstance(raw_reaction_types, Mapping):
            raise ValueError("info JSON field 'reaction_types' must be an object.")
        for reaction_key, raw_group in raw_reaction_types.items():
            if not isinstance(raw_group, Mapping):
                raise ValueError(f"Reaction type group {reaction_key!r} must be an object.")
            group_defaults = {
                **root_defaults,
                "reaction_type": str(reaction_key),
                "reaction_type_label": str(raw_group.get("type", raw_group.get("reaction_type", "")) or ""),
                **dict(raw_group.get("defaults") or {}),
            }
            raw_datasets = raw_group.get("datasets")
            if not isinstance(raw_datasets, Mapping):
                raise ValueError(f"Reaction type group {reaction_key!r} must contain a 'datasets' object.")
            _append_entries_from_datasets(
                entries=entries,
                raw_datasets=raw_datasets,
                defaults=group_defaults,
                dataset_id_prefix=f"{reaction_key}:",
                reaction_type_key=str(reaction_key),
            )
    else:
        if require_reaction_types:
            raise ValueError("info JSON must contain 'reaction_types' for closed-space CSV evaluation.")
        raw_datasets = payload.get("datasets", payload)
        if not isinstance(raw_datasets, Mapping):
            raise ValueError("info JSON must be an object or contain a 'datasets' object.")
        _append_entries_from_datasets(entries=entries, raw_datasets=raw_datasets, defaults=root_defaults)

    if not entries:
        raise ValueError(f"No dataset entries found in {path}.")
    return entries


def _normalize_column_name(name: str) -> str:
    return str(name or "").strip().lower().replace(" ", "").replace("_", "")


def _is_reactant_column(column: str) -> bool:
    return _normalize_column_name(column).startswith("reactant")


def _is_product_column(column: str) -> bool:
    return _normalize_column_name(column).startswith("product")


def _is_reaction_identity_column(column: str) -> bool:
    return _is_reactant_column(column) or _is_product_column(column)


def _is_ignored_identity_like_column(column: str) -> bool:
    return _normalize_column_name(column) in IGNORED_IDENTITY_LIKE_COLUMNS


def _reaction_column_sort_key(column: str) -> Tuple[int, int, str]:
    normalized = _normalize_column_name(column)
    match = re.search(r"(\d+)", normalized)
    if not match:
        return (0, -1, normalized)
    return (1, int(match.group(1)), normalized)


def _infer_identity_columns(columns: Sequence[str], configured: Sequence[str]) -> List[str]:
    configured_set = set(configured)
    if configured_set:
        return [column for column in columns if column in configured_set and _is_reaction_identity_column(column)]
    return [column for column in columns if _is_reaction_identity_column(column)]


def _reaction_columns(identity_columns: Sequence[str]) -> Tuple[List[str], List[str]]:
    reactant_columns = sorted(
        [column for column in identity_columns if _is_reactant_column(column)],
        key=_reaction_column_sort_key,
    )
    product_columns = sorted(
        [column for column in identity_columns if _is_product_column(column)],
        key=_reaction_column_sort_key,
    )
    return reactant_columns, product_columns


def _dedupe_nonempty(values: Iterable[object]) -> List[str]:
    deduped: List[str] = []
    seen: Set[str] = set()
    for raw_value in values:
        value = _normalize_csv_cell(raw_value)
        if not value or value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def _reaction_audit_for_columns(columns: Sequence[str], identity_columns: Sequence[str]) -> Dict[str, object]:
    reactant_columns, product_columns = _reaction_columns(identity_columns)
    return {
        "reactant_columns_used": reactant_columns,
        "product_columns_used": product_columns,
        "ignored_identity_like_columns": [
            column for column in columns if _is_ignored_identity_like_column(column)
        ],
    }


def _infer_target_columns(columns: Sequence[str], configured: Sequence[str]) -> List[str]:
    configured_set = set(configured)
    if configured_set:
        return [column for column in columns if column in configured_set]
    return [
        column
        for column in columns
        if _normalize_column_name(column) in DEFAULT_TARGET_COLUMNS
    ]


def _infer_condition_columns(
    columns: Sequence[str],
    entry: CsvEvalEntry,
    identity_columns: Sequence[str],
    target_columns: Sequence[str],
) -> List[str]:
    if entry.condition_columns:
        missing = [column for column in entry.condition_columns if column not in columns]
        if missing:
            raise ValueError(f"{entry.dataset_id}: configured condition columns are missing: {missing}")
        return list(entry.condition_columns)

    excluded = set(identity_columns) | set(target_columns) | set(entry.exclude_cols)
    return [column for column in columns if column not in excluded]


def _build_reaction_from_smiles_row(
    row: Mapping[str, str],
    identity_columns: Sequence[str],
    dataset_id: str = "",
    row_index: int = 0,
    strict: bool = True,
) -> str:
    reactant_columns, product_columns = _reaction_columns(identity_columns)
    reactants = _dedupe_nonempty(row.get(column, "") for column in reactant_columns)
    products = _dedupe_nonempty(row.get(column, "") for column in product_columns)
    if strict and not reactants:
        raise ValueError(
            f"{dataset_id}: row_index={row_index} has no non-empty Reactant* columns "
            f"(columns={reactant_columns})."
        )
    if strict and not products:
        raise ValueError(
            f"{dataset_id}: row_index={row_index} has no non-empty Product* columns "
            f"(columns={product_columns})."
        )
    if not reactants or not products:
        return ""
    return f"{'.'.join(reactants)}>>{'.'.join(products)}"


def _build_reagent_smiles_lookup(
    rows: Sequence[Mapping[str, str]],
    smiles_rows: Sequence[Mapping[str, str]],
    condition_columns: Sequence[str],
) -> Dict[Tuple[str, str], str]:
    lookup: Dict[Tuple[str, str], str] = {}
    if not smiles_rows:
        return lookup
    for row, smiles_row in zip(rows, smiles_rows):
        for column in condition_columns:
            name = _normalize_csv_cell(row.get(column, ""))
            smiles = _normalize_csv_cell(smiles_row.get(column, ""))
            if none_category_from_name(name) is not None:
                continue
            if name and smiles:
                lookup.setdefault((column, name), smiles)
    return lookup


def _build_training_like_raw_sample(
    name_row: Mapping[str, str],
    smiles_row: Mapping[str, str],
    columns: Sequence[str],
    identity_columns: Sequence[str],
    target_columns: Sequence[str],
    row_index: int,
) -> Dict[str, object]:
    positive: Dict[str, List[Dict[str, str]]] = {}
    targets = set(target_columns)
    identities = set(identity_columns)
    for column in columns:
        if column in targets:
            continue
        name = _normalize_csv_cell(name_row.get(column, ""))
        smiles = _normalize_csv_cell(smiles_row.get(column, ""))
        column_none_category = normalize_none_category(column)
        if not name and not smiles and column_none_category is not None:
            name = str(none_reagent_name(column_none_category))
        none_category = none_category_from_name(name)
        if (
            none_category is not None
            and none_category == normalize_none_category(column)
        ):
            smiles = ""
        if not name and not smiles:
            continue
        component_key = column
        if column in identities:
            if _is_product_column(column):
                component_key = "product"
            elif _is_reactant_column(column):
                component_key = "reactant"
        positive.setdefault(component_key, []).append({"iupac": name, "smiles": smiles})

    sample: Dict[str, object] = {
        "positive": positive,
        "original_index": row_index,
    }
    for column in target_columns:
        value = _normalize_csv_cell(name_row.get(column, "") or smiles_row.get(column, ""))
        if value:
            sample["yield"] = value
            break
    return sample


def _build_processed_samples_like_training(
    rows: Sequence[Mapping[str, str]],
    smiles_rows: Sequence[Mapping[str, str]],
    columns: Sequence[str],
    identity_columns: Sequence[str],
    target_columns: Sequence[str],
    categories_path: str,
    merge_category: bool,
    preserve_unknown_categories: bool = False,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    processed_samples: List[Dict[str, object]] = []
    stats: Dict[str, int] = {}
    for row_index, row in enumerate(rows):
        smiles_row = smiles_rows[row_index] if row_index < len(smiles_rows) else row
        raw_sample = _build_training_like_raw_sample(
            name_row=row,
            smiles_row=smiles_row,
            columns=columns,
            identity_columns=identity_columns,
            target_columns=target_columns,
            row_index=row_index,
        )
        processed, sample_stats = HierarchicalConditionDataset.build_sample_like_training(
            sample=raw_sample,
            categories_path=categories_path,
            merge_category=merge_category,
            strict_unknown_category=False,
            preserve_unknown_categories=preserve_unknown_categories,
        )
        for key, value in sample_stats.items():
            stats[key] = stats.get(key, 0) + int(value)
        if processed is not None:
            processed_samples.append(processed)
    return processed_samples, stats


def load_manual_csv_datasets(
    info_json_path: str,
    categories_path: str,
    merge_category: bool = True,
    strict_names_map: bool = True,
    reaction_grouping: str = "strict_single",
    require_reaction_types: bool = False,
) -> List[ManualCsvDataset]:
    if reaction_grouping not in REACTION_GROUPING_CHOICES:
        raise ValueError(
            f"Unsupported reaction_grouping={reaction_grouping!r}; "
            f"expected one of {sorted(REACTION_GROUPING_CHOICES)}."
        )
    entries = load_info_entries(
        info_json_path,
        require_reaction_types=require_reaction_types,
    )
    normalizer = HierarchicalConditionRegistry(categories_path=categories_path)
    datasets: List[ManualCsvDataset] = []

    for entry in entries:
        if strict_names_map and entry.smiles_file and not entry.names_map_path:
            raise ValueError(
                f"{entry.dataset_id}: strict_names_map=true requires an existing names_maps_file "
                f"when smiles_file is used (configured={entry.names_maps_file!r})."
            )
        names_map = _load_names_map(entry.names_map_path)
        fallback_columns: List[str] = []
        fallback_rows: List[Dict[str, str]] = []
        if entry.csv_path and os.path.isfile(entry.csv_path):
            fallback_columns, fallback_rows = _read_csv_rows(entry.csv_path)

        columns: List[str]
        rows: List[Dict[str, str]]
        smiles_columns: List[str] = []
        smiles_rows: List[Dict[str, str]] = []
        smiles_csv_path = entry.smiles_csv_path
        if entry.smiles_file and not smiles_csv_path:
            raise ValueError(
                f"{entry.dataset_id}: configured smiles_file does not exist under "
                f"{entry.path}: {entry.smiles_file}"
            )
        if smiles_csv_path:
            smiles_columns, smiles_rows = _read_csv_rows(smiles_csv_path)
            target_columns_for_names = _infer_target_columns(smiles_columns, entry.target_columns)
            identity_columns_for_names = _infer_identity_columns(smiles_columns, entry.identity_columns)
            if fallback_rows and len(smiles_rows) != len(fallback_rows):
                raise ValueError(
                    f"{entry.dataset_id}: file and smiles_file have different row counts "
                    f"({len(fallback_rows)} vs {len(smiles_rows)})."
                )
            if fallback_columns and set(fallback_columns) - set(smiles_columns):
                raise ValueError(f"{entry.dataset_id}: smiles_file is missing columns from file.")
            columns = smiles_columns
            rows, missing_name_count = _build_name_rows_from_smiles(
                smiles_rows=smiles_rows,
                names_map=names_map,
                fallback_rows=fallback_rows or None,
                strict_names_map=strict_names_map,
                dataset_id=entry.dataset_id,
                ignored_columns=(
                    set(target_columns_for_names)
                    | set(identity_columns_for_names)
                    | set(entry.exclude_cols)
                ),
            )
            source_mode = "smiles_file"
        elif fallback_rows:
            columns, rows = fallback_columns, fallback_rows
            smiles_rows = fallback_rows
            missing_name_count = 0
            source_mode = "file"
        else:
            raise ValueError(
                f"{entry.dataset_id}: no usable CSV source found under {entry.path}; "
                "configure an existing smiles_file, or explicitly configure file for legacy name CSV input."
            )

        if not rows:
            source_path = smiles_csv_path or entry.csv_path or entry.path
            raise ValueError(f"{entry.dataset_id}: CSV has no data rows: {source_path}")

        identity_columns = _infer_identity_columns(columns, entry.identity_columns)
        reaction_audit = _reaction_audit_for_columns(columns=columns, identity_columns=identity_columns)
        target_columns = _infer_target_columns(columns, entry.target_columns)
        if entry.smiles_csv_path and names_map:
            ignored_name_column_set = (
                set(target_columns) | set(identity_columns) | set(entry.exclude_cols)
            )
            missing_name_count = sum(
                1
                for row in smiles_rows
                for column in columns
                if column not in ignored_name_column_set
                and _normalize_csv_cell(row.get(column, ""))
                and not (
                    normalize_none_category(column) is not None
                    and none_category_from_name(row.get(column, ""))
                    == normalize_none_category(column)
                )
                and _normalize_csv_cell(row.get(column, "")) not in names_map
            )
        elif entry.smiles_csv_path:
            missing_name_count = 0
        condition_columns = _infer_condition_columns(
            columns=columns,
            entry=entry,
            identity_columns=identity_columns,
            target_columns=target_columns,
        )

        normalized_categories: Dict[str, str] = {}
        skipped_columns: List[str] = []
        for column in condition_columns:
            category = normalizer.normalize_category_name(raw_category=column, merge_category=merge_category)
            if category is None:
                category = HierarchicalConditionDataset._normalize_component_key(column)
                skipped_columns.append(column)
            normalized_categories[column] = category
        condition_columns = [column for column in condition_columns if column in normalized_categories]
        if not condition_columns:
            raise ValueError(f"{entry.dataset_id}: no condition columns map to known categories.")

        reaction = ""
        reaction_source_rows = smiles_rows if smiles_rows else rows
        input_reactions = [
            _build_reaction_from_smiles_row(
                row,
                identity_columns=identity_columns,
                dataset_id=entry.dataset_id,
                row_index=row_index,
            )
            for row_index, row in enumerate(reaction_source_rows)
        ]
        unique_input_reactions = sorted(set(input_reactions))
        if smiles_rows:
            reaction = _build_reaction_from_smiles_row(
                smiles_rows[0],
                identity_columns=identity_columns,
                dataset_id=entry.dataset_id,
                row_index=0,
            )
        if not reaction:
            reaction = _build_reaction_from_smiles_row(
                rows[0],
                identity_columns=identity_columns,
                dataset_id=entry.dataset_id,
                row_index=0,
            )

        processed_samples, processed_stats = _build_processed_samples_like_training(
            rows=rows,
            smiles_rows=smiles_rows,
            columns=[column for column in columns if column not in set(entry.exclude_cols)],
            identity_columns=identity_columns,
            target_columns=target_columns,
            categories_path=categories_path,
            merge_category=merge_category,
            preserve_unknown_categories=True,
        )
        if not processed_samples:
            raise ValueError(f"{entry.dataset_id}: no rows could be converted into training-like samples.")
        unique_reactions = sorted({
            str(sample.get("reaction", "") or "").strip()
            for sample in processed_samples
            if str(sample.get("reaction", "") or "").strip()
        })
        if not unique_reactions:
            raise ValueError(f"{entry.dataset_id}: no valid reaction SMILES were constructed from Reactant*/Product* columns.")
        if reaction_grouping == "strict_single" and len(unique_reactions) > 1:
            raise ValueError(
                f"{entry.dataset_id}: reaction_grouping=strict_single but found "
                f"{len(unique_reactions)} unique reactions: {unique_reactions}"
            )
        if unique_reactions:
            reaction = unique_reactions[0]

        datasets.append(
            ManualCsvDataset(
                entry=entry,
                rows=rows,
                smiles_rows=smiles_rows,
                columns=columns,
                condition_columns=condition_columns,
                identity_columns=identity_columns,
                target_columns=target_columns,
                normalized_categories=normalized_categories,
                reaction=reaction,
                reagent_smiles_by_column_value=_build_reagent_smiles_lookup(
                    rows=rows,
                    smiles_rows=smiles_rows,
                    condition_columns=condition_columns,
                ),
                processed_samples=processed_samples,
                metadata={
                    "source_mode": source_mode,
                    "names_maps_file": entry.names_maps_file,
                    "names_map_loaded": bool(names_map),
                    "missing_names_from_map": missing_name_count,
                    "num_processed_samples": len(processed_samples),
                    "num_unique_reactions": len(unique_reactions),
                    "reaction_smiles": reaction,
                    "unique_reaction_smiles": unique_reactions,
                    "input_reaction_smiles": unique_input_reactions,
                    **reaction_audit,
                    "training_like_stats": processed_stats,
                },
            )
        )
        if skipped_columns:
            print(f"[manual-csv] {entry.dataset_id}: preserved unmapped condition columns as new categories: {skipped_columns}")
        if entry.names_maps_file and not entry.names_map_path:
            print(f"[manual-csv] {entry.dataset_id}: names_maps_file not found, falling back to CSV values.")
        if missing_name_count:
            print(
                f"[manual-csv] {entry.dataset_id}: {missing_name_count} SMILES cells were not found "
                "in names_maps_file; kept fallback CSV values or raw SMILES as names."
            )

    return datasets


def split_manual_dataset_by_reaction(dataset: ManualCsvDataset) -> List[ManualCsvDataset]:
    groups: Dict[str, List[Tuple[int, Dict[str, object]]]] = {}
    for sample in dataset.processed_samples:
        reaction = str(sample.get("reaction", "") or "").strip()
        if not reaction:
            continue
        original_index = int(sample.get("original_index", len(groups.get(reaction, []))))
        groups.setdefault(reaction, []).append((original_index, sample))

    if len(groups) <= 1:
        return [dataset]

    split_datasets: List[ManualCsvDataset] = []
    for group_index, (reaction, indexed_samples) in enumerate(sorted(groups.items()), start=1):
        indexed_samples = sorted(indexed_samples, key=lambda item: item[0])
        original_indices = [index for index, _ in indexed_samples]
        rows = [dataset.rows[index] for index in original_indices]
        smiles_rows = [dataset.smiles_rows[index] for index in original_indices] if dataset.smiles_rows else rows
        processed_samples: List[Dict[str, object]] = []
        for new_index, (original_index, sample) in enumerate(indexed_samples):
            cloned = dict(sample)
            cloned["source_original_index"] = original_index
            cloned["original_index"] = new_index
            processed_samples.append(cloned)

        split_entry = replace(
            dataset.entry,
            dataset_id=f"{dataset.entry.dataset_id}:reaction_{group_index}",
            name=f"{dataset.entry.name} reaction {group_index}",
        )
        metadata = {
            **dict(dataset.metadata),
            "parent_dataset_id": dataset.entry.dataset_id,
            "reaction_group_index": group_index,
            "source_original_row_index_min": min(original_indices),
            "source_original_row_index_max": max(original_indices),
            "num_rows_in_reaction_group": len(rows),
            "num_unique_reactions": 1,
        }
        split_datasets.append(
            ManualCsvDataset(
                entry=split_entry,
                rows=rows,
                smiles_rows=smiles_rows,
                columns=list(dataset.columns),
                condition_columns=list(dataset.condition_columns),
                identity_columns=list(dataset.identity_columns),
                target_columns=list(dataset.target_columns),
                normalized_categories=dict(dataset.normalized_categories),
                reaction=reaction,
                reagent_smiles_by_column_value=_build_reagent_smiles_lookup(
                    rows=rows,
                    smiles_rows=smiles_rows,
                    condition_columns=dataset.condition_columns,
                ),
                processed_samples=processed_samples,
                metadata=metadata,
            )
        )
    return split_datasets


def split_manual_datasets_by_reaction(datasets: Sequence[ManualCsvDataset]) -> List[ManualCsvDataset]:
    split_datasets: List[ManualCsvDataset] = []
    for dataset in datasets:
        split_datasets.extend(split_manual_dataset_by_reaction(dataset))
    return split_datasets


def keep_first_reaction_per_dataset(datasets: Sequence[ManualCsvDataset]) -> List[ManualCsvDataset]:
    selected: List[ManualCsvDataset] = []
    for dataset in datasets:
        unique_reactions = list(dataset.metadata.get("unique_reaction_smiles", []) or [])
        if len(unique_reactions) <= 1:
            selected.append(dataset)
            continue
        first_reaction = str(unique_reactions[0])
        indexed_samples = [
            (int(sample.get("original_index", index)), sample)
            for index, sample in enumerate(dataset.processed_samples)
            if str(sample.get("reaction", "") or "").strip() == first_reaction
        ]
        if not indexed_samples:
            selected.append(dataset)
            continue
        original_indices = [index for index, _ in indexed_samples]
        rows = [dataset.rows[index] for index in original_indices]
        smiles_rows = [dataset.smiles_rows[index] for index in original_indices] if dataset.smiles_rows else rows
        processed_samples: List[Dict[str, object]] = []
        for new_index, (original_index, sample) in enumerate(indexed_samples):
            cloned = dict(sample)
            cloned["source_original_index"] = original_index
            cloned["original_index"] = new_index
            processed_samples.append(cloned)
        selected.append(
            ManualCsvDataset(
                entry=dataset.entry,
                rows=rows,
                smiles_rows=smiles_rows,
                columns=list(dataset.columns),
                condition_columns=list(dataset.condition_columns),
                identity_columns=list(dataset.identity_columns),
                target_columns=list(dataset.target_columns),
                normalized_categories=dict(dataset.normalized_categories),
                reaction=first_reaction,
                reagent_smiles_by_column_value=_build_reagent_smiles_lookup(
                    rows=rows,
                    smiles_rows=smiles_rows,
                    condition_columns=dataset.condition_columns,
                ),
                processed_samples=processed_samples,
                metadata={
                    **dict(dataset.metadata),
                    "reaction_grouping": "first",
                    "num_unique_reactions_before_first": len(unique_reactions),
                    "num_unique_reactions": 1,
                    "reaction_smiles": first_reaction,
                },
            )
        )
    return selected


def build_observed_only_csv_pool(target: ManualCsvDataset) -> CandidatePool:
    # Closed-space evaluation is defined by the condition columns declared by
    # the CSV, not by model/preprocessing output.  ``processed_samples`` may
    # omit a category (for example on an explicitly negative row), so using
    # observed_candidates_by_category() here could silently remove a given
    # evaluation dimension.
    # Prefer the reagent representation emitted by preprocessing because
    # recorded_combos() uses that same representation.  In particular, its
    # SMILES may be canonicalized while reagent_smiles_by_column_value still
    # contains the spelling from the source CSV.  Mixing those two spellings
    # produces different exact keys for the same molecule and can make a
    # genuinely Cartesian high-throughput subspace appear empty.
    processed_by_index = {
        int(sample.get("original_index", index)): sample
        for index, sample in enumerate(target.processed_samples)
    }
    processed_candidates_by_cell: Dict[Tuple[str, str], ReagentCandidate] = {}
    for row_index, row in enumerate(target.rows):
        sample = processed_by_index.get(row_index)
        if not isinstance(sample, Mapping):
            continue
        raw_reagents = sample.get("positive_reagents_by_category", {})
        if not isinstance(raw_reagents, Mapping):
            continue
        for column in target.condition_columns:
            category = target.normalized_categories[column]
            value = _normalize_csv_cell(row.get(column, ""))
            if not value:
                value = str(none_reagent_name(category) or "")
            reagents = raw_reagents.get(category)
            if not value or not isinstance(reagents, Sequence) or len(reagents) != 1:
                continue
            reagent = reagents[0]
            if not isinstance(reagent, Mapping):
                continue
            processed_candidates_by_cell.setdefault(
                (column, value),
                ReagentCandidate(
                    category=category,
                    name=str(reagent.get("iupac", "") or "").strip(),
                    smiles=str(reagent.get("smiles", "") or "").strip(),
                    source_dataset_ids=(target.entry.dataset_id,),
                    source_reaction_types=(target.entry.reaction_type,),
                ),
            )

    observed: Dict[str, List[ReagentCandidate]] = {}
    for column in target.condition_columns:
        category = target.normalized_categories[column]
        bucket = {candidate.key: candidate for candidate in observed.get(category, [])}
        for row in target.rows:
            value = _normalize_csv_cell(row.get(column, ""))
            if not value:
                value = str(none_reagent_name(category) or "")
                if not value:
                    continue
            candidate = processed_candidates_by_cell.get((column, value))
            if candidate is None:
                candidate = ReagentCandidate(
                    category=category,
                    name=value,
                    smiles=target.reagent_smiles_by_column_value.get((column, value), ""),
                    source_dataset_ids=(target.entry.dataset_id,),
                    source_reaction_types=(target.entry.reaction_type,),
                )
            bucket.setdefault(candidate.key, candidate)
        observed[category] = list(bucket.values())

    expected_categories = {
        target.normalized_categories[column] for column in target.condition_columns
    }
    missing_categories = sorted(expected_categories - set(observed))
    empty_categories = sorted(
        category for category in expected_categories if not observed.get(category)
    )
    if missing_categories or empty_categories:
        raise ValueError(
            f"{target.entry.dataset_id}: closed-space CSV categories must all have candidates; "
            f"missing={missing_categories}, empty={empty_categories}."
        )
    candidates_by_category = {
        category: sorted(
            list(candidates),
            key=lambda candidate: (candidate.name.lower(), candidate.smiles, candidate.key),
        )
        for category, candidates in observed.items()
    }
    observed_keys = {
        category: {candidate.key for candidate in candidates}
        for category, candidates in candidates_by_category.items()
    }
    return CandidatePool(
        pool_name="closed_csv_observed_pool",
        dataset_id=target.entry.dataset_id,
        candidates_by_category=candidates_by_category,
        observed_keys_by_category=observed_keys,
        distractor_source="observed_only_csv_dataset",
        metadata={
            "eval_mode": "closed_csv_space",
            "candidate_pool_policy": "observed_only",
        },
    )


def pool_to_registry(pool: CandidatePool, categories_path: str) -> HierarchicalConditionRegistry:
    samples = [
        {
            "reaction": "",
            "positive_reagents_by_category": {
                category: [candidate.to_registry_reagent() for candidate in candidates]
                for category, candidates in pool.candidates_by_category.items()
            },
        }
    ]
    return HierarchicalConditionRegistry.from_samples(samples=samples, categories_path=categories_path)
