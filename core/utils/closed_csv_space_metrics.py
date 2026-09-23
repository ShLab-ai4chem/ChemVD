from __future__ import annotations

import json
import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, List, Mapping, Optional, Sequence, Set

import torch

from core.hierarchical_condition_data import HierarchicalConditionRegistry
from core.hierarchical_condition_retriever import HierarchicalConditionRetriever
from core.utils.manual_csv_eval_data import (
    CandidatePool,
    ManualCsvDataset,
    pool_to_registry,
)
from core.utils.yield_utils import parse_yield_value


def _candidate_key(name: object, smiles: object) -> str:
    return str(
        HierarchicalConditionRegistry.reagent_key(
            iupac=str(name or ""),
            smiles=str(smiles or ""),
        )
    )


@torch.no_grad()
def score_closed_candidate_pool(
    *,
    pool: CandidatePool,
    reaction: str,
    model: HierarchicalConditionRetriever,
    tokenizer,
    categories_path: str,
    device: torch.device,
    tokenizer_kwargs: Optional[Mapping[str, object]] = None,
) -> Dict[str, List[Dict[str, object]]]:
    """Score every CSV reagent under its given category without category retrieval."""
    registry = pool_to_registry(pool=pool, categories_path=categories_path)
    inference_index = model.build_inference_index(
        registry=registry,
        tokenizer=tokenizer,
        device=device,
        tokenizer_kwargs=dict(tokenizer_kwargs or {}),
    )
    reaction_embedding = model.encode_reactions(
        reaction,
        tokenizer=tokenizer,
        device=device,
        tokenizer_kwargs=dict(tokenizer_kwargs or {}),
    )[0]

    ranked_by_category: Dict[str, List[Dict[str, object]]] = {}
    for category, candidates in pool.candidates_by_category.items():
        predictions = model.retrieve_reagents_for_category(
            reaction=reaction,
            category=category,
            registry=registry,
            tokenizer=tokenizer,
            topk=len(candidates),
            reaction_embedding=reaction_embedding,
            inference_index=inference_index,
            device=device,
            tokenizer_kwargs=dict(tokenizer_kwargs or {}),
        )
        allowed_keys = {candidate.key for candidate in candidates}
        ranked = [
            {
                "category": category,
                "key": _candidate_key(item.get("iupac"), item.get("smiles")),
                "name": str(item.get("iupac", "")),
                "smiles": str(item.get("smiles", "")),
                "encoding_type": (
                    "zero_morgan"
                    if _candidate_key(item.get("iupac"), item.get("smiles")).startswith("none::")
                    else "molecule"
                ),
                "score": float(item.get("score", 0.0)),
            }
            for item in predictions
            if _candidate_key(item.get("iupac"), item.get("smiles")) in allowed_keys
        ]
        if len(ranked) != len(candidates):
            raise ValueError(
                f"{pool.dataset_id}: model returned {len(ranked)}/{len(candidates)} reagents "
                f"for the given category {category!r}."
            )
        ranked_by_category[category] = ranked
    if set(ranked_by_category) != set(pool.candidates_by_category):
        raise AssertionError(
            f"{pool.dataset_id}: scoring must preserve every given CSV category."
        )
    return ranked_by_category


def select_reagent_count(candidate_count: int, multiplier: float) -> int:
    """Apply the closed-space budget using round-half-up and a minimum of one."""
    if candidate_count <= 0:
        return 0
    if not 0.0 < float(multiplier) <= 1.0:
        raise ValueError("Closed-space reagent budget multipliers must be in (0, 1].")
    rounded = int(
        (Decimal(candidate_count) * Decimal(str(multiplier))).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )
    return min(candidate_count, max(1, rounded))


def select_ranked_reagents(
    ranked_by_category: Mapping[str, Sequence[Mapping[str, object]]],
    multiplier: float,
) -> Dict[str, List[Mapping[str, object]]]:
    return {
        str(category): list(ranked)[: select_reagent_count(len(ranked), multiplier)]
        for category, ranked in ranked_by_category.items()
    }


def selected_keys_by_category(
    selected_by_category: Mapping[str, Sequence[Mapping[str, object]]],
) -> Dict[str, Set[str]]:
    return {
        str(category): {str(item["key"]) for item in selected}
        for category, selected in selected_by_category.items()
    }


def _json_value(raw: object, fallback: object) -> object:
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(str(raw or ""))
    except (TypeError, ValueError, json.JSONDecodeError):
        return fallback


def negative_reagent_keys_by_category(dataset: ManualCsvDataset) -> Dict[str, Set[str]]:
    """Recover reagent-level negative labels from explicitly negative CSV rows."""
    negative_keys: Dict[str, Set[str]] = {}
    for combo in dataset.recorded_combos():
        if not bool(combo.get("is_explicit_negative")):
            continue
        dimensions = _json_value(combo.get("negative_dimensions"), [])
        reagent_payload = _json_value(combo.get("negative_reagents"), {})
        raw_categories = set(str(value) for value in dimensions) if isinstance(dimensions, list) else set()
        if isinstance(reagent_payload, Mapping):
            raw_categories.update(str(value) for value in reagent_payload)
        normalized_categories = {
            dataset.normalized_categories.get(category, category) for category in raw_categories
        }
        reagents = combo.get("reagents_by_category")
        if not isinstance(reagents, Mapping):
            continue
        for category in normalized_categories:
            candidate = reagents.get(category)
            if candidate is not None:
                negative_keys.setdefault(category, set()).add(str(candidate.key))
    return negative_keys


def _selected_combo_yields(
    dataset: ManualCsvDataset,
    selected_keys: Mapping[str, Set[str]],
) -> List[float]:
    selected_categories = set(selected_keys)
    yields_by_signature: Dict[object, object] = {}
    for combo in dataset.recorded_combos():
        reagents = combo.get("reagents_by_category")
        if not isinstance(reagents, Mapping) or set(reagents) != selected_categories:
            continue
        if not all(candidate.key in selected_keys[category] for category, candidate in reagents.items()):
            continue
        signature = combo.get("signature")
        if signature in yields_by_signature:
            raise ValueError(
                f"{dataset.entry.dataset_id}: duplicate CSV rows for selected condition {signature!r}."
            )
        yields_by_signature[signature] = combo.get("yield")

    parsed = [
        value
        for raw_value in yields_by_signature.values()
        if (value := parse_yield_value(raw_value)) is not None
    ]
    return parsed


def evaluate_closed_csv_subspace(
    *,
    dataset: ManualCsvDataset,
    ranked_by_category: Mapping[str, Sequence[Mapping[str, object]]],
    reagent_budget_multiplier: float,
    high_yield_threshold: float,
) -> Dict[str, object]:
    selected = select_ranked_reagents(ranked_by_category, reagent_budget_multiplier)
    selected_keys = selected_keys_by_category(selected)
    selected_counts = {category: len(keys) for category, keys in selected_keys.items()}
    subspace_size = math.prod(selected_counts.values()) if selected_counts else 0

    negative_keys = negative_reagent_keys_by_category(dataset)
    nonnegative_size = math.prod(
        len(keys - negative_keys.get(category, set()))
        for category, keys in selected_keys.items()
    ) if selected_keys else 0
    negative_count = subspace_size - nonnegative_size

    selected_yields = _selected_combo_yields(dataset, selected_keys)
    dataset_yields = [
        value
        for combo in dataset.recorded_combos()
        if (value := parse_yield_value(combo.get("yield"))) is not None
    ]
    valid_yield_count = len(selected_yields)
    missing_yield_count = max(0, subspace_size - valid_yield_count)
    high_yield_count = sum(value > high_yield_threshold for value in selected_yields)
    global_high_yield_count = sum(value > high_yield_threshold for value in dataset_yields)
    selected_max_yield = max(selected_yields, default=0.0)
    dataset_max_yield = max(dataset_yields, default=0.0)
    complete_yield_space = valid_yield_count == subspace_size

    return {
        "reagent_budget_multiplier": float(reagent_budget_multiplier),
        "selected_reagents_by_category": {
            category: [
                {
                    "key": str(item["key"]),
                    "name": str(item.get("name", "")),
                    "smiles": str(item.get("smiles", "")),
                    "score": float(item.get("score", 0.0)),
                }
                for item in items
            ]
            for category, items in selected.items()
        },
        "metrics": {
            "negative_sample_coverage": {
                "negative_combination_count": negative_count,
                "subspace_size": subspace_size,
                "rate": negative_count / subspace_size if subspace_size else 0.0,
            },
            "high_yield_coverage": {
                "threshold": float(high_yield_threshold),
                "high_yield_combination_count": high_yield_count,
                "global_high_yield_combination_count": global_high_yield_count,
                "subspace_size": subspace_size,
                "rate": high_yield_count / subspace_size if subspace_size else 0.0,
                "recall": (
                    high_yield_count / global_high_yield_count
                    if global_high_yield_count else 0.0
                ),
            },
            "yield_quality": {
                "selected_space_max_yield": selected_max_yield,
                "dataset_max_yield": dataset_max_yield,
                "selected_space_max_yield_ratio_to_dataset_max": (
                    selected_max_yield / dataset_max_yield if dataset_max_yield else 0.0
                ),
            },
            "average_yield": {
                "value": (
                    sum(selected_yields) / subspace_size
                    if complete_yield_space and subspace_size
                    else None
                ),
                "complete": complete_yield_space,
                "valid_yield_count": valid_yield_count,
                "missing_yield_count": missing_yield_count,
                "subspace_size": subspace_size,
            },
        },
    }
