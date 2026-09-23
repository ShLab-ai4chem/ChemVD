from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch

from .hierarchical_condition_data import HierarchicalConditionRegistry
from .utils.yield_utils import parse_yield_value


def build_reagent_popularity_by_category(
    samples: Iterable[Mapping[str, object]],
    registry: HierarchicalConditionRegistry,
) -> Dict[int, List[int]]:
    reagent_counts_by_category: Dict[int, Counter] = defaultdict(Counter)

    for sample in samples:
        seen_pairs: Set[Tuple[int, int]] = set()
        for category_name, reagents in sample.get("positive_reagents_by_category", {}).items():
            if category_name not in registry.category_name_to_id:
                continue

            category_id = registry.get_category_id(category_name)
            candidate_reagent_ids = set(registry.get_candidate_reagent_ids(category_id))
            for reagent in reagents:
                reagent_id = registry.lookup_reagent_id(reagent)
                if reagent_id is None or reagent_id not in candidate_reagent_ids:
                    continue

                pair_id = (category_id, reagent_id)
                if pair_id in seen_pairs:
                    continue
                seen_pairs.add(pair_id)
                reagent_counts_by_category[category_id][reagent_id] += 1

    popularity_by_category: Dict[int, List[int]] = {}
    for category_record in registry.category_records:
        category_id = category_record.category_id
        popularity_by_category[category_id] = [
            reagent_id
            for reagent_id, _ in sorted(
                reagent_counts_by_category[category_id].items(),
                key=lambda item: (-item[1], item[0]),
            )
        ]
    return popularity_by_category


def build_sample_truth(
    sample: Mapping[str, object],
    registry: HierarchicalConditionRegistry,
) -> Dict[str, object]:
    ground_truth_pairs: List[Dict[str, object]] = []
    explicit_negative_conditions: List[Dict[str, object]] = []
    retrievable_pair_ids: Set[Tuple[int, int]] = set()
    retrievable_reagent_ids_by_category: Dict[int, Set[int]] = defaultdict(set)
    ground_truth_category_ids: Set[int] = set()
    seen_pairs: Set[Tuple[int, str, str]] = set()

    for category_name, reagents in sample.get("positive_reagents_by_category", {}).items():
        if category_name not in registry.category_name_to_id:
            continue

        category_id = registry.get_category_id(category_name)
        ground_truth_category_ids.add(category_id)
        candidate_reagent_ids = set(registry.get_candidate_reagent_ids(category_id))

        for reagent in reagents:
            iupac = str(reagent.get("iupac", "")).strip()
            smiles = str(reagent.get("smiles", "")).strip()
            pair_key = (category_id, iupac.lower(), smiles)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            pair_info = {
                "category": category_name,
                "category_id": category_id,
                "iupac": iupac,
                "smiles": smiles,
            }
            ground_truth_pairs.append(pair_info)

            reagent_id = registry.lookup_reagent_id(reagent)
            if reagent_id is None or reagent_id not in candidate_reagent_ids:
                continue

            pair_info["reagent_id"] = reagent_id
            retrievable_pair_ids.add((category_id, reagent_id))
            retrievable_reagent_ids_by_category[category_id].add(reagent_id)

    for negative_condition in sample.get("explicit_negative_conditions", []):
        if not isinstance(negative_condition, Mapping):
            continue
        negative_pairs: List[Dict[str, object]] = []
        retrievable_negative_pair_ids: Set[Tuple[int, int]] = set()
        missing_negative_pairs: List[Dict[str, object]] = []
        seen_negative_pairs: Set[Tuple[int, str, str]] = set()

        for category_name, reagents in negative_condition.get("reagents_by_category", {}).items():
            if category_name not in registry.category_name_to_id:
                continue

            category_id = registry.get_category_id(category_name)
            candidate_reagent_ids = set(registry.get_candidate_reagent_ids(category_id))
            for reagent in reagents:
                iupac = str(reagent.get("iupac", "")).strip()
                smiles = str(reagent.get("smiles", "")).strip()
                pair_key = (category_id, iupac.lower(), smiles)
                if pair_key in seen_negative_pairs:
                    continue
                seen_negative_pairs.add(pair_key)

                pair_info = {
                    "category": category_name,
                    "category_id": category_id,
                    "iupac": iupac,
                    "smiles": smiles,
                }
                negative_pairs.append(pair_info)

                reagent_id = registry.lookup_reagent_id(reagent)
                if reagent_id is None or reagent_id not in candidate_reagent_ids:
                    missing_negative_pairs.append(pair_info)
                    continue

                pair_info["reagent_id"] = reagent_id
                retrievable_negative_pair_ids.add((category_id, reagent_id))

        if negative_pairs:
            explicit_negative_conditions.append(
                {
                    "pairs": negative_pairs,
                    "retrievable_pair_ids": retrievable_negative_pair_ids,
                    "missing_pairs": missing_negative_pairs,
                    "perturbed_categories": list(negative_condition.get("perturbed_categories", [])),
                    "reagents_by_category": dict(negative_condition.get("reagents_by_category", {})),
                }
            )

    return {
        "ground_truth_pairs": ground_truth_pairs,
        "ground_truth_category_ids": sorted(ground_truth_category_ids),
        "retrievable_pair_ids": retrievable_pair_ids,
        "retrievable_reagent_ids_by_category": {
            category_id: sorted(reagent_ids)
            for category_id, reagent_ids in retrievable_reagent_ids_by_category.items()
        },
        "explicit_negative_conditions": explicit_negative_conditions,
    }


def _safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate_retriever_metrics(
    model,
    dataset: Sequence[Mapping[str, object]],
    registry: HierarchicalConditionRegistry,
    tokenizer,
    device: torch.device,
    candidate_pool_k: int,
    category_topks: Sequence[int],
    reagent_topks: Sequence[int],
    reagent_hit_topk: int = 10,
    tokenizer_kwargs: Optional[Dict[str, object]] = None,
    filter_low_yield_positives: bool = True,
    low_yield_threshold: float = 0.2,
) -> Dict[str, float]:
    category_topks = sorted({int(value) for value in category_topks if int(value) > 0})
    reagent_topks = sorted({int(value) for value in reagent_topks if int(value) > 0})
    if not category_topks or not reagent_topks:
        raise ValueError("category_topks and reagent_topks must contain at least one positive integer.")

    total_samples = len(dataset)
    metrics: Dict[str, float] = {}
    if total_samples == 0:
        metrics[f"reagent_hits@{reagent_hit_topk}_given_true_category"] = 0.0
        metrics["reagent_hits@10_given_true_category"] = 0.0
        metrics["reagent_mrr_given_true_category"] = 0.0
        metrics["category_mrr"] = 0.0
        metrics["pos_vs_explicit_neg_margin_accuracy"] = 0.0
        metrics["retrieval_proxy"] = 0.0
        for category_topk in category_topks:
            for reagent_topk in reagent_topks:
                metrics[f"space_pair_recall@category{category_topk}_reagent{reagent_topk}"] = 0.0
                metrics[f"space_all_true_pairs_covered@category{category_topk}_reagent{reagent_topk}"] = 0.0
        return metrics

    max_category_topk = max(category_topks)
    pair_hit_counts = {(category_topk, reagent_topk): 0 for category_topk in category_topks for reagent_topk in reagent_topks}
    all_true_pair_counts = {
        (category_topk, reagent_topk): 0 for category_topk in category_topks for reagent_topk in reagent_topks
    }
    explicit_negative_in_space_counts = {
        (category_topk, reagent_topk): 0 for category_topk in category_topks for reagent_topk in reagent_topks
    }
    reagent_hit_count = 0
    reagent_hit_at_10_count = 0
    reagent_reciprocal_rank_sum = 0.0
    category_reciprocal_rank_sum = 0.0
    retrievable_pair_samples = 0
    retrievable_reagent_samples = 0
    explicit_negative_condition_count = 0
    explicit_negative_margin_hit_count = 0
    explicit_negative_margin_sum = 0.0
    low_yield_filtered_samples = 0

    inference_index = model.build_inference_index(
        registry=registry,
        tokenizer=tokenizer,
        device=device,
        tokenizer_kwargs=tokenizer_kwargs,
    )
    category_embeddings = inference_index["category_embeddings"]

    with torch.no_grad():
        for sample in dataset:
            truth = build_sample_truth(sample, registry)
            yield_value = parse_yield_value(sample.get("yield_value", sample.get("yield")))
            if filter_low_yield_positives and yield_value is not None and yield_value < float(low_yield_threshold):
                low_yield_filtered_samples += 1
                truth["retrievable_pair_ids"] = set()
                truth["retrievable_reagent_ids_by_category"] = {}
                truth["ground_truth_category_ids"] = []
            true_pair_ids = set(truth["retrievable_pair_ids"])
            true_reagents_by_category = {
                category_id: set(reagent_ids)
                for category_id, reagent_ids in truth["retrievable_reagent_ids_by_category"].items()
            }
            explicit_negative_conditions = list(truth.get("explicit_negative_conditions", []))

            if true_pair_ids:
                retrievable_pair_samples += 1
            if true_reagents_by_category:
                retrievable_reagent_samples += 1

            reaction_embedding = model.encode_reactions(
                sample["reaction"],
                tokenizer=tokenizer,
                device=device,
                tokenizer_kwargs=tokenizer_kwargs,
            )[0]
            category_scores = torch.matmul(reaction_embedding, category_embeddings.T)
            ranked_category_ids = torch.argsort(category_scores, descending=True).tolist()
            true_category_ids = set(truth.get("ground_truth_category_ids", []))
            category_ranks = [
                rank for rank, category_id in enumerate(ranked_category_ids, start=1)
                if category_id in true_category_ids
            ]
            if category_ranks:
                category_reciprocal_rank_sum += 1.0 / min(category_ranks)

            categories_to_rank = set(ranked_category_ids[:max_category_topk])
            categories_to_rank.update(true_reagents_by_category.keys())

            ranked_reagent_ids_by_category: Dict[int, List[int]] = {}
            for category_id in categories_to_rank:
                predictions = model.retrieve_reagents_for_category(
                    reaction=sample["reaction"],
                    category=registry.get_category_record(category_id),
                    registry=registry,
                    tokenizer=tokenizer,
                    topk=candidate_pool_k,
                    reaction_embedding=reaction_embedding,
                    category_embedding=category_embeddings[category_id],
                    inference_index=inference_index,
                    device=device,
                    tokenizer_kwargs=tokenizer_kwargs,
                )
                ranked_reagent_ids_by_category[category_id] = [
                    int(item["reagent_id"]) for item in predictions
                ]

            if explicit_negative_conditions:
                positive_score = model.score_condition_set(
                    reaction=sample["reaction"],
                    condition_reagents_by_category=sample.get("positive_reagents_by_category", {}),
                    registry=registry,
                    tokenizer=tokenizer,
                    reaction_embedding=reaction_embedding,
                    category_embeddings=category_embeddings,
                    inference_index=inference_index,
                    device=device,
                    tokenizer_kwargs=tokenizer_kwargs,
                )["total_score"]
                for negative_condition in explicit_negative_conditions:
                    negative_score = model.score_condition_set(
                        reaction=sample["reaction"],
                        condition_reagents_by_category=negative_condition.get("reagents_by_category", {}),
                        registry=registry,
                        tokenizer=tokenizer,
                        reaction_embedding=reaction_embedding,
                        category_embeddings=category_embeddings,
                        inference_index=inference_index,
                        device=device,
                        tokenizer_kwargs=tokenizer_kwargs,
                    )["total_score"]
                    score_margin = positive_score - negative_score
                    explicit_negative_condition_count += 1
                    explicit_negative_margin_sum += score_margin
                    if score_margin > model.config.explicit_negative_margin:
                        explicit_negative_margin_hit_count += 1

            if any(
                any(reagent_id in truth_reagent_ids for reagent_id in ranked_reagent_ids_by_category.get(category_id, [])[:reagent_hit_topk])
                for category_id, truth_reagent_ids in true_reagents_by_category.items()
            ):
                reagent_hit_count += 1

            best_reagent_rank = None
            for category_id, truth_reagent_ids in true_reagents_by_category.items():
                for rank, reagent_id in enumerate(
                    ranked_reagent_ids_by_category.get(category_id, []), start=1
                ):
                    if reagent_id in truth_reagent_ids:
                        best_reagent_rank = rank if best_reagent_rank is None else min(best_reagent_rank, rank)
                        break
            if best_reagent_rank is not None:
                reagent_reciprocal_rank_sum += 1.0 / best_reagent_rank
                if best_reagent_rank <= 10:
                    reagent_hit_at_10_count += 1

            for category_topk in category_topks:
                top_category_ids = ranked_category_ids[:category_topk]
                for reagent_topk in reagent_topks:
                    pair_space = {
                        (category_id, reagent_id)
                        for category_id in top_category_ids
                        for reagent_id in ranked_reagent_ids_by_category.get(category_id, [])[:reagent_topk]
                    }
                    key = (category_topk, reagent_topk)
                    if true_pair_ids and any(pair_id in pair_space for pair_id in true_pair_ids):
                        pair_hit_counts[key] += 1
                    if true_pair_ids and true_pair_ids.issubset(pair_space):
                        all_true_pair_counts[key] += 1
                    for negative_condition in explicit_negative_conditions:
                        retrievable_negative_pair_ids = set(negative_condition.get("retrievable_pair_ids", set()))
                        if (
                            retrievable_negative_pair_ids
                            and not negative_condition.get("missing_pairs")
                            and retrievable_negative_pair_ids.issubset(pair_space)
                        ):
                            explicit_negative_in_space_counts[key] += 1

    metrics[f"reagent_hits@{reagent_hit_topk}_given_true_category"] = _safe_ratio(
        reagent_hit_count,
        total_samples,
    )
    metrics["reagent_hits@10_given_true_category"] = _safe_ratio(
        reagent_hit_at_10_count, total_samples
    )
    metrics["reagent_mrr_given_true_category"] = reagent_reciprocal_rank_sum / total_samples
    metrics["category_mrr"] = category_reciprocal_rank_sum / total_samples
    metrics[f"reagent_hits@{reagent_hit_topk}_given_true_category_retrievable_only"] = _safe_ratio(
        reagent_hit_count,
        retrievable_reagent_samples,
    )

    for category_topk in category_topks:
        for reagent_topk in reagent_topks:
            key = (category_topk, reagent_topk)
            metrics[f"space_pair_recall@category{category_topk}_reagent{reagent_topk}"] = _safe_ratio(
                pair_hit_counts[key],
                total_samples,
            )
            metrics[f"space_pair_recall@category{category_topk}_reagent{reagent_topk}_retrievable_only"] = _safe_ratio(
                pair_hit_counts[key],
                retrievable_pair_samples,
            )
            metrics[f"space_all_true_pairs_covered@category{category_topk}_reagent{reagent_topk}"] = _safe_ratio(
                all_true_pair_counts[key],
                total_samples,
            )
            metrics[
                f"space_all_true_pairs_covered@category{category_topk}_reagent{reagent_topk}_retrievable_only"
            ] = _safe_ratio(
                all_true_pair_counts[key],
                retrievable_pair_samples,
            )
            metrics[f"explicit_negative_in_space_rate@category{category_topk}_reagent{reagent_topk}"] = _safe_ratio(
                explicit_negative_in_space_counts[key],
                explicit_negative_condition_count,
            )
            metrics[f"explicit_negative_rejection_rate@category{category_topk}_reagent{reagent_topk}"] = 1.0 - (
                metrics[f"explicit_negative_in_space_rate@category{category_topk}_reagent{reagent_topk}"]
            )

    metrics["pos_vs_explicit_neg_margin_accuracy"] = _safe_ratio(
        explicit_negative_margin_hit_count,
        explicit_negative_condition_count,
    )
    metrics["retrieval_proxy"] = (
        0.40 * metrics["reagent_mrr_given_true_category"]
        + 0.30 * metrics["reagent_hits@10_given_true_category"]
        + 0.15 * metrics["category_mrr"]
        + 0.15 * metrics["pos_vs_explicit_neg_margin_accuracy"]
    )
    metrics["avg_pos_minus_explicit_neg_margin"] = (
        explicit_negative_margin_sum / explicit_negative_condition_count
        if explicit_negative_condition_count
        else 0.0
    )
    metrics["num_test_samples"] = float(total_samples)
    metrics["num_low_yield_filtered_samples"] = float(low_yield_filtered_samples)
    metrics["num_eval_positive_samples"] = float(retrievable_pair_samples)
    metrics["low_yield_filtered_rate"] = _safe_ratio(low_yield_filtered_samples, total_samples)

    return metrics
