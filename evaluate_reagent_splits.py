from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm.auto import tqdm

from core.hierarchical_condition_data import HierarchicalConditionRegistry
from core.prompt_renderer import PromptRenderer
from core.utils.eval_test_config import choose_device
from core.utils.eval_test_prediction import load_model_and_tokenizer_for_arch


DEFAULT_CONFIG_PATH = "configs/reagent_split_eval.yaml"
KNOWN_REAGENT_SPLITS = ("seen", "unseen")


def load_yaml(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Config must contain a YAML mapping: {path}")
    return payload


def load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def iter_jsonl(path: Path) -> Iterable[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"Expected an object at {path}:{line_number}")
            yield row


def resolve_path(value: object, project_root: Path) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else project_root / path


def resolve_checkpoint_path(value: object, project_root: Path) -> Path:
    path = resolve_path(value, project_root)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
    candidates = [path / "trainable_weights.safetensors", path / "projection_weights.pth"]
    existing = [candidate for candidate in candidates if candidate.is_file()]
    if len(existing) != 1:
        raise ValueError(
            f"Checkpoint directory must contain exactly one supported weights file; found {existing} in {path}."
        )
    return existing[0]


def load_checkpoint_model_config(
    checkpoint_path: Path,
    fallback_config_path: Optional[Path] = None,
) -> Tuple[Dict[str, object], str, str]:
    metadata_path = checkpoint_path.parent / "model_config.json"
    if metadata_path.is_file():
        payload = load_json(metadata_path)
        if not isinstance(payload, Mapping) or not isinstance(payload.get("model_config"), Mapping):
            raise ValueError(f"Invalid checkpoint model metadata: {metadata_path}")
        model_type = payload.get("model_type")
        if model_type not in (None, "HierarchicalConditionRetriever"):
            raise ValueError(f"Unsupported model_type={model_type!r} in {metadata_path}")
        return dict(payload["model_config"]), str(metadata_path), str(model_type or "HierarchicalConditionRetriever")
    if fallback_config_path is not None:
        payload = load_yaml(fallback_config_path)
        model_cfg = payload.get("model") or payload
        if not isinstance(model_cfg, Mapping):
            raise ValueError(f"Fallback model config contains no model mapping: {fallback_config_path}")
        return dict(model_cfg), str(fallback_config_path), "HierarchicalConditionRetriever"
    raise FileNotFoundError(
        f"No model_config.json beside {checkpoint_path}. Modern checkpoints are self-describing; "
        "for a legacy checkpoint set model.fallback_config_path in the evaluation YAML."
    )


def prompt_renderer_from_model_config(model_cfg: Mapping[str, object]) -> PromptRenderer:
    """Restore the exact prompt versions used to construct the checkpointed model."""
    return PromptRenderer(
        reaction_version=str(model_cfg.get("reaction_prompt", "R0")).upper(),
        category_version=str(model_cfg.get("category_prompt", "C_LEGACY")).upper(),
        reagent_version=str(model_cfg.get("reagent_prompt", "G_LEGACY")).upper(),
    )


def discover_query_files(
    dataset_dir: Path,
    configured_splits: Optional[Sequence[str]],
    yield_only: bool = False,
) -> Dict[str, Path]:
    splits = list(configured_splits or KNOWN_REAGENT_SPLITS)
    unknown = sorted(set(splits) - set(KNOWN_REAGENT_SPLITS))
    if unknown:
        raise ValueError(f"Unknown reagent splits: {unknown}")
    query_dir = "queries_with_yield" if yield_only else "queries"
    return {
        split_name: dataset_dir / query_dir / f"{split_name}.jsonl"
        for split_name in splits
    }


def load_queries(
    query_files: Mapping[str, Path],
    skip_empty_splits: bool,
) -> Tuple[List[Dict[str, object]], Dict[str, Dict[str, object]]]:
    queries: List[Dict[str, object]] = []
    statuses: Dict[str, Dict[str, object]] = {}
    seen_query_ids = set()
    for split_name, path in query_files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing query file for {split_name}: {path}")
        rows = list(iter_jsonl(path))
        if not rows:
            if not skip_empty_splits:
                raise ValueError(f"Reagent split {split_name} is empty: {path}")
            statuses[split_name] = {"status": "skipped_empty", "queries": 0, "path": str(path)}
            continue
        for row in rows:
            if row.get("reagent_split") != split_name:
                raise ValueError(
                    f"Query {row.get('query_id')} has reagent_split="
                    f"{row.get('reagent_split')!r}, expected {split_name!r}."
                )
            query_id = str(row.get("query_id") or "")
            if not query_id or query_id in seen_query_ids:
                raise ValueError(f"Missing or duplicate query_id: {query_id!r}")
            seen_query_ids.add(query_id)
        queries.extend(rows)
        statuses[split_name] = {"status": "evaluated", "queries": len(rows), "path": str(path)}
    return queries, statuses


def build_registry(
    dataset_dir: Path,
    categories_path: Path,
    prompt_renderer: Optional[PromptRenderer] = None,
) -> Tuple[HierarchicalConditionRegistry, Dict[Tuple[str, str], int], Dict[Tuple[str, int], str]]:
    candidate_path = dataset_dir / "candidate_registry.parquet"
    candidates = pd.read_parquet(candidate_path)
    required_columns = {"candidate_id", "category", "canonical_smiles", "preferred_name"}
    missing_columns = sorted(required_columns - set(candidates.columns))
    if missing_columns:
        raise ValueError(f"{candidate_path} is missing columns: {missing_columns}")

    category_names = sorted(str(value) for value in candidates["category"].dropna().unique())
    registry = HierarchicalConditionRegistry(
        categories_path=str(categories_path),
        extra_category_names=category_names,
        prompt_renderer=prompt_renderer,
    )
    external_to_internal: Dict[Tuple[str, str], int] = {}
    internal_to_external: Dict[Tuple[str, int], str] = {}
    for row in candidates.sort_values(["category", "candidate_id"]).to_dict("records"):
        category = str(row["category"])
        candidate_id = str(row["candidate_id"])
        reagent_id = registry.register_reagent(
            {"iupac": str(row.get("preferred_name") or ""), "smiles": str(row.get("canonical_smiles") or "")},
            category_name=category,
        )
        if reagent_id is None:
            raise ValueError(f"Candidate has no usable identity: {candidate_id}")
        key = (category, int(reagent_id))
        if key in internal_to_external:
            raise ValueError(
                f"Candidates {internal_to_external[key]} and {candidate_id} collapse to one model identity in category {category}."
            )
        external_to_internal[(category, candidate_id)] = int(reagent_id)
        internal_to_external[key] = candidate_id

    for pool_file in sorted((dataset_dir / "candidate_pools").glob("*.json")):
        pool = load_json(pool_file)
        category = str(pool["category"])
        expected = [str(value) for value in pool["candidate_ids"]]
        actual_ids = registry.get_candidate_reagent_ids(category)
        actual = [internal_to_external[(category, reagent_id)] for reagent_id in actual_ids]
        if set(actual) != set(expected) or len(actual) != len(expected):
            raise ValueError(f"Candidate pool mismatch for category={category!r}.")
    return registry, external_to_internal, internal_to_external


@dataclass
class MetricAccumulator:
    topks: Tuple[int, ...]
    queries: int = 0
    positive_instances: int = 0
    reciprocal_rank_sum: float = 0.0
    positive_rank_sum: float = 0.0
    hits: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    recall_sum: Dict[int, float] = field(default_factory=lambda: defaultdict(float))
    all_positive_hits: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    judged_negative_queries: int = 0
    all_positive_over_all_judged_negative: int = 0
    judged_pair_comparisons: int = 0
    judged_pair_wins: int = 0
    yield_queries: int = 0
    yield_weight_sum: float = 0.0
    yield_weighted_reciprocal_rank_sum: float = 0.0
    yield_weighted_positive_rank_sum: float = 0.0
    yield_weighted_positive_instances: float = 0.0
    yield_weighted_hits: Dict[int, float] = field(default_factory=lambda: defaultdict(float))
    yield_weighted_recall_sum: Dict[int, float] = field(default_factory=lambda: defaultdict(float))
    yield_weighted_all_positive_hits: Dict[int, float] = field(default_factory=lambda: defaultdict(float))
    yield_weighted_judged_query_sum: float = 0.0
    yield_weighted_all_positive_over_all_judged_negative: float = 0.0
    yield_weighted_pair_comparisons: float = 0.0
    yield_weighted_pair_wins: float = 0.0

    def update(
        self,
        ranked_ids: Sequence[str],
        positives: Sequence[str],
        judged_negatives: Sequence[str],
        yield_weight: Optional[float] = None,
    ) -> None:
        rank = {candidate_id: index for index, candidate_id in enumerate(ranked_ids, start=1)}
        positive_ranks = [rank[candidate_id] for candidate_id in positives]
        self.queries += 1
        self.positive_instances += len(positive_ranks)
        self.reciprocal_rank_sum += 1.0 / min(positive_ranks)
        self.positive_rank_sum += sum(positive_ranks)
        for topk in self.topks:
            hits = sum(value <= topk for value in positive_ranks)
            self.hits[topk] += int(hits > 0)
            self.recall_sum[topk] += hits / len(positive_ranks)
            self.all_positive_hits[topk] += int(hits == len(positive_ranks))

        if yield_weight is not None:
            self.yield_queries += 1
            self.yield_weight_sum += yield_weight
            self.yield_weighted_reciprocal_rank_sum += yield_weight / min(positive_ranks)
            self.yield_weighted_positive_rank_sum += yield_weight * sum(positive_ranks)
            self.yield_weighted_positive_instances += yield_weight * len(positive_ranks)
            for topk in self.topks:
                hits = sum(value <= topk for value in positive_ranks)
                self.yield_weighted_hits[topk] += yield_weight * int(hits > 0)
                self.yield_weighted_recall_sum[topk] += yield_weight * hits / len(positive_ranks)
                self.yield_weighted_all_positive_hits[topk] += yield_weight * int(
                    hits == len(positive_ranks)
                )

        negative_ranks = [rank[candidate_id] for candidate_id in judged_negatives if candidate_id in rank]
        if negative_ranks:
            self.judged_negative_queries += 1
            self.all_positive_over_all_judged_negative += int(max(positive_ranks) < min(negative_ranks))
            for positive_rank in positive_ranks:
                for negative_rank in negative_ranks:
                    self.judged_pair_comparisons += 1
                    self.judged_pair_wins += int(positive_rank < negative_rank)
            if yield_weight is not None:
                all_positive_win = int(max(positive_ranks) < min(negative_ranks))
                pair_count = len(positive_ranks) * len(negative_ranks)
                pair_wins = sum(
                    int(positive_rank < negative_rank)
                    for positive_rank in positive_ranks
                    for negative_rank in negative_ranks
                )
                self.yield_weighted_judged_query_sum += yield_weight
                self.yield_weighted_all_positive_over_all_judged_negative += (
                    yield_weight * all_positive_win
                )
                self.yield_weighted_pair_comparisons += yield_weight * pair_count
                self.yield_weighted_pair_wins += yield_weight * pair_wins

    def result(self) -> Dict[str, object]:
        if not self.queries:
            return {"queries": 0, "positive_instances": 0}
        output: Dict[str, object] = {
            "queries": self.queries,
            "positive_instances": self.positive_instances,
            "mrr": self.reciprocal_rank_sum / self.queries,
            "mean_positive_rank": self.positive_rank_sum / self.positive_instances,
            "judged_negative_queries": self.judged_negative_queries,
            "all_positives_over_all_judged_negatives_rate": (
                self.all_positive_over_all_judged_negative / self.judged_negative_queries
                if self.judged_negative_queries else None
            ),
            "positive_vs_judged_negative_pair_accuracy": (
                self.judged_pair_wins / self.judged_pair_comparisons
                if self.judged_pair_comparisons else None
            ),
        }
        for topk in self.topks:
            output[f"hit@{topk}"] = self.hits[topk] / self.queries
            output[f"recall@{topk}"] = self.recall_sum[topk] / self.queries
            output[f"all_positives_covered@{topk}"] = self.all_positive_hits[topk] / self.queries
        if self.yield_queries:
            query_denominator = self.yield_weight_sum or None
            positive_denominator = self.yield_weighted_positive_instances or None
            judged_denominator = self.yield_weighted_judged_query_sum or None
            pair_denominator = self.yield_weighted_pair_comparisons or None
            output.update({
                "yield_queries": self.yield_queries,
                "yield_weight_sum": self.yield_weight_sum,
                "yield_weighted_mrr": (
                    self.yield_weighted_reciprocal_rank_sum / query_denominator
                    if query_denominator is not None else None
                ),
                "yield_weighted_mean_positive_rank": (
                    self.yield_weighted_positive_rank_sum / positive_denominator
                    if positive_denominator is not None else None
                ),
                "yield_weighted_all_positives_over_all_judged_negatives_rate": (
                    self.yield_weighted_all_positive_over_all_judged_negative / judged_denominator
                    if judged_denominator is not None else None
                ),
                "yield_weighted_positive_vs_judged_negative_pair_accuracy": (
                    self.yield_weighted_pair_wins / pair_denominator
                    if pair_denominator is not None else None
                ),
            })
            for topk in self.topks:
                output[f"yield_weighted_hit@{topk}"] = (
                    self.yield_weighted_hits[topk] / query_denominator
                    if query_denominator is not None else None
                )
                output[f"yield_weighted_recall@{topk}"] = (
                    self.yield_weighted_recall_sum[topk] / query_denominator
                    if query_denominator is not None else None
                )
                output[f"yield_weighted_all_positives_covered@{topk}"] = (
                    self.yield_weighted_all_positive_hits[topk] / query_denominator
                    if query_denominator is not None else None
                )
        return output


def query_yield_weight(query: Mapping[str, object]) -> float:
    value = query.get("yield")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Query {query.get('query_id')} has no numeric yield: {value!r}")
    weight = float(value)
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError(
            f"Query {query.get('query_id')} yield must be finite and in [0, 1], got {value!r}."
        )
    return weight


def validate_query_candidates(
    query: Mapping[str, object],
    pool_ids: Sequence[str],
) -> Tuple[List[str], List[str]]:
    pool_set = set(pool_ids)
    positives = list(dict.fromkeys(str(value) for value in query.get("positive_candidate_ids", [])))
    negatives = list(dict.fromkeys(str(value) for value in query.get("judged_negative_candidate_ids", [])))
    if not positives:
        raise ValueError(f"Query {query.get('query_id')} has no positives.")
    missing = sorted(set(positives) - pool_set)
    if missing:
        raise ValueError(f"Query {query.get('query_id')} positives are absent from its pool: {missing}")
    overlap = sorted(set(positives) & set(negatives))
    if overlap:
        raise ValueError(f"Query {query.get('query_id')} labels candidates as both positive and negative: {overlap}")
    return positives, [value for value in negatives if value in pool_set]


def score_candidate_reagents(
    model,
    reaction_embedding: torch.Tensor,
    category_embedding: torch.Tensor,
    reagent_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Score one category's reagent pool with the model's training-time geometry."""
    fused_query = F.normalize(
        model.query_fusion(
            torch.cat(
                [
                    reaction_embedding.unsqueeze(0),
                    category_embedding.unsqueeze(0),
                    (reaction_embedding * category_embedding).unsqueeze(0),
                ],
                dim=-1,
            )
        ),
        dim=-1,
    )[0]
    return torch.matmul(fused_query, reagent_embeddings.T)


def evaluate(
    model,
    tokenizer,
    tokenizer_kwargs: Mapping[str, object],
    registry: HierarchicalConditionRegistry,
    internal_to_external: Mapping[Tuple[str, int], str],
    queries: Sequence[Mapping[str, object]],
    device: torch.device,
    topks: Sequence[int],
    reaction_batch_size: int,
    prediction_topk: int,
    predictions_path: Optional[Path],
    yield_weighted_metrics: bool = False,
) -> Dict[str, object]:
    topks = tuple(sorted({int(value) for value in topks if int(value) > 0}))
    if not topks:
        raise ValueError("eval.topks must contain a positive integer.")
    inference_index = model.build_inference_index(
        registry=registry,
        tokenizer=tokenizer,
        device=device,
        tokenizer_kwargs=dict(tokenizer_kwargs),
    )
    pools: Dict[str, List[str]] = {}
    for category_record in registry.category_records:
        category = category_record.name
        pools[category] = [
            internal_to_external[(category, reagent_id)]
            for reagent_id in registry.get_candidate_reagent_ids(category_record.category_id)
        ]

    accumulators: Dict[Tuple[str, str], MetricAccumulator] = {}
    prediction_handle = None
    if predictions_path is not None:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        prediction_handle = predictions_path.open("w", encoding="utf-8")
    try:
        progress = tqdm(range(0, len(queries), reaction_batch_size), desc="Evaluate queries", unit="batch")
        for start in progress:
            batch = queries[start : start + reaction_batch_size]
            reactions = [str(query["reaction"]) for query in batch]
            with torch.no_grad():
                reaction_embeddings = model.encode_reactions(
                    reactions,
                    tokenizer=tokenizer,
                    device=device,
                    tokenizer_kwargs=dict(tokenizer_kwargs),
                )
            for query, reaction_embedding in zip(batch, reaction_embeddings):
                category = str(query["category"])
                category_id = registry.get_category_id(category)
                candidate_ids = pools[category]
                positives, judged_negatives = validate_query_candidates(query, candidate_ids)
                category_embedding = inference_index["category_embeddings"][category_id]
                reagent_embeddings = inference_index["reagent_embeddings_by_category"][category_id]
                with torch.no_grad():
                    scores = score_candidate_reagents(
                        model=model,
                        reaction_embedding=reaction_embedding,
                        category_embedding=category_embedding,
                        reagent_embeddings=reagent_embeddings,
                    ).float().cpu().tolist()
                ranked_ids = [
                    candidate_id for candidate_id, _ in sorted(
                        zip(candidate_ids, scores), key=lambda item: (-item[1], item[0])
                    )
                ]
                evaluation_group = str(
                    query.get("evaluation_group")
                    or query.get("reagent_split")
                )
                yield_weight = query_yield_weight(query) if yield_weighted_metrics else None
                for key in (
                    ("overall", "overall"),
                    ("group", evaluation_group),
                    ("category", category),
                    ("group_category", f"{evaluation_group}/{category}"),
                ):
                    accumulators.setdefault(key, MetricAccumulator(topks=topks)).update(
                        ranked_ids, positives, judged_negatives, yield_weight=yield_weight
                    )
                if prediction_handle is not None:
                    score_by_id = dict(zip(candidate_ids, scores))
                    rank_by_id = {candidate_id: rank for rank, candidate_id in enumerate(ranked_ids, start=1)}
                    record = {
                        "query_id": query["query_id"],
                        "supervision_group_id": query["supervision_group_id"],
                        "evaluation_group": evaluation_group,
                        "category": category,
                        "yield": query.get("yield"),
                        "positive_ranks": {candidate_id: rank_by_id[candidate_id] for candidate_id in positives},
                        "judged_negative_ranks": {
                            candidate_id: rank_by_id[candidate_id] for candidate_id in judged_negatives
                        },
                        "top_candidates": [
                            {"candidate_id": candidate_id, "score": score_by_id[candidate_id], "rank": rank}
                            for rank, candidate_id in enumerate(ranked_ids[:prediction_topk], start=1)
                        ],
                    }
                    prediction_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        if prediction_handle is not None:
            prediction_handle.close()

    return {
        "overall": accumulators[("overall", "overall")].result(),
        "by_group": {
            name: accumulator.result()
            for (group, name), accumulator in sorted(accumulators.items()) if group == "group"
        },
        "by_category": {
            name: accumulator.result()
            for (group, name), accumulator in sorted(accumulators.items()) if group == "category"
        },
        "by_group_category": {
            name: accumulator.result()
            for (group, name), accumulator in sorted(accumulators.items()) if group == "group_category"
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the hierarchical retriever on Suzuki reagent seen/unseen splits."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Evaluation YAML path.")
    parser.add_argument(
        "--weights-path",
        "--checkpoint",
        dest="weights_path",
        default=None,
        help="Weights file/checkpoint directory. Defaults to the WEIGHTS_PATH environment variable.",
    )
    parser.add_argument("--device", default=None, help="Override eval.device, e.g. cuda:0 or cpu.")
    parser.add_argument("--seed", type=int, default=42, help="Evaluation random seed.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Write metrics.json and predictions.jsonl under this directory.",
    )
    parser.add_argument("--output", default=None, help="Override eval.output_json.")
    parser.add_argument("--predictions", default=None, help="Override eval.predictions_jsonl; use an empty value to disable.")
    parser.add_argument(
        "--yield-weighted-metrics",
        action="store_true",
        help=(
            "Read yield-only queries and report both original and yield-weighted "
            "ranking metrics."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    project_root = Path(__file__).resolve().parent
    config_path = resolve_path(args.config, project_root)
    config = load_yaml(config_path)
    dataset_cfg = dict(config.get("dataset") or {})
    model_entry = dict(config.get("model") or {})
    eval_cfg = dict(config.get("eval") or {})

    dataset_dir = resolve_path(
        dataset_cfg.get("path", "data/eval/reagent_seen_unseen"), project_root
    )
    checkpoint_value = args.weights_path or os.environ.get("WEIGHTS_PATH") or model_entry.get("weights_path")
    if not checkpoint_value:
        raise ValueError("Pass --weights-path or set the WEIGHTS_PATH environment variable.")
    checkpoint_path = resolve_checkpoint_path(checkpoint_value, project_root)
    if args.output_dir:
        output_dir = resolve_path(args.output_dir, project_root)
        output_path = resolve_path(args.output, project_root) if args.output else output_dir / "metrics.json"
        predictions_value = args.predictions if args.predictions is not None else output_dir / "predictions.jsonl"
    else:
        output_path = resolve_path(
            args.output
            or eval_cfg.get(
                "output_json", "outputs/reagent_seen_unseen/metrics.json"
            ),
            project_root,
        )
        predictions_value = (
            args.predictions
            if args.predictions is not None
            else eval_cfg.get(
                "predictions_jsonl",
                "outputs/reagent_seen_unseen/predictions.jsonl",
            )
        )
    predictions_path = resolve_path(predictions_value, project_root) if predictions_value else None
    device = choose_device(args.device or eval_cfg.get("device"))

    fallback_value = model_entry.get("fallback_config_path")
    fallback_path = resolve_path(fallback_value, project_root) if fallback_value else None
    model_cfg, model_config_source, model_type = load_checkpoint_model_config(checkpoint_path, fallback_path)
    # Candidate records cache their rendered category/reagent text at registry
    # construction time, so these versions must come from the checkpoint just
    # like the model architecture does. Evaluation YAML must not override them.
    prompt_renderer = prompt_renderer_from_model_config(model_cfg)
    categories_path = resolve_path(
        dataset_cfg.get("categories_path", "candidates/categories/categories.json"),
        project_root,
    )

    yield_weighted_metrics = bool(
        args.yield_weighted_metrics or eval_cfg.get("yield_weighted_metrics", False)
    )
    query_files = discover_query_files(
        dataset_dir,
        dataset_cfg.get("reagent_splits"),
        yield_only=yield_weighted_metrics,
    )
    queries, split_status = load_queries(
        query_files=query_files,
        skip_empty_splits=bool(dataset_cfg.get("skip_empty_splits", False)),
    )
    if not queries:
        raise ValueError("No non-empty reagent-split queries are available for evaluation.")
    registry, _, internal_to_external = build_registry(
        dataset_dir=dataset_dir,
        categories_path=categories_path,
        prompt_renderer=prompt_renderer,
    )
    print(f"Loaded {len(queries)} queries; reagent split status={split_status}", flush=True)
    print(f"Loading checkpoint {checkpoint_path} on {device}", flush=True)
    model, tokenizer, tokenizer_kwargs = load_model_and_tokenizer_for_arch(
        model_arch="hierarchical",
        model_cfg=model_cfg,
        weights_path=str(checkpoint_path),
        device=device,
    )
    metrics = evaluate(
        model=model,
        tokenizer=tokenizer,
        tokenizer_kwargs=tokenizer_kwargs,
        registry=registry,
        internal_to_external=internal_to_external,
        queries=queries,
        device=device,
        topks=eval_cfg.get("topks", [1, 3, 5, 10, 20]),
        reaction_batch_size=int(eval_cfg.get("reaction_batch_size", 64)),
        prediction_topk=int(eval_cfg.get("prediction_topk", 20)),
        predictions_path=predictions_path,
        yield_weighted_metrics=yield_weighted_metrics,
    )
    report = {
        "config_path": str(config_path),
        "dataset_path": str(dataset_dir),
        "model_config_source": model_config_source,
        "model_type": model_type,
        "checkpoint_path": str(checkpoint_path),
        "device": str(device),
        "yield_only": yield_weighted_metrics,
        "yield_weighted_metrics": yield_weighted_metrics,
        "reagent_split_status": split_status,
        "metrics": {
            "overall": metrics["overall"],
            "by_reagent_split": metrics["by_group"],
            "by_category": metrics["by_category"],
            "by_reagent_split_category": metrics["by_group_category"],
        },
        "predictions_jsonl": str(predictions_path) if predictions_path else None,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(report["metrics"]["overall"], ensure_ascii=False, indent=2), flush=True)
    print(f"Saved metrics to {output_path}", flush=True)


if __name__ == "__main__":
    main()
