from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Mapping, Optional, Sequence

from core.utils.closed_csv_space_metrics import (
    evaluate_closed_csv_subspace,
    score_closed_candidate_pool,
)
from core.utils.eval_test_config import (
    choose_device,
    load_yaml,
    resolve_arch_eval_cfg,
    resolve_model_arch,
    resolve_model_config_path,
    resolve_tokenizer_kwargs,
    resolve_weights_path,
)
from core.utils.eval_test_prediction import load_model_and_tokenizer_for_arch
from core.utils.manual_csv_eval_data import (
    build_observed_only_csv_pool,
    keep_first_reaction_per_dataset,
    load_manual_csv_datasets,
    load_manifest_evaluation_output_dirs,
    split_manual_datasets_by_reaction,
)


DEFAULT_CONFIG_PATH = "configs/csv_eval.yaml"


def _resolve_categories_path(test_config: Mapping[str, object], override_path: Optional[str]) -> str:
    if override_path:
        return override_path
    dataset_cfg = dict(test_config.get("dataset") or {})
    return str(dataset_cfg.get("categories_path", "candidates/categories/categories.json"))


def _resolve_csv_eval_cfg(test_config: Mapping[str, object]) -> Dict[str, object]:
    for key in ("manual_csv_eval", "csv_eval", "evaluation"):
        value = test_config.get(key)
        if isinstance(value, Mapping):
            return dict(value)
    return {}


def _write_json(path: str, payload: Mapping[str, object]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _resolve_output_json_path(
    csv_eval_cfg: Mapping[str, object],
    output_dir_override: Optional[str],
    output_json_override: Optional[str],
) -> Optional[str]:
    output_json = output_json_override if output_json_override is not None else csv_eval_cfg.get("output_json")
    if not output_json:
        return None

    output_json_path = str(output_json)
    if os.path.isabs(output_json_path):
        return output_json_path

    output_dir = output_dir_override if output_dir_override is not None else csv_eval_cfg.get("output_dir")
    if output_dir:
        return os.path.join(str(output_dir), output_json_path)
    return output_json_path


def _pool_size_summary(pool) -> Dict[str, object]:
    candidate_count = sum(len(candidates) for candidates in pool.candidates_by_category.values())
    observed_count = sum(len(keys) for keys in pool.observed_keys_by_category.values())
    return {
        "num_categories": len(pool.candidates_by_category),
        "candidate_count": candidate_count,
        "observed_count": observed_count,
        "distractor_count": max(0, candidate_count - observed_count),
        "metadata": dict(pool.metadata),
    }


def _format_pool_size_summary(pool) -> str:
    summary = _pool_size_summary(pool)
    return (
        f"categories={summary['num_categories']}, "
        f"candidates={summary['candidate_count']}, "
        f"observed={summary['observed_count']}, "
        f"distractors={summary['distractor_count']}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate model-selected closed CSV reagent spaces."
    )
    parser.add_argument("--info-json", default=None, help="Manual CSV evaluation manifest.")
    parser.add_argument("--test-config-path", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model-config-path", default=None)
    parser.add_argument("--weights-path", default=None)
    parser.add_argument("--model-arch", choices=["hierarchical"], default=None)
    parser.add_argument("--categories-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reagent-budget-multipliers", type=float, nargs="+", default=None)
    parser.add_argument("--reaction-grouping", choices=["strict_single", "split", "first"], default=None)
    parser.add_argument("--strict-names-map", action="store_true", default=None)
    parser.add_argument("--no-strict-names-map", action="store_false", dest="strict_names_map")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _resolve_closed_space_cfg(csv_eval_cfg: Mapping[str, object]) -> Dict[str, object]:
    raw = csv_eval_cfg.get("closed_space") or {}
    if not isinstance(raw, Mapping):
        raise ValueError("manual_csv_eval.closed_space must be a mapping.")
    config = dict(raw)
    return {
        "output_dir": config.get("output_dir", "outputs/eval_report/manual_csv_closed_space"),
        "output_json": config.get("output_json", "final.json"),
        "reagent_budget_multipliers": config.get(
            "reagent_budget_multipliers", [0.1, 0.2, 0.5, 0.8]
        ),
        "high_yield_threshold": config.get("high_yield_threshold", 0.7),
    }


def _validate_budgets(values: Sequence[float]) -> List[float]:
    budgets = [float(value) for value in values]
    invalid = [value for value in budgets if not 0.0 < value <= 1.0]
    if invalid:
        raise ValueError(f"reagent_budget_multipliers must be in (0, 1]; got {invalid}.")
    return budgets


def _load_closed_datasets(
    *, info_json: str, categories_path: str, strict_names_map: bool, reaction_grouping: str
):
    datasets = load_manual_csv_datasets(
        info_json_path=info_json,
        categories_path=categories_path,
        merge_category=True,
        strict_names_map=strict_names_map,
        reaction_grouping=reaction_grouping,
        require_reaction_types=True,
    )
    if reaction_grouping == "split":
        return split_manual_datasets_by_reaction(datasets)
    if reaction_grouping == "first":
        return keep_first_reaction_per_dataset(datasets)
    return datasets


def main() -> None:
    args = parse_args()
    test_config = load_yaml(args.test_config_path)
    csv_eval_cfg = _resolve_csv_eval_cfg(test_config)
    closed_config = _resolve_closed_space_cfg(csv_eval_cfg)

    info_json = args.info_json or str(
        csv_eval_cfg.get("info_json_path", csv_eval_cfg.get("info_json", "configs/closed_space_manifest.json"))
    )
    manifest_output_dir = load_manifest_evaluation_output_dirs(info_json).get("closed_space")
    if args.output_dir or manifest_output_dir:
        closed_config["output_dir"] = args.output_dir or manifest_output_dir

    budgets = _validate_budgets(
        args.reagent_budget_multipliers
        if args.reagent_budget_multipliers is not None
        else closed_config["reagent_budget_multipliers"]
    )
    high_yield_threshold = float(closed_config["high_yield_threshold"])
    if not 0.0 <= high_yield_threshold <= 1.0:
        raise ValueError("closed_space.high_yield_threshold must be in [0, 1].")

    reaction_grouping = args.reaction_grouping or str(
        csv_eval_cfg.get("reaction_grouping", "strict_single")
    )
    strict_names_map = (
        bool(args.strict_names_map)
        if args.strict_names_map is not None
        else bool(csv_eval_cfg.get("strict_names_map", True))
    )
    categories_path = _resolve_categories_path(test_config, args.categories_path)
    datasets = _load_closed_datasets(
        info_json=info_json,
        categories_path=categories_path,
        strict_names_map=strict_names_map,
        reaction_grouping=reaction_grouping,
    )
    pools = {
        dataset.entry.dataset_id: build_observed_only_csv_pool(dataset) for dataset in datasets
    }
    output_json = _resolve_output_json_path(
        csv_eval_cfg=closed_config,
        output_dir_override=args.output_dir,
        output_json_override=args.output_json,
    )

    if args.dry_run:
        payload = {
            "schema_version": 2,
            "mode": "closed_csv_space",
            "config": {
                "info_json": info_json,
                "reagent_budget_multipliers": budgets,
                "high_yield_threshold": high_yield_threshold,
            },
            "datasets": [
                {
                    "dataset_id": dataset.entry.dataset_id,
                    "candidate_counts_by_category": {
                        category: len(candidates)
                        for category, candidates in pools[dataset.entry.dataset_id].candidates_by_category.items()
                    },
                }
                for dataset in datasets
            ],
        }
        if output_json:
            _write_json(output_json, payload)
        else:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    model_arch = resolve_model_arch(test_config, args.model_arch)
    eval_config = resolve_arch_eval_cfg(test_config=test_config, model_arch=model_arch)
    weights_path = args.weights_path or resolve_weights_path(eval_config)
    checkpoint_dir = (
        weights_path if os.path.isdir(weights_path) else os.path.dirname(weights_path)
    )
    checkpoint_model_config = os.path.join(checkpoint_dir, "model_config.json")
    if os.path.isfile(checkpoint_model_config):
        with open(checkpoint_model_config, "r", encoding="utf-8") as handle:
            model_config = json.load(handle)["model_config"]
    else:
        model_config_path = resolve_model_config_path(
            test_config, model_arch, args.model_config_path
        )
        model_config = load_yaml(model_config_path)["model"]
    if args.device:
        eval_config["device"] = args.device
    device = choose_device(eval_config.get("device"))
    model, tokenizer, tokenizer_kwargs = load_model_and_tokenizer_for_arch(
        model_arch=model_arch,
        model_cfg=model_config,
        weights_path=weights_path,
        device=device,
    )
    tokenizer_kwargs = {
        **resolve_tokenizer_kwargs(model_config),
        **dict(tokenizer_kwargs or {}),
    }
    reports: List[Dict[str, object]] = []
    inference_id = f"seed-{args.seed}"
    for dataset in datasets:
        pool = pools[dataset.entry.dataset_id]
        print(
            f"Evaluating dataset={dataset.entry.dataset_id} "
            f"({_format_pool_size_summary(pool)})..."
        )
        ranked_by_category = score_closed_candidate_pool(
            pool=pool,
            reaction=dataset.reaction,
            model=model,
            tokenizer=tokenizer,
            categories_path=categories_path,
            device=device,
            tokenizer_kwargs=tokenizer_kwargs,
        )
        budget_reports = [
            evaluate_closed_csv_subspace(
                dataset=dataset,
                ranked_by_category=ranked_by_category,
                reagent_budget_multiplier=budget,
                high_yield_threshold=high_yield_threshold,
            )
            for budget in budgets
        ]
        reports.append(
            {
                "dataset_id": dataset.entry.dataset_id,
                "dataset_name": dataset.entry.name,
                "reaction_type": dataset.entry.reaction_type,
                "reaction": dataset.reaction,
                "inference_id": inference_id,
                "inference_seed": args.seed,
                "candidate_counts_by_category": {
                    category: len(candidates)
                    for category, candidates in pool.candidates_by_category.items()
                },
                "budgets": budget_reports,
            }
        )

    payload = {
        "schema_version": 2,
        "mode": "closed_csv_space",
        "config": {
            "info_json": info_json,
            "test_config_path": args.test_config_path,
            "weights_path": weights_path,
            "reagent_budget_multipliers": budgets,
            "high_yield_threshold": high_yield_threshold,
            "inference_seed": args.seed,
            "inference_runs": 1,
        },
        "reports": reports,
    }
    if output_json:
        _write_json(output_json, payload)
        print(f"Wrote closed-space evaluation to {output_json}")
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
