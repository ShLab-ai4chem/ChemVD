import argparse
import json
import os
import warnings

from torch.utils.data import Subset, random_split
from transformers import AutoTokenizer, Qwen2Tokenizer, TrainingArguments, set_seed

from core.hierarchical_condition_data import (
    HierarchicalConditionDataCollator,
    HierarchicalConditionDataset,
    HierarchicalConditionRegistry,
)
from core.hierarchical_condition_eval import build_reagent_popularity_by_category
from core.hierarchical_condition_retriever import (
    HierarchicalConditionRetriever,
    filter_hierarchical_condition_retriever_kwargs,
)
from core.hierarchical_condition_trainer import HierarchicalConditionTrainer
from core.prompt_renderer import PromptRenderer
import core.utils as ex_utils
from hierarchical_condition_config import (
    _deep_merge,
    _select_variant,
    load_config as _load_config,
)


def _load_tokenizer(model_cfg, stream="category"):
    model_path = model_cfg.get(f"{stream}_model_path") or model_cfg["model_path"]
    trust_override = model_cfg.get(f"{stream}_trust_remote_code")
    tokenizer_kwargs = {
        "trust_remote_code": bool(
            model_cfg.get("trust_remote_code", False)
            if trust_override is None else trust_override
        ),
    }
    if os.path.isdir(model_path):
        tokenizer_kwargs["local_files_only"] = True
    if model_cfg.get("revision"):
        tokenizer_kwargs["revision"] = model_cfg["revision"]
    try:
        return AutoTokenizer.from_pretrained(model_path, **tokenizer_kwargs)
    except AttributeError as exc:
        config_path = os.path.join(model_path, "config.json")
        model_type = None
        if os.path.isfile(config_path):
            with open(config_path, "r", encoding="utf-8") as handle:
                model_type = json.load(handle).get("model_type")
        if model_type != "interns1" or "_update_trie" not in str(exc):
            raise
        warnings.warn(
            "Intern-S1's custom tokenizer uses the Transformers 4.x trie API; "
            "falling back to its Qwen2 vocabulary tokenizer for Transformers 5.x.",
            RuntimeWarning,
        )
        fallback_kwargs = {
            key: value
            for key, value in tokenizer_kwargs.items()
            if key != "trust_remote_code"
        }
        return Qwen2Tokenizer.from_pretrained(model_path, **fallback_kwargs)


def _apply_train_fraction(train_dataset, train_fraction):
    """Keep a deterministic prefix of the already seed-shuffled training set."""
    train_fraction = float(train_fraction)
    if not 0.0 < train_fraction <= 1.0:
        raise ValueError(f"dataset.train_fraction must be in (0, 1], got {train_fraction}")
    if train_fraction == 1.0:
        return train_dataset

    original_size = len(train_dataset)
    selected_size = max(1, int(original_size * train_fraction))
    train_dataset = Subset(train_dataset, range(selected_size))
    print(
        f"Using {selected_size}/{original_size} training samples "
        f"({100.0 * train_fraction:g}%)."
    )
    return train_dataset


def _dataset_samples(dataset):
    return [dataset[index] for index in range(len(dataset))]


def main(
    args,
    model_class=HierarchicalConditionRetriever,
    model_kwargs_filter=filter_hierarchical_condition_retriever_kwargs,
    experiment_name="hierarchical_condition_retriever",
    compact_output_layout=False,
):
    # Seed before dataset splitting and model construction; Trainer's seed setup
    # happens too late to control randomly initialized projection/fusion weights.
    set_seed(int(args["base"].get("seed", 42)))
    if "wandb_project" in args["base"]:
        os.environ["WANDB_PROJECT"] = args["base"]["wandb_project"]
    if "wandb_run_name" in args["base"]:
        os.environ["WANDB_NAME"] = args["base"]["wandb_run_name"]

    dataset_cfg = args["dataset"]
    model_cfg = args["model"]
    if str(model_cfg.get("reaction_encoder_type", "text")).strip().lower() in {"drfp", "rxnfp"}:
        model_cfg["reaction_prompt"] = "R0"
    if str(model_cfg.get("reagent_encoder_type", "text")).strip().lower() in {"morgan", "dmpnn"}:
        model_cfg["reagent_prompt"] = "G0"
    backbone_name = os.path.basename(model_cfg["model_path"].rstrip("/"))
    categories_path = dataset_cfg.get("categories_path", "candidates/categories/categories.json")
    file_suffix = dataset_cfg.get("sufix", ".jsonl")

    reaction_tokenizer = _load_tokenizer(model_cfg, "reaction")
    category_tokenizer = _load_tokenizer(model_cfg, "category")
    reagent_tokenizer = _load_tokenizer(model_cfg, "reagent")
    tokenizer = category_tokenizer
    retriever_tokenizers = {
        "reaction": reaction_tokenizer,
        "category": category_tokenizer,
        "reagent": reagent_tokenizer,
    }
    prompt_renderer = PromptRenderer(
        reaction_version=model_cfg.get("reaction_prompt", "R0"),
        category_version=model_cfg.get("category_prompt", "C_LEGACY"),
        reagent_version=model_cfg.get("reagent_prompt", "G_LEGACY"),
    )

    train_data_source = ex_utils.get_train_data_source(dataset_cfg)
    train_dataset = HierarchicalConditionDataset(
        data_path=train_data_source,
        categories_path=categories_path,
        merge_category=dataset_cfg.get("merge_category", True),
        shuffle=True,
        file_suffix=file_suffix,
        seed=args["base"].get("seed", 42),
        strict_unknown_category=dataset_cfg.get("strict_unknown_category", False),
        build_registry=False,
        low_yield_threshold=model_cfg.get("low_yield_threshold", 0.2),
        high_yield_threshold=model_cfg.get("high_yield_threshold", 0.7),
    )
    registry_samples = train_dataset.data

    eval_dataset_path = dataset_cfg.get("eval_dataset_path")
    if eval_dataset_path:
        registry = HierarchicalConditionRegistry.from_samples(
            registry_samples,
            categories_path=categories_path,
            prompt_renderer=prompt_renderer,
        )
        eval_dataset = HierarchicalConditionDataset(
            data_path=eval_dataset_path,
            categories_path=categories_path,
            merge_category=dataset_cfg.get("merge_category", True),
            shuffle=False,
            file_suffix=file_suffix,
            strict_unknown_category=dataset_cfg.get("strict_unknown_category", False),
            build_registry=False,
            low_yield_threshold=model_cfg.get("low_yield_threshold", 0.2),
            high_yield_threshold=model_cfg.get("high_yield_threshold", 0.7),
        )
    else:
        train_size = int(dataset_cfg["train_eval_rate"] * len(train_dataset))
        eval_size = len(train_dataset) - train_size
        train_dataset, eval_dataset = random_split(train_dataset, [train_size, eval_size])
        registry_samples = [train_dataset.dataset[idx] for idx in train_dataset.indices]
        registry = HierarchicalConditionRegistry.from_samples(
            registry_samples,
            categories_path=categories_path,
            prompt_renderer=prompt_renderer,
        )

    train_dataset = _apply_train_fraction(
        train_dataset,
        dataset_cfg.get("train_fraction", 1.0),
    )
    training_samples = _dataset_samples(train_dataset)

    hard_negative_reagent_ids_by_category = build_reagent_popularity_by_category(
        samples=training_samples,
        registry=registry,
    )

    data_collator = HierarchicalConditionDataCollator(
        tokenizer=tokenizer,
        registry=registry,
        reaction_tokenizer=reaction_tokenizer,
        category_tokenizer=category_tokenizer,
        reagent_tokenizer=reagent_tokenizer,
        reaction_max_length=model_cfg.get("reaction_max_length", 512),
        category_max_length=model_cfg.get("category_max_length", 256),
        reagent_max_length=model_cfg.get("reagent_max_length", 256),
        max_negative_reagents_per_category=model_cfg.get("max_negative_reagents_per_category"),
        negative_sampling_seed=args["base"].get("seed", 42),
        hard_negative_reagent_ids_by_category=hard_negative_reagent_ids_by_category,
        hard_negative_ratio=model_cfg.get("hard_negative_ratio", 0.5),
        frequency_reference_samples=training_samples,
        category_reweighting_strategy=model_cfg.get("category_reweighting_strategy", "none"),
        reagent_reweighting_strategy=model_cfg.get("reagent_reweighting_strategy", "none"),
        category_reweighting_beta=model_cfg.get("category_reweighting_beta", 0.999),
        reagent_reweighting_beta=model_cfg.get("reagent_reweighting_beta", 0.9999),
        reagent_reweight_with_category=model_cfg.get("reagent_reweight_with_category", True),
        reweighting_max_factor=model_cfg.get("reweighting_max_factor", 10.0),
        use_yield_weighting=model_cfg.get("use_yield_weighting", False),
        use_low_yield_negative_loss=model_cfg.get("use_low_yield_negative_loss", False),
        low_yield_threshold=model_cfg.get("low_yield_threshold", 0.2),
        high_yield_threshold=model_cfg.get("high_yield_threshold", 0.7),
        yield_positive_weight_max=model_cfg.get("yield_positive_weight_max", 1.0),
        tokenizer_kwargs=model_cfg.get("tokenizer_kwargs"),
        reaction_encoder_type=model_cfg.get("reaction_encoder_type", "text"),
        rxnfp_model_path=model_cfg.get("rxnfp_model_path"),
        drfp_fingerprint_size=model_cfg.get("drfp_fingerprint_size", 2048),
        drfp_radius=model_cfg.get("drfp_radius", 3),
        reagent_encoder_type=model_cfg.get("reagent_encoder_type", "text"),
        morgan_fingerprint_size=model_cfg.get("morgan_fingerprint_size", 2048),
        morgan_radius=model_cfg.get("morgan_radius", 2),
        morgan_include_chirality=model_cfg.get("morgan_include_chirality", True),
    )

    model_kwargs = model_kwargs_filter(model_cfg)
    model = model_class(**model_kwargs)

    run_name = os.environ.get("RUN_NAME")
    if compact_output_layout:
        output_dir = os.path.join(
            args["base"]["output_dir"], dataset_cfg["dataset_name"], experiment_name
        )
    else:
        output_dir = os.path.join(
            args["base"]["output_dir"],
            dataset_cfg["dataset_name"],
            backbone_name,
            experiment_name,
            *(run_name,) if run_name else (),
        )
    tensorboard_logging_dir = os.path.join(
        args["base"]["logging_dir"],
        dataset_cfg["dataset_name"],
        backbone_name,
        experiment_name,
        *(run_name,) if run_name else (),
    )
    trainer_args = ex_utils.configure_training_runtime(
        args["base"],
        tensorboard_logging_dir=tensorboard_logging_dir,
    )
    training_args = TrainingArguments(
        output_dir=output_dir,
        **trainer_args,
    )

    trainer = HierarchicalConditionTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        retriever_eval_cfg=args.get("retriever_eval", {}),
        retriever_registry=registry,
        retriever_tokenizer=retriever_tokenizers,
        retriever_tokenizer_kwargs=model_cfg.get("tokenizer_kwargs"),
    )
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/hierarchical_condition_retriever.yaml",
        help="Path to the training configuration YAML file.",
    )
    parser.add_argument(
        "--ablation",
        help="Ablation variant declared in the configuration file.",
    )
    parser.add_argument(
        "--experiment",
        help="Experiment variant declared in the configuration file.",
    )
    parser.add_argument("--seed", type=int, help="Override the training and data seed.")
    parser.add_argument(
        "--train-fraction",
        type=float,
        help="Use this fraction of the seed-shuffled training set; must be in (0, 1].",
    )
    parser.add_argument("--output-dir", help="Override base.output_dir.")
    parser.add_argument("--logging-dir", help="Override base.logging_dir.")
    cli_args = parser.parse_args()
    configs = _load_config(cli_args.config, cli_args.ablation, cli_args.experiment)
    if cli_args.seed is not None:
        configs["base"]["seed"] = cli_args.seed
        configs["base"].setdefault("trainer_args", {})["seed"] = cli_args.seed
        configs["base"]["trainer_args"]["data_seed"] = cli_args.seed
    if cli_args.train_fraction is not None:
        configs["dataset"]["train_fraction"] = cli_args.train_fraction
    if cli_args.output_dir:
        configs["base"]["output_dir"] = cli_args.output_dir
    if cli_args.logging_dir:
        configs["base"]["logging_dir"] = cli_args.logging_dir
    main(configs)
