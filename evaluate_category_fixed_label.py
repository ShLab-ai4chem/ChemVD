from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from tqdm.auto import tqdm

from core.hierarchical_condition_data import HierarchicalConditionRegistry
from core.prompt_renderer import PromptRenderer
from core.utils.eval_test_config import choose_device, load_yaml
from core.utils.eval_test_prediction import load_model_and_tokenizer_for_arch


FIXED_LABELS = {
    "Suzuki": ("Catalyst", "Ligand", "Base", "Solvent"),
    "Buchwald": ("Ligand", "Additive", "Base", "Solvent"),
}


@dataclass(frozen=True)
class ReactionExample:
    reaction_type: str
    source_file: str
    source_index: int
    original_index: object
    reaction: str
    truth_categories: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate category ranking with fixed Suzuki/Buchwald labels."
    )
    parser.add_argument(
        "--config-path",
        default="configs/category_fixed_label_eval.yaml",
        help="Evaluation config containing model, data, and runtime settings.",
    )
    parser.add_argument("--weights-path", required=True)
    parser.add_argument("--seed", type=int, default=42, help="Evaluation random seed.")
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override the output_root configured in the evaluation YAML.",
    )
    return parser.parse_args()


def _required(config: Mapping[str, object], key: str) -> object:
    if key not in config:
        raise ValueError(f"Missing required evaluation config key: {key}")
    return config[key]


def _checkpoint_output_name(weights_path: str) -> str:
    path = Path(weights_path)
    readable = "__".join(path.parts[-3:])
    slug = "".join(char if char.isalnum() or char in "-_." else "_" for char in readable)
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    return f"{slug}__{digest}"


def load_checkpoint_model_definition(
    weights_path: str | Path,
) -> tuple[dict[str, object], str, Path]:
    """Load the model definition saved alongside a training checkpoint."""
    path = Path(weights_path)
    if path.is_dir():
        candidates = (
            path / "trainable_weights.safetensors",
            path / "projection_weights.pth",
        )
        existing = [candidate for candidate in candidates if candidate.is_file()]
        if len(existing) != 1:
            raise ValueError(
                "Checkpoint directory must contain exactly one supported weights file; "
                f"found {existing} in {path}."
            )
        path = existing[0]

    metadata_path = path.parent / "model_config.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing {metadata_path}. Each checkpoint must use the model definition "
            "saved beside its weights."
        )
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, Mapping) or not isinstance(
        metadata.get("model_config"), Mapping
    ):
        raise ValueError(f"Invalid checkpoint model metadata: {metadata_path}")

    model_type = metadata.get("model_type", "HierarchicalConditionRetriever")
    if model_type != "HierarchicalConditionRetriever":
        raise ValueError(f"Unsupported model_type={model_type!r} in {metadata_path}")
    return dict(metadata["model_config"]), "hierarchical", path


def _join_smiles(entities: object, *, context: str) -> str:
    if not isinstance(entities, list):
        raise ValueError(f"{context} must be a list.")
    smiles = [
        str(entity.get("smiles", "")).strip()
        for entity in entities
        if isinstance(entity, Mapping) and str(entity.get("smiles", "")).strip()
    ]
    if not smiles:
        raise ValueError(f"{context} contains no SMILES.")
    return ".".join(smiles)


def _suzuki_reaction(record: Mapping[str, object], *, context: str) -> str:
    positive = record.get("positive")
    if not isinstance(positive, Mapping):
        raise ValueError(f"{context}.positive must be an object.")
    reactants = _join_smiles(positive.get("Reactant"), context=f"{context}.positive.Reactant")
    products = _join_smiles(positive.get("Product"), context=f"{context}.positive.Product")
    return f"{reactants}>>{products}"


def _buchwald_reaction(record: Mapping[str, object], *, context: str) -> str:
    data = record.get("data")
    if not isinstance(data, Mapping):
        raise ValueError(f"{context}.data must be an object.")
    reaction_smiles = str(data.get("smiles", "")).strip()
    parts = reaction_smiles.split(">")
    if len(parts) != 3 or not parts[0].strip() or not parts[2].strip():
        raise ValueError(f"{context}.data.smiles is not reactants>agents>products.")
    # Deliberately discard the agent section: category inference sees only R + P.
    return f"{parts[0].strip()}>>{parts[2].strip()}"


def load_examples(
    path: str | Path,
    reaction_type: str,
    *,
    max_samples: int | None = None,
) -> list[ReactionExample]:
    if reaction_type not in FIXED_LABELS:
        raise ValueError(f"Unsupported reaction type: {reaction_type!r}")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("--max-samples-per-type must be positive when supplied.")
    path = Path(path)
    extractor = _suzuki_reaction if reaction_type == "Suzuki" else _buchwald_reaction
    examples: list[ReactionExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, Mapping):
                raise ValueError(f"{path}:{line_number} must contain a JSON object.")
            reaction = extractor(record, context=f"{path}:{line_number}")
            examples.append(
                ReactionExample(
                    reaction_type=reaction_type,
                    source_file=str(path),
                    source_index=line_number - 1,
                    original_index=record.get("original_index", line_number - 1),
                    reaction=reaction,
                    truth_categories=FIXED_LABELS[reaction_type],
                )
            )
            if max_samples is not None and len(examples) >= max_samples:
                break
    if not examples:
        raise ValueError(f"No reactions loaded from {path}.")
    return examples


def _batched(items: Sequence[ReactionExample], batch_size: int) -> Iterable[Sequence[ReactionExample]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def summarize_results(results: Sequence[Mapping[str, object]], top_k: int) -> dict[str, object]:
    if not results:
        raise ValueError("Cannot summarize empty results.")
    truth_total = sum(int(item["truth_count"]) for item in results)
    hit_total = sum(int(item["truth_hits"]) for item in results)
    return {
        "num_samples": len(results),
        "top_k": top_k,
        "truth_hits": hit_total,
        "truth_labels": truth_total,
        f"truth_coverage@{top_k}": hit_total / truth_total,
        f"macro_truth_coverage@{top_k}": sum(
            float(item["truth_coverage"]) for item in results
        )
        / len(results),
        f"precision@{top_k}": hit_total / sum(len(item["top_categories"]) for item in results),
        f"at_least_one_truth_hit_rate@{top_k}": sum(
            int(item["truth_hits"]) > 0 for item in results
        )
        / len(results),
        f"all_truth_hit_rate@{top_k}": sum(
            int(item["truth_hits"]) == int(item["truth_count"]) for item in results
        )
        / len(results),
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    eval_config = load_yaml(args.config_path)
    batch_size = int(eval_config.get("batch_size", 32))
    top_k = int(eval_config.get("top_k", 5))
    max_samples = eval_config.get("max_samples_per_type")
    max_samples = int(max_samples) if max_samples is not None else None
    if batch_size <= 0:
        raise ValueError("Evaluation config batch_size must be positive.")

    datasets = _required(eval_config, "datasets")
    if not isinstance(datasets, Mapping):
        raise ValueError("Evaluation config datasets must be a mapping.")
    try:
        suzuki_path = str(datasets["Suzuki"])
        buchwald_path = str(datasets["Buchwald"])
    except KeyError as exc:
        raise ValueError(f"Evaluation config datasets is missing {exc.args[0]!r}.") from exc

    examples = load_examples(
        suzuki_path, "Suzuki", max_samples=max_samples
    ) + load_examples(
        buchwald_path, "Buchwald", max_samples=max_samples
    )

    model_cfg, model_arch, weights_path = load_checkpoint_model_definition(args.weights_path)

    prompt_renderer = PromptRenderer(
        reaction_version=str(model_cfg.get("reaction_prompt", "R0")).upper(),
        category_version=str(model_cfg.get("category_prompt", "C_LEGACY")).upper(),
        reagent_version=str(model_cfg.get("reagent_prompt", "G_LEGACY")).upper(),
    )
    registry = HierarchicalConditionRegistry(
        categories_path=str(
            eval_config.get("categories_path", "candidates/categories/categories.json")
        ),
        prompt_renderer=prompt_renderer,
    )
    records = list(registry.category_records)
    category_names = [record.name for record in records]
    normalized_name_by_lower = {name.lower(): name for name in category_names}
    for labels in FIXED_LABELS.values():
        missing = [label for label in labels if label.lower() not in normalized_name_by_lower]
        if missing:
            raise ValueError(f"Fixed labels absent from category registry: {missing}")
    if top_k <= 0 or top_k > len(records):
        raise ValueError(f"--top-k must be between 1 and {len(records)}.")

    device = choose_device(eval_config.get("device"))
    model, tokenizer, tokenizer_kwargs = load_model_and_tokenizer_for_arch(
        model_arch=model_arch,
        model_cfg=model_cfg,
        weights_path=str(weights_path),
        device=device,
    )
    results: list[dict[str, object]] = []
    with torch.inference_mode():
        category_embeddings = model.encode_categories(
            records,
            tokenizer=tokenizer,
            device=device,
            tokenizer_kwargs=tokenizer_kwargs,
        )
        progress = tqdm(total=len(examples), desc="Fixed-label category inference", unit="sample")
        for batch in _batched(examples, batch_size):
            reaction_embeddings = model.encode_reactions(
                [item.reaction for item in batch],
                tokenizer=tokenizer,
                device=device,
                tokenizer_kwargs=tokenizer_kwargs,
            )
            score_matrix = (reaction_embeddings @ category_embeddings.T).detach().cpu()
            for example, scores in zip(batch, score_matrix):
                top_indices = torch.topk(scores, k=top_k).indices.tolist()
                top_categories = [
                    {
                        "rank": rank,
                        "category": category_names[index],
                        "score": float(scores[index]),
                    }
                    for rank, index in enumerate(top_indices, start=1)
                ]
                truth_lower = {label.lower() for label in example.truth_categories}
                hits = sum(
                    item["category"].lower() in truth_lower for item in top_categories
                )
                results.append(
                    {
                        "reaction_type": example.reaction_type,
                        "source_file": example.source_file,
                        "source_index": example.source_index,
                        "original_index": example.original_index,
                        "reaction": example.reaction,
                        "truth_categories": list(example.truth_categories),
                        "top_categories": top_categories,
                        "truth_hits": hits,
                        "truth_count": len(example.truth_categories),
                        "truth_coverage": hits / len(example.truth_categories),
                    }
                )
            progress.update(len(batch))
        progress.close()

    grouped = {
        reaction_type: [item for item in results if item["reaction_type"] == reaction_type]
        for reaction_type in FIXED_LABELS
    }
    summary = {
        "checkpoint": str(Path(weights_path).resolve()),
        "fixed_labels": {key: list(value) for key, value in FIXED_LABELS.items()},
        "evaluation_config": str(Path(args.config_path).resolve()),
        "model_config": str((weights_path.parent / "model_config.json").resolve()),
        "model_arch": model_arch,
        "overall": summarize_results(results, top_k),
        "by_reaction_type": {
            key: summarize_results(value, top_k) for key, value in grouped.items()
        },
    }
    output_root = Path(
        args.output_root
        if args.output_root is not None
        else str(_required(eval_config, "output_root"))
    )
    output_dir = output_root / _checkpoint_output_name(weights_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in results),
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
