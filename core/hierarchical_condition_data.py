import glob
import json
import os
import random
from collections import defaultdict
import math
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

from .dmpnn import batch_molecule_graphs
from .prompt_renderer import PromptRenderer
from .reaction_features import encode_drfp, encode_morgan
from .reagent_sentinels import (
    is_none_source_value,
    none_category_from_name,
    none_reagent_key,
    none_reagent_name,
    normalize_none_category,
)
from .rxnfp import RXNFPTokenizer
from .utils.chem_tools import canonicalize_smiles, create_reaction_smiles
from .utils.merge_config import categorize_material
from .utils.yield_utils import (
    YIELD_BUCKET_LOW,
    compute_yield_positive_weight,
    parse_and_bucket_yield,
)


def _resolve_data_files(
    data_source: Union[str, Sequence[str]],
    file_suffix: str = ".jsonl",
) -> List[str]:
    if isinstance(data_source, (list, tuple)):
        file_list: List[str] = []
        for path in data_source:
            path = str(path)
            if os.path.isdir(path):
                pattern = os.path.join(path, f"*{file_suffix}") if file_suffix else os.path.join(path, "*")
                file_list.extend(glob.glob(pattern))
            elif any(token in path for token in ["*", "?", "["]):
                file_list.extend(glob.glob(path))
            else:
                file_list.append(path)
    elif isinstance(data_source, str):
        if os.path.isdir(data_source):
            pattern = os.path.join(data_source, f"*{file_suffix}") if file_suffix else os.path.join(data_source, "*")
            file_list = glob.glob(pattern)
        elif any(token in data_source for token in ["*", "?", "["]):
            file_list = glob.glob(data_source)
        elif os.path.isfile(data_source):
            file_list = [data_source]
        else:
            file_list = glob.glob(data_source)
    else:
        raise TypeError(f"Unsupported data_source type: {type(data_source)}")

    resolved = sorted([path for path in file_list if os.path.isfile(path)])
    if not resolved:
        raise ValueError(f"No data files found from data_source={data_source}")
    return resolved


@dataclass(frozen=True)
class CategoryRecord:
    category_id: int
    name: str
    inclusion: str
    notes: str
    text: str


@dataclass(frozen=True)
class ReagentRecord:
    reagent_id: int
    iupac: str
    smiles: str
    text: str


class HierarchicalConditionRegistry:
    def __init__(
        self,
        categories_path: str = "candidates/categories/categories.json",
        category_template: str = "Category: {name}.\nInclusion: {inclusion}\nNotes: {notes}",
        reagent_template: str = "IUPAC: {iupac}.\nSMILES: {smiles}.",
        extra_category_names: Optional[Sequence[str]] = None,
        prompt_renderer: Optional[PromptRenderer] = None,
    ):
        self.categories_path = categories_path
        self.category_template = category_template
        self.reagent_template = reagent_template
        self.prompt_renderer = prompt_renderer

        with open(categories_path, "r", encoding="utf-8") as handle:
            raw_categories = json.load(handle)

        self.category_records: List[CategoryRecord] = []
        self.category_name_to_id: Dict[str, int] = {}
        self.category_alias_to_id: Dict[str, int] = {}
        for category_id, (name, payload) in enumerate(raw_categories.items()):
            record = CategoryRecord(
                category_id=category_id,
                name=name,
                inclusion=str(payload.get("inclusion", "")).strip(),
                notes=str(payload.get("notes", "")).strip(),
                text=(prompt_renderer.render_category(
                    name=name,
                    inclusion=payload.get("inclusion", ""),
                    notes=payload.get("notes", ""),
                ) if prompt_renderer else self.build_category_text(
                    name=name,
                    inclusion=payload.get("inclusion", ""),
                    notes=payload.get("notes", ""),
                    template=category_template,
                )),
            )
            self.category_records.append(record)
            self.category_name_to_id[name] = category_id
            self.category_alias_to_id[str(name).strip().lower()] = category_id
            self.category_alias_to_id[str(name).strip().lower().replace(" ", "_")] = category_id

        for raw_name in extra_category_names or ():
            name = str(raw_name or "").strip().lower().replace(" ", "_")
            if not name or name in self.category_name_to_id or name in self.category_alias_to_id:
                continue
            category_id = len(self.category_records)
            record = CategoryRecord(
                category_id=category_id,
                name=name,
                inclusion="",
                notes="",
                text=(prompt_renderer.render_category(
                    name=name,
                    inclusion="",
                    notes="",
                ) if prompt_renderer else self.build_category_text(
                    name=name,
                    inclusion="",
                    notes="",
                    template=category_template,
                )),
            )
            self.category_records.append(record)
            self.category_name_to_id[name] = category_id
            self.category_alias_to_id[name] = category_id
            self.category_alias_to_id[name.replace("_", " ")] = category_id

        self.reagent_records: List[ReagentRecord] = []
        self.reagent_key_to_id: Dict[str, int] = {}
        self.reagent_smiles_to_id: Dict[str, int] = {}
        self.category_to_candidate_reagent_ids: Dict[int, List[int]] = {
            record.category_id: [] for record in self.category_records
        }

    @staticmethod
    def _deduplicate_preserve_order(values: Sequence[int]) -> List[int]:
        seen = set()
        deduplicated: List[int] = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            deduplicated.append(int(value))
        return deduplicated

    @staticmethod
    def build_category_text(
        name: str,
        inclusion: str,
        notes: str,
        template: str = "Category: {name}.\nInclusion: {inclusion}\nNotes: {notes}",
    ) -> str:
        return template.format(
            name=str(name).strip(),
            inclusion=str(inclusion).strip() or "N/A",
            notes=str(notes).strip() or "N/A",
        )

    @staticmethod
    def build_reagent_text(
        iupac: str,
        smiles: str,
        template: str = "IUPAC: {iupac}.\nSMILES: {smiles}.",
    ) -> str:
        return template.format(
            iupac=str(iupac).strip() or "Unknown",
            smiles=str(smiles).strip() or "Unknown",
        )

    def render_reagent_text(self, iupac: str, smiles: str) -> str:
        if self.prompt_renderer:
            return self.prompt_renderer.render_reagent(iupac=iupac, smiles=smiles)
        return self.build_reagent_text(iupac=iupac, smiles=smiles, template=self.reagent_template)

    def normalize_category_name(self, raw_category: str, merge_category: bool = True) -> Optional[str]:
        category = str(raw_category).strip().lower().replace("_", " ")
        # Canonical categories from categories.json must survive even when the
        # legacy merge table does not list them (for example, "nucleophile").
        direct_alias = category.replace(" ", "_")
        if direct_alias in self.category_alias_to_id:
            return self.category_records[self.category_alias_to_id[direct_alias]].name
        if merge_category:
            category = categorize_material(category)
        if not category:
            return None

        normalized = str(category).strip().lower().replace(" ", "_")
        category_id = self.category_alias_to_id.get(normalized)
        if category_id is None:
            return None
        return self.category_records[category_id].name

    @staticmethod
    def reagent_key(iupac: str, smiles: str) -> Optional[str]:
        none_category = none_category_from_name(iupac)
        if none_category is not None and not str(smiles or "").strip():
            return none_reagent_key(none_category)

        normalized_smiles = str(smiles or "").strip()
        if normalized_smiles:
            return f"smiles::{normalized_smiles}"

        normalized_iupac = str(iupac or "").strip().lower()
        if normalized_iupac:
            return f"iupac::{normalized_iupac}"
        return None

    def _resolve_existing_reagent_id(self, reagent_key: str) -> Optional[int]:
        return self.reagent_key_to_id.get(reagent_key)

    def register_reagent(self, reagent: Mapping[str, str], category_name: str) -> Optional[int]:
        category_id = self.get_category_id(category_name)
        iupac = str(reagent.get("iupac", "")).strip()
        smiles = str(reagent.get("smiles", "")).strip()
        reagent_key = self.reagent_key(iupac=iupac, smiles=smiles)
        if reagent_key is None:
            return None

        record_smiles = smiles
        reagent_id = self._resolve_existing_reagent_id(reagent_key)
        if reagent_id is None:
            reagent_id = len(self.reagent_records)
            self.reagent_records.append(
                ReagentRecord(
                    reagent_id=reagent_id,
                    iupac=iupac,
                    smiles=record_smiles,
                    text=(self.prompt_renderer.render_reagent(
                        iupac=iupac,
                        smiles=record_smiles,
                    ) if self.prompt_renderer else self.build_reagent_text(
                        iupac=iupac,
                        smiles=record_smiles,
                        template=self.reagent_template,
                    )),
                )
            )
        self.reagent_key_to_id[reagent_key] = reagent_id
        if reagent_key.startswith("smiles::"):
            self.reagent_smiles_to_id.setdefault(record_smiles, reagent_id)

        candidates = self.category_to_candidate_reagent_ids[category_id]
        if reagent_id not in candidates:
            candidates.append(reagent_id)
        return reagent_id

    def ingest_sample(self, sample: Mapping[str, object]) -> None:
        positive_reagents_by_category = sample.get("positive_reagents_by_category", {})
        if not isinstance(positive_reagents_by_category, Mapping):
            raise TypeError("positive_reagents_by_category must be a mapping.")

        for category_name, reagents in positive_reagents_by_category.items():
            try:
                self.get_category_id(category_name)
            except KeyError as exc:
                raise KeyError(
                    f"Category {category_name!r} is not defined in {self.categories_path}. "
                    "Please update candidates/categories/categories.json or fix the upstream mapping."
                ) from exc
            for reagent in reagents:
                self.register_reagent(reagent=reagent, category_name=category_name)

    def ingest_samples(self, samples: Iterable[Mapping[str, object]]) -> None:
        for sample in samples:
            self.ingest_sample(sample)

    @classmethod
    def from_samples(
        cls,
        samples: Iterable[Mapping[str, object]],
        categories_path: str = "candidates/categories/categories.json",
        category_template: str = "Category: {name}.\nInclusion: {inclusion}\nNotes: {notes}",
        reagent_template: str = "IUPAC: {iupac}.\nSMILES: {smiles}.",
        extra_category_names: Optional[Sequence[str]] = None,
        prompt_renderer: Optional[PromptRenderer] = None,
    ) -> "HierarchicalConditionRegistry":
        samples = list(samples)
        discovered_categories = set(extra_category_names or ())
        for sample in samples:
            positive_reagents_by_category = sample.get("positive_reagents_by_category", {})
            if isinstance(positive_reagents_by_category, Mapping):
                discovered_categories.update(str(category) for category in positive_reagents_by_category.keys())
        registry = cls(
            categories_path=categories_path,
            category_template=category_template,
            reagent_template=reagent_template,
            extra_category_names=sorted(discovered_categories),
            prompt_renderer=prompt_renderer,
        )
        registry.ingest_samples(samples)
        return registry

    def get_category_record(self, category: Union[int, str]) -> CategoryRecord:
        category_id = self.get_category_id(category)
        return self.category_records[category_id]

    def get_category_id(self, category: Union[int, str]) -> int:
        if isinstance(category, int):
            if category < 0 or category >= len(self.category_records):
                raise IndexError(f"Category index out of range: {category}")
            return category
        if category in self.category_name_to_id:
            return self.category_name_to_id[category]

        normalized_category = str(category).strip().lower()
        alias = normalized_category.replace(" ", "_")
        if normalized_category in self.category_alias_to_id:
            return self.category_alias_to_id[normalized_category]
        if alias in self.category_alias_to_id:
            return self.category_alias_to_id[alias]

        if category not in self.category_name_to_id:
            raise KeyError(f"Unknown category: {category}")
        return self.category_name_to_id[category]

    def get_category_texts(self) -> List[str]:
        return [record.text for record in self.category_records]

    def get_candidate_reagent_ids(self, category: Union[int, str]) -> List[int]:
        category_id = self.get_category_id(category)
        return self._deduplicate_preserve_order(self.category_to_candidate_reagent_ids.get(category_id, []))

    def get_reagent_record(self, reagent_id: int) -> ReagentRecord:
        return self.reagent_records[reagent_id]

    def get_reagent_texts(self, reagent_ids: Sequence[int]) -> List[str]:
        return [self.get_reagent_record(reagent_id).text for reagent_id in reagent_ids]

    def lookup_reagent_id(self, reagent: Mapping[str, str]) -> Optional[int]:
        reagent_key = self.reagent_key(
            iupac=str(reagent.get("iupac", "")).strip(),
            smiles=str(reagent.get("smiles", "")).strip(),
        )
        if reagent_key is None:
            return None
        return self._resolve_existing_reagent_id(reagent_key)

    def export_metadata(self) -> Dict[str, object]:
        return {
            "categories_path": self.categories_path,
            "category_records": [asdict(record) for record in self.category_records],
            "reagent_records": [asdict(record) for record in self.reagent_records],
            "category_to_candidate_reagent_ids": self.category_to_candidate_reagent_ids,
        }


class HierarchicalConditionDataset(Dataset):
    def __init__(
        self,
        data_path: Union[str, Sequence[str]],
        categories_path: str = "candidates/categories/categories.json",
        merge_category: bool = True,
        shuffle: bool = False,
        file_suffix: str = ".jsonl",
        seed: int = 42,
        strict_unknown_category: bool = False,
        build_registry: bool = True,
        low_yield_threshold: float = 0.2,
        high_yield_threshold: float = 0.7,
        prompt_renderer: Optional[PromptRenderer] = None,
    ):
        self.categories_path = categories_path
        self.merge_category = merge_category
        self.file_suffix = file_suffix
        self.seed = seed
        self.strict_unknown_category = strict_unknown_category
        self.low_yield_threshold = float(low_yield_threshold)
        self.high_yield_threshold = float(high_yield_threshold)
        self.prompt_renderer = prompt_renderer or PromptRenderer()
        self.preserve_unknown_categories = False
        self.stats = defaultdict(int)
        self._normalizer = HierarchicalConditionRegistry(
            categories_path=categories_path,
            prompt_renderer=self.prompt_renderer,
        )

        self.data = self._load_data(data_path)
        if shuffle:
            random.Random(seed).shuffle(self.data)

        self.registry = None
        if build_registry:
            self.registry = HierarchicalConditionRegistry.from_samples(
                self.data,
                categories_path=categories_path,
                prompt_renderer=self.prompt_renderer,
            )

    @classmethod
    def build_sample_like_training(
        cls,
        sample: Mapping[str, object],
        categories_path: str = "candidates/categories/categories.json",
        merge_category: bool = True,
        strict_unknown_category: bool = False,
        preserve_unknown_categories: bool = False,
        low_yield_threshold: float = 0.2,
        high_yield_threshold: float = 0.7,
        prompt_renderer: Optional[PromptRenderer] = None,
    ) -> Tuple[Optional[Dict[str, object]], Dict[str, int]]:
        """Process one raw sample with the same normalizer used by training data loading."""
        processor = cls.__new__(cls)
        processor.categories_path = categories_path
        processor.merge_category = merge_category
        processor.file_suffix = ".jsonl"
        processor.seed = 42
        processor.strict_unknown_category = strict_unknown_category
        processor.preserve_unknown_categories = preserve_unknown_categories
        processor.low_yield_threshold = float(low_yield_threshold)
        processor.high_yield_threshold = float(high_yield_threshold)
        processor.prompt_renderer = prompt_renderer or PromptRenderer()
        processor.stats = defaultdict(int)
        processor._normalizer = HierarchicalConditionRegistry(
            categories_path=categories_path,
            prompt_renderer=processor.prompt_renderer,
        )
        processed = processor._process_sample(dict(sample))
        if processed is not None:
            processor.stats["valid_samples"] += 1
        return processed, dict(processor.stats)

    def _iter_lines(self, data_path: Union[str, Sequence[str]]) -> Iterable[str]:
        for file_path in _resolve_data_files(data_path, file_suffix=self.file_suffix):
            with open(file_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        yield line

    @staticmethod
    def _normalize_smiles(smiles: object) -> str:
        if isinstance(smiles, list):
            smiles = smiles[0] if smiles else ""
        normalized_smiles = str(smiles or "").strip()
        if not normalized_smiles:
            return ""
        return canonicalize_smiles(normalized_smiles) or ""

    @classmethod
    def _normalize_entity(cls, entity: Mapping[str, object]) -> Optional[Dict[str, str]]:
        iupac = entity.get("iupac", "") if isinstance(entity, Mapping) else ""
        smiles = entity.get("smiles", "") if isinstance(entity, Mapping) else ""

        if isinstance(iupac, list):
            iupac = iupac[0] if iupac else ""

        normalized = {
            "iupac": str(iupac or "").strip(),
            "smiles": cls._normalize_smiles(smiles),
        }
        if not normalized["iupac"] and not normalized["smiles"]:
            return None
        return normalized

    @staticmethod
    def _normalize_component_key(component_name: object) -> str:
        return str(component_name or "").strip().lower().replace(" ", "_")

    @staticmethod
    def _iter_entities(raw_entities: object) -> Iterable[Mapping[str, object]]:
        if isinstance(raw_entities, Mapping):
            yield raw_entities
            return
        if isinstance(raw_entities, (list, tuple)):
            for item in raw_entities:
                if isinstance(item, Mapping):
                    yield item

    def _pop_entities_by_key(
        self,
        components: Dict[str, object],
        target_key: str,
    ) -> List[Dict[str, str]]:
        normalized_target = self._normalize_component_key(target_key)
        entities: List[Dict[str, str]] = []

        for raw_key in list(components.keys()):
            if self._normalize_component_key(raw_key) != normalized_target:
                continue
            raw_entities = components.pop(raw_key, [])
            for raw_entity in self._iter_entities(raw_entities):
                entity = self._normalize_entity(raw_entity)
                if entity is not None:
                    entities.append(entity)

        return entities

    def _collect_positive_reagents(
        self,
        components: Mapping[str, object],
    ) -> Dict[str, List[Dict[str, str]]]:
        return self._collect_condition_reagents(components)

    def _collect_condition_reagents(
        self,
        components: Mapping[str, object],
    ) -> Dict[str, List[Dict[str, str]]]:
        reagents_by_category: Dict[str, List[Dict[str, str]]] = {}
        seen_reagent_keys_by_category: Dict[str, set] = defaultdict(set)

        for raw_category, raw_entities in components.items():
            if not raw_entities:
                continue

            normalized_component = self._normalize_component_key(raw_category)
            if normalized_component in {"reactant", "product"}:
                continue

            category_name = self._normalizer.normalize_category_name(
                raw_category=raw_category,
                merge_category=self.merge_category,
            )
            if category_name is None:
                self.stats["skipped_unknown_categories"] += 1
                if self.strict_unknown_category:
                    raise ValueError(
                        f"Category {raw_category!r} cannot be mapped to candidates/categories/categories.json."
                    )
                if not getattr(self, "preserve_unknown_categories", False):
                    continue
                category_name = normalized_component

            for raw_entity in self._iter_entities(raw_entities):
                entity = self._normalize_entity(raw_entity)
                if entity is None:
                    self.stats["skipped_empty_reagents"] += 1
                    continue

                none_category = normalize_none_category(category_name)
                if (
                    none_category is not None
                    and not entity["smiles"]
                    and is_none_source_value(entity["iupac"])
                ):
                    entity = {
                        "iupac": str(none_reagent_name(none_category)),
                        "smiles": "",
                    }

                reagent_key = HierarchicalConditionRegistry.reagent_key(
                    iupac=entity["iupac"],
                    smiles=entity["smiles"],
                )
                if reagent_key is None or reagent_key in seen_reagent_keys_by_category[category_name]:
                    continue

                seen_reagent_keys_by_category[category_name].add(reagent_key)
                reagents_by_category.setdefault(category_name, []).append(entity)

        return reagents_by_category

    @staticmethod
    def _reagent_signature_set(reagents: Sequence[Mapping[str, str]]) -> set:
        signatures = set()
        for reagent in reagents:
            reagent_key = HierarchicalConditionRegistry.reagent_key(
                iupac=str(reagent.get("iupac", "")).strip(),
                smiles=str(reagent.get("smiles", "")).strip(),
            )
            if reagent_key is not None:
                signatures.add(reagent_key)
        return signatures

    def _compute_perturbed_categories(
        self,
        positive_reagents_by_category: Mapping[str, Sequence[Mapping[str, str]]],
        negative_reagents_by_category: Mapping[str, Sequence[Mapping[str, str]]],
    ) -> List[str]:
        perturbed_categories: List[str] = []
        category_names = set(positive_reagents_by_category.keys()) | set(negative_reagents_by_category.keys())
        for category_name in sorted(category_names):
            if self._reagent_signature_set(positive_reagents_by_category.get(category_name, ())) != (
                self._reagent_signature_set(negative_reagents_by_category.get(category_name, ()))
            ):
                perturbed_categories.append(category_name)
        return perturbed_categories

    def _extract_explicit_negative_conditions(
        self,
        sample: Mapping[str, object],
        positive_reagents_by_category: Mapping[str, List[Dict[str, str]]],
    ) -> List[Dict[str, object]]:
        raw_negative_conditions = sample.get("explicit_negative_conditions", sample.get("negative", []))
        if isinstance(raw_negative_conditions, Mapping):
            raw_negative_conditions = [raw_negative_conditions]
        if not isinstance(raw_negative_conditions, (list, tuple)):
            return []

        explicit_negative_conditions: List[Dict[str, object]] = []
        for raw_condition in raw_negative_conditions:
            if not isinstance(raw_condition, Mapping):
                continue

            raw_condition_components = raw_condition.get("reagents_by_category", raw_condition)
            if not isinstance(raw_condition_components, Mapping):
                continue

            components = dict(raw_condition_components)
            self._pop_entities_by_key(components, "reactant")
            self._pop_entities_by_key(components, "product")
            negative_reagents_by_category = self._collect_condition_reagents(components)
            if not negative_reagents_by_category:
                self.stats["samples_without_valid_explicit_negative_categories"] += 1
                continue

            negative_condition = {
                "categories": sorted(negative_reagents_by_category.keys()),
                "reagents_by_category": dict(negative_reagents_by_category),
                "perturbed_categories": self._compute_perturbed_categories(
                    positive_reagents_by_category=positive_reagents_by_category,
                    negative_reagents_by_category=negative_reagents_by_category,
                ),
            }

            for metadata_key in ("score", "reasoning"):
                if metadata_key in raw_condition:
                    negative_condition[metadata_key] = raw_condition.get(metadata_key)

            explicit_negative_conditions.append(negative_condition)

        return explicit_negative_conditions

    def _build_processed_sample(
        self,
        reaction: str,
        positive_reagents_by_category: Mapping[str, List[Dict[str, str]]],
        sample: Mapping[str, object],
    ) -> Optional[Dict[str, object]]:
        if not reaction:
            self.stats["missing_reaction_smiles"] += 1
            return None

        if not positive_reagents_by_category:
            self.stats["samples_without_positive_categories"] += 1
            return None

        processed_sample = {
            "reaction": reaction,
            "reaction_text": self.prompt_renderer.render_reaction(reaction),
            "reaction_smiles": reaction,
            "positive_categories": sorted(positive_reagents_by_category.keys()),
            "positive_reagents_by_category": dict(positive_reagents_by_category),
        }

        explicit_negative_conditions = self._extract_explicit_negative_conditions(
            sample=sample,
            positive_reagents_by_category=positive_reagents_by_category,
        )
        processed_sample["explicit_negative_conditions"] = explicit_negative_conditions
        if explicit_negative_conditions:
            self.stats["samples_with_explicit_negatives"] += 1
            self.stats["explicit_negative_conditions"] += len(explicit_negative_conditions)

        raw_yield = sample.get("yield")
        yield_value, yield_bucket = parse_and_bucket_yield(
            raw_yield=raw_yield,
            low_yield_threshold=self.low_yield_threshold,
            high_yield_threshold=self.high_yield_threshold,
        )
        processed_sample["yield"] = raw_yield
        processed_sample["yield_value"] = yield_value
        processed_sample["yield_bucket"] = yield_bucket
        if raw_yield is not None and yield_value is None:
            self.stats["invalid_yield_values"] += 1
        if "original_index" in sample:
            processed_sample["original_index"] = sample.get("original_index")

        return processed_sample

    def _process_preprocessed_sample(self, sample: Mapping[str, object]) -> Optional[Dict[str, object]]:
        reaction = str(sample.get("reaction", "") or "").strip()
        positive_reagents = sample.get("positive_reagents_by_category", {})
        if not isinstance(positive_reagents, Mapping):
            self.stats["parse_errors"] += 1
            return None

        normalized_positive_reagents = self._collect_positive_reagents(positive_reagents)
        return self._build_processed_sample(
            reaction=reaction,
            positive_reagents_by_category=normalized_positive_reagents,
            sample=sample,
        )

    def _process_sample(self, sample: Dict[str, object]) -> Optional[Dict[str, object]]:
        if not isinstance(sample, Mapping):
            self.stats["parse_errors"] += 1
            return None

        if "reaction" in sample and "positive_reagents_by_category" in sample:
            return self._process_preprocessed_sample(sample)

        raw_components = sample.get("positive", sample)
        if not isinstance(raw_components, Mapping):
            self.stats["parse_errors"] += 1
            return None

        components = dict(raw_components)
        reactants = [entity for entity in self._pop_entities_by_key(components, "reactant") if entity["smiles"]]
        products = [entity for entity in self._pop_entities_by_key(components, "product") if entity["smiles"]]

        if not reactants or not products:
            self.stats["missing_reaction_smiles"] += 1
            return None

        try:
            reaction = create_reaction_smiles(
                reactants_smiles=sorted({entity["smiles"] for entity in reactants}),
                products_smiles=sorted({entity["smiles"] for entity in products}),
            )
        except Exception:
            self.stats["invalid_reaction_smiles"] += 1
            return None

        positive_reagents_by_category = self._collect_positive_reagents(components)
        return self._build_processed_sample(
            reaction=reaction,
            positive_reagents_by_category=positive_reagents_by_category,
            sample=sample,
        )

    def _load_data(self, data_path: Union[str, Sequence[str]]) -> List[Dict[str, object]]:
        processed_data: List[Dict[str, object]] = []
        for line in self._iter_lines(data_path):
            processed = self._process_sample(json.loads(line))
            if processed is not None:
                processed_data.append(processed)
                self.stats["valid_samples"] += 1
        return processed_data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return self.data[idx]

    def get_summary(self) -> Dict[str, object]:
        summary = dict(self.stats)
        summary["num_categories"] = len(self._normalizer.category_records)
        summary["num_samples"] = len(self.data)
        if self.registry is not None:
            summary["num_reagents"] = len(self.registry.reagent_records)
        return summary


class HierarchicalConditionDataCollator:
    def __init__(
        self,
        tokenizer,
        registry: HierarchicalConditionRegistry,
        reaction_max_length: int = 512,
        category_max_length: int = 256,
        reagent_max_length: int = 256,
        max_negative_reagents_per_category: Optional[int] = None,
        negative_sampling_seed: Optional[int] = None,
        hard_negative_reagent_ids_by_category: Optional[Mapping[int, Sequence[int]]] = None,
        hard_negative_ratio: float = 0.0,
        frequency_reference_samples: Optional[Sequence[Mapping[str, object]]] = None,
        category_reweighting_strategy: str = "none",
        reagent_reweighting_strategy: str = "none",
        category_reweighting_beta: float = 0.999,
        reagent_reweighting_beta: float = 0.9999,
        reagent_reweight_with_category: bool = True,
        reweighting_max_factor: Optional[float] = 10.0,
        use_yield_weighting: bool = False,
        use_low_yield_negative_loss: bool = False,
        low_yield_threshold: float = 0.2,
        high_yield_threshold: float = 0.7,
        yield_positive_weight_max: float = 1.0,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
        backbone_feature_maps: Optional[Mapping[str, Mapping[str, torch.Tensor]]] = None,
        reaction_encoder_type: str = "text",
        rxnfp_model_path: Optional[str] = None,
        drfp_fingerprint_size: int = 2048,
        drfp_radius: int = 3,
        reagent_encoder_type: str = "text",
        morgan_fingerprint_size: int = 2048,
        morgan_radius: int = 2,
        morgan_include_chirality: bool = True,
        reaction_tokenizer=None,
        category_tokenizer=None,
        reagent_tokenizer=None,
    ):
        self.tokenizer = tokenizer
        self.stream_tokenizers = {
            "reaction": reaction_tokenizer or tokenizer,
            "category": category_tokenizer or tokenizer,
            "reagent": reagent_tokenizer or tokenizer,
        }
        self.registry = registry
        self.reaction_max_length = reaction_max_length
        self.category_max_length = category_max_length
        self.reagent_max_length = reagent_max_length
        if max_negative_reagents_per_category is None:
            self.max_negative_reagents_per_category = None
        else:
            self.max_negative_reagents_per_category = int(max_negative_reagents_per_category)
            if self.max_negative_reagents_per_category < 0:
                raise ValueError("max_negative_reagents_per_category must be >= 0 or None.")
        self.random = random.Random(negative_sampling_seed)
        self.hard_negative_reagent_ids_by_category = {
            int(category_id): [int(reagent_id) for reagent_id in reagent_ids]
            for category_id, reagent_ids in (hard_negative_reagent_ids_by_category or {}).items()
        }
        self.hard_negative_ratio = float(hard_negative_ratio)
        if not 0.0 <= self.hard_negative_ratio <= 1.0:
            raise ValueError("hard_negative_ratio must be between 0.0 and 1.0.")
        self.category_reweighting_strategy = str(category_reweighting_strategy or "none").strip().lower()
        self.reagent_reweighting_strategy = str(reagent_reweighting_strategy or "none").strip().lower()
        self.category_reweighting_beta = float(category_reweighting_beta)
        self.reagent_reweighting_beta = float(reagent_reweighting_beta)
        self.reagent_reweight_with_category = bool(reagent_reweight_with_category)
        self.reweighting_max_factor = (
            None if reweighting_max_factor is None else float(reweighting_max_factor)
        )
        self.use_yield_weighting = bool(use_yield_weighting)
        self.use_low_yield_negative_loss = bool(use_low_yield_negative_loss)
        self.low_yield_threshold = float(low_yield_threshold)
        self.high_yield_threshold = float(high_yield_threshold)
        self.yield_positive_weight_max = float(yield_positive_weight_max)
        self.tokenizer_kwargs = dict(tokenizer_kwargs or {})
        self.reaction_encoder_type = str(reaction_encoder_type or "text").strip().lower()
        if self.reaction_encoder_type not in {"text", "drfp", "rxnfp"}:
            raise ValueError(
                f"Unsupported reaction_encoder_type={reaction_encoder_type!r}; "
                "expected 'text', 'drfp', or 'rxnfp'."
            )
        self.rxnfp_tokenizer = None
        if self.reaction_encoder_type == "rxnfp":
            if not rxnfp_model_path:
                raise ValueError("rxnfp_model_path is required for the RXNFP reaction encoder.")
            self.rxnfp_tokenizer = RXNFPTokenizer.from_pretrained(rxnfp_model_path)
        self.drfp_fingerprint_size = int(drfp_fingerprint_size)
        self.drfp_radius = int(drfp_radius)
        if self.drfp_fingerprint_size <= 0:
            raise ValueError("drfp_fingerprint_size must be positive.")
        if self.drfp_radius < 0:
            raise ValueError("drfp_radius must be non-negative.")
        self.reagent_encoder_type = str(reagent_encoder_type or "text").strip().lower()
        if self.reagent_encoder_type not in {"text", "morgan", "dmpnn"}:
            raise ValueError(
                f"Unsupported reagent_encoder_type={reagent_encoder_type!r}; "
                "expected 'text', 'morgan', or 'dmpnn'."
            )
        self.morgan_fingerprint_size = int(morgan_fingerprint_size)
        self.morgan_radius = int(morgan_radius)
        self.morgan_include_chirality = bool(morgan_include_chirality)
        if self.morgan_fingerprint_size <= 0:
            raise ValueError("morgan_fingerprint_size must be positive.")
        if self.morgan_radius < 0:
            raise ValueError("morgan_radius must be non-negative.")
        self.backbone_feature_maps = {
            stream: dict(features) for stream, features in (backbone_feature_maps or {}).items()
        }
        self._tokenization_cache: Dict[Tuple[object, ...], Dict[str, torch.Tensor]] = {}
        self._category_texts = self.registry.get_category_texts()
        self._cached_category_encodings = self._tokenize_cached(
            texts=self._category_texts,
            max_length=self.category_max_length,
            stream="category",
        )
        self.category_positive_weights_by_id = {
            record.category_id: 1.0 for record in self.registry.category_records
        }
        self.reagent_positive_weights_by_id: Dict[int, float] = {}
        if frequency_reference_samples:
            self._build_reweighting_tables(frequency_reference_samples)

    @staticmethod
    def _normalize_entity(entity: Mapping[str, object]) -> Optional[Dict[str, str]]:
        iupac = entity.get("iupac", "") if isinstance(entity, Mapping) else ""
        smiles = entity.get("smiles", "") if isinstance(entity, Mapping) else ""

        if isinstance(iupac, list):
            iupac = iupac[0] if iupac else ""
        if isinstance(smiles, list):
            smiles = smiles[0] if smiles else ""

        normalized = {
            "iupac": str(iupac or "").strip(),
            "smiles": str(smiles or "").strip(),
        }
        if not normalized["iupac"] and not normalized["smiles"]:
            return None
        return normalized

    def _reagent_encoder_input(self, *, iupac: str, smiles: str) -> str:
        if self.reagent_encoder_type == "morgan":
            none_category = none_category_from_name(iupac)
            if none_category is not None and not str(smiles or "").strip():
                return str(none_reagent_key(none_category))
            normalized_smiles = str(smiles or "").strip()
            if not normalized_smiles:
                raise ValueError("Molecular reagent encoding requires a non-empty SMILES value.")
            return normalized_smiles
        if self.reagent_encoder_type == "dmpnn":
            normalized_smiles = str(smiles or "").strip()
            if not normalized_smiles:
                raise ValueError("Molecular reagent encoding requires a non-empty SMILES value.")
            return normalized_smiles
        return self.registry.render_reagent_text(iupac=iupac, smiles=smiles)

    def _tokenize(self, texts: List[str], max_length: int, stream: str) -> Dict[str, torch.Tensor]:
        tokenizer_kwargs = dict(self.tokenizer_kwargs)
        tokenizer_kwargs.setdefault("padding", True)
        tokenizer_kwargs.setdefault("truncation", True)
        tokenizer_kwargs.setdefault("return_tensors", "pt")
        tokenizer_kwargs["max_length"] = max_length
        return self.stream_tokenizers[stream](texts, **tokenizer_kwargs)

    @staticmethod
    def _clone_encoding(encoding: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in encoding.items()
        }

    def _tokenize_cached(self, texts: List[str], max_length: int, stream: str) -> Dict[str, torch.Tensor]:
        if stream == "reagent" and self.reagent_encoder_type in {"morgan", "dmpnn"}:
            if self.reagent_encoder_type == "morgan":
                return {
                    "backbone_features": encode_morgan(
                        texts,
                        fingerprint_size=self.morgan_fingerprint_size,
                        radius=self.morgan_radius,
                        include_chirality=self.morgan_include_chirality,
                    )
                }
            return batch_molecule_graphs(texts)
        feature_map = self.backbone_feature_maps.get(stream)
        if feature_map is not None:
            missing = [text for text in texts if text not in feature_map]
            if missing:
                raise KeyError(f"Frozen feature cache misses {len(missing)} {stream} texts.")
            return {"backbone_features": torch.stack([feature_map[text] for text in texts])}
        cache_key = (stream, int(max_length), tuple(texts))
        cached = self._tokenization_cache.get(cache_key)
        if cached is None:
            cached = self._tokenize(texts=texts, max_length=max_length, stream=stream)
            self._tokenization_cache[cache_key] = self._clone_encoding(cached)
        return self._clone_encoding(cached)

    def _tokenize_or_dummy(self, texts: List[str], max_length: int, stream: str) -> Tuple[Dict[str, torch.Tensor], bool]:
        if texts:
            return self._tokenize_cached(texts=texts, max_length=max_length, stream=stream), False
        # Dummy encodings are never consumed; avoid requiring an empty cache entry.
        if stream in self.backbone_feature_maps:
            first = next(iter(self.backbone_feature_maps[stream].values()))
            return {"backbone_features": first.new_zeros((1, first.shape[-1]))}, True
        if stream == "reagent" and self.reagent_encoder_type in {"morgan", "dmpnn"}:
            if self.reagent_encoder_type == "dmpnn":
                return batch_molecule_graphs(["[He]"]), True
            return {
                "backbone_features": torch.zeros(
                    (1, self.morgan_fingerprint_size), dtype=torch.float32
                )
            }, True
        return self._tokenize_cached(texts=[""], max_length=max_length, stream=stream), True

    def _compute_class_weight(
        self,
        count: int,
        strategy: str,
        beta: float,
    ) -> float:
        if count <= 0 or strategy == "none":
            return 1.0
        if strategy == "inverse":
            return 1.0 / float(count)
        if strategy == "inverse_sqrt":
            return 1.0 / math.sqrt(float(count))
        if strategy == "effective_num":
            if not 0.0 <= beta < 1.0:
                raise ValueError("effective_num reweighting requires beta in [0.0, 1.0).")
            effective_num = 1.0 - math.pow(beta, float(count))
            if effective_num <= 0.0:
                return 1.0
            return (1.0 - beta) / effective_num
        raise ValueError(f"Unsupported reweighting strategy: {strategy!r}.")

    def _normalize_weight_map(self, weights: Mapping[int, float]) -> Dict[int, float]:
        if not weights:
            return {}
        normalized = {int(key): float(value) for key, value in weights.items()}
        mean_weight = sum(normalized.values()) / max(len(normalized), 1)
        if mean_weight > 0.0:
            normalized = {key: value / mean_weight for key, value in normalized.items()}
        if self.reweighting_max_factor is not None:
            cap = max(float(self.reweighting_max_factor), 1.0)
            normalized = {key: min(value, cap) for key, value in normalized.items()}
        return normalized

    def _build_reweighting_tables(
        self,
        frequency_reference_samples: Sequence[Mapping[str, object]],
    ) -> None:
        category_counts: Dict[int, int] = defaultdict(int)
        reagent_counts: Dict[int, int] = defaultdict(int)

        for sample in frequency_reference_samples:
            positive_categories = sample.get("positive_categories", [])
            for category_name in positive_categories:
                category_id = self.registry.get_category_id(category_name)
                category_counts[category_id] += 1

            positive_reagents_by_category = sample.get("positive_reagents_by_category", {})
            if not isinstance(positive_reagents_by_category, Mapping):
                continue
            for reagents in positive_reagents_by_category.values():
                for reagent in reagents:
                    reagent_id = self.registry.lookup_reagent_id(reagent)
                    if reagent_id is not None:
                        reagent_counts[reagent_id] += 1

        self.category_positive_weights_by_id = self._normalize_weight_map({
            record.category_id: self._compute_class_weight(
                count=category_counts.get(record.category_id, 0),
                strategy=self.category_reweighting_strategy,
                beta=self.category_reweighting_beta,
            )
            for record in self.registry.category_records
        })
        self.reagent_positive_weights_by_id = self._normalize_weight_map({
            reagent.reagent_id: self._compute_class_weight(
                count=reagent_counts.get(reagent.reagent_id, 0),
                strategy=self.reagent_reweighting_strategy,
                beta=self.reagent_reweighting_beta,
            )
            for reagent in self.registry.reagent_records
        })

    def _sample_category_candidate_reagent_ids(
        self,
        category_id: int,
        positive_reagent_ids: Sequence[int],
    ) -> List[int]:
        candidate_reagent_ids = self.registry.get_candidate_reagent_ids(category_id)
        if not candidate_reagent_ids:
            return []

        if self.max_negative_reagents_per_category is None:
            return list(candidate_reagent_ids)

        positive_reagent_id_set = set(positive_reagent_ids)
        positive_candidate_reagent_ids = [
            reagent_id for reagent_id in candidate_reagent_ids if reagent_id in positive_reagent_id_set
        ]
        negative_candidate_reagent_ids = [
            reagent_id for reagent_id in candidate_reagent_ids if reagent_id not in positive_reagent_id_set
        ]

        max_negative = min(self.max_negative_reagents_per_category, len(negative_candidate_reagent_ids))
        if max_negative < len(negative_candidate_reagent_ids):
            num_hard_negatives = min(
                int(round(max_negative * self.hard_negative_ratio)),
                max_negative,
            )
            hard_negative_candidates = [
                reagent_id
                for reagent_id in self.hard_negative_reagent_ids_by_category.get(category_id, [])
                if reagent_id not in positive_reagent_id_set
            ]
            selected_hard_negatives = hard_negative_candidates[:num_hard_negatives]

            remaining_negative_budget = max_negative - len(selected_hard_negatives)
            remaining_negative_candidates = [
                reagent_id
                for reagent_id in negative_candidate_reagent_ids
                if reagent_id not in set(selected_hard_negatives)
            ]
            if remaining_negative_budget < len(remaining_negative_candidates):
                remaining_negative_candidates = self.random.sample(
                    remaining_negative_candidates,
                    k=remaining_negative_budget,
                )
            negative_candidate_reagent_ids = selected_hard_negatives + remaining_negative_candidates

        return positive_candidate_reagent_ids + negative_candidate_reagent_ids

    def __call__(self, batch: List[Dict[str, object]]) -> Dict[str, object]:
        reaction_texts = [str(sample.get("reaction_text", sample["reaction"])) for sample in batch]
        category_texts = self._category_texts

        batch_size = len(batch)
        num_categories = len(category_texts)
        # positive_category_mask: [batch_size, num_categories]
        positive_category_mask = torch.zeros((batch_size, num_categories), dtype=torch.bool)
        positive_category_weights = torch.zeros((batch_size, num_categories), dtype=torch.float32)

        positive_pairs: List[Tuple[int, int]] = []
        batch_positive_category_ids: List[int] = []
        yield_values: List[float] = []
        yield_mask_values: List[bool] = []
        yield_bucket_values: List[int] = []
        sample_yield_positive_weights: List[float] = []
        low_yield_condition_sample_indices: List[int] = []
        low_yield_category_condition_indices: List[int] = []
        low_yield_category_ids: List[int] = []
        low_yield_reagent_condition_indices: List[int] = []
        low_yield_reagent_category_ids: List[int] = []
        low_yield_reagent_texts: List[str] = []

        for sample_idx, sample in enumerate(batch):
            yield_value, yield_bucket = parse_and_bucket_yield(
                raw_yield=sample.get("yield_value", sample.get("yield")),
                low_yield_threshold=self.low_yield_threshold,
                high_yield_threshold=self.high_yield_threshold,
            )
            yield_values.append(0.0 if yield_value is None else float(yield_value))
            yield_mask_values.append(yield_value is not None)
            yield_bucket_values.append(int(yield_bucket))
            yield_positive_weight = (
                compute_yield_positive_weight(
                    yield_value=yield_value,
                    low_yield_threshold=self.low_yield_threshold,
                    high_yield_threshold=self.high_yield_threshold,
                    yield_positive_weight_max=self.yield_positive_weight_max,
                )
                if self.use_yield_weighting
                else 1.0
            )
            sample_yield_positive_weights.append(float(yield_positive_weight))
            is_low_yield = yield_bucket == YIELD_BUCKET_LOW

            if self.use_low_yield_negative_loss and is_low_yield:
                condition_index = len(low_yield_condition_sample_indices)
                low_yield_condition_sample_indices.append(sample_idx)
                for category_name in sample["positive_categories"]:
                    if category_name not in self.registry.category_name_to_id:
                        continue
                    category_id = self.registry.get_category_id(category_name)
                    low_yield_category_condition_indices.append(condition_index)
                    low_yield_category_ids.append(category_id)
                    for reagent in sample["positive_reagents_by_category"].get(category_name, []):
                        normalized_reagent = self._normalize_entity(reagent)
                        if normalized_reagent is None:
                            continue
                        low_yield_reagent_condition_indices.append(condition_index)
                        low_yield_reagent_category_ids.append(category_id)
                        low_yield_reagent_texts.append(
                            self._reagent_encoder_input(
                                iupac=normalized_reagent["iupac"],
                                smiles=normalized_reagent["smiles"],
                            )
                        )
            if self.use_yield_weighting and is_low_yield:
                continue

            for category_name in sample["positive_categories"]:
                category_id = self.registry.get_category_id(category_name)
                positive_category_mask[sample_idx, category_id] = True
                positive_category_weights[sample_idx, category_id] = float(
                    self.category_positive_weights_by_id.get(category_id, 1.0)
                ) * float(yield_positive_weight)
                positive_pairs.append((sample_idx, category_id))
                batch_positive_category_ids.append(category_id)

        unique_positive_category_ids = sorted(set(batch_positive_category_ids))
        positive_reagent_ids_by_category: Dict[int, set] = defaultdict(set)
        explicit_negative_condition_sample_indices: List[int] = []
        explicit_negative_category_condition_indices: List[int] = []
        explicit_negative_category_ids: List[int] = []
        explicit_negative_reagent_condition_indices: List[int] = []
        explicit_negative_reagent_category_ids: List[int] = []
        explicit_negative_reagent_texts: List[str] = []

        for sample in batch:
            _, yield_bucket = parse_and_bucket_yield(
                raw_yield=sample.get("yield_value", sample.get("yield")),
                low_yield_threshold=self.low_yield_threshold,
                high_yield_threshold=self.high_yield_threshold,
            )
            if self.use_yield_weighting and yield_bucket == YIELD_BUCKET_LOW:
                continue
            for category_name, reagents in sample["positive_reagents_by_category"].items():
                category_id = self.registry.get_category_id(category_name)
                for reagent in reagents:
                    reagent_id = self.registry.lookup_reagent_id(reagent)
                    if reagent_id is not None:
                        positive_reagent_ids_by_category[category_id].add(reagent_id)

        for sample_idx, sample in enumerate(batch):
            for negative_condition in sample.get("explicit_negative_conditions", []):
                reagents_by_category = negative_condition.get("reagents_by_category", {})
                if not isinstance(reagents_by_category, Mapping):
                    continue

                positive_categories = set(sample.get("positive_categories", []))
                positive_reagent_signatures_by_category = {
                    category_name: HierarchicalConditionDataset._reagent_signature_set(reagents)
                    for category_name, reagents in sample.get("positive_reagents_by_category", {}).items()
                }
                positive_reagent_signatures = set()
                for signatures in positive_reagent_signatures_by_category.values():
                    positive_reagent_signatures.update(signatures)
                condition_category_ids: List[int] = []
                condition_reagent_category_ids: List[int] = []
                condition_reagent_texts: List[str] = []

                for category_name, reagents in reagents_by_category.items():
                    if category_name not in self.registry.category_name_to_id:
                        continue
                    category_id = self.registry.get_category_id(category_name)
                    if category_name not in positive_categories:
                        condition_category_ids.append(category_id)

                    positive_reagent_signatures = positive_reagent_signatures_by_category.get(category_name, set())
                    for reagent in reagents:
                        normalized_reagent = self._normalize_entity(reagent)
                        if normalized_reagent is None:
                            continue
                        reagent_key = HierarchicalConditionRegistry.reagent_key(
                            iupac=normalized_reagent["iupac"],
                            smiles=normalized_reagent["smiles"],
                        )
                        if reagent_key in positive_reagent_signatures:
                            continue
                        condition_reagent_category_ids.append(category_id)
                        condition_reagent_texts.append(
                            self._reagent_encoder_input(
                                iupac=normalized_reagent["iupac"],
                                smiles=normalized_reagent["smiles"],
                            )
                        )

                if not condition_category_ids and not condition_reagent_texts:
                    continue

                condition_index = len(explicit_negative_condition_sample_indices)
                explicit_negative_condition_sample_indices.append(sample_idx)
                explicit_negative_category_condition_indices.extend(
                    [condition_index] * len(condition_category_ids)
                )
                explicit_negative_category_ids.extend(condition_category_ids)
                explicit_negative_reagent_condition_indices.extend(
                    [condition_index] * len(condition_reagent_category_ids)
                )
                explicit_negative_reagent_category_ids.extend(condition_reagent_category_ids)
                explicit_negative_reagent_texts.extend(condition_reagent_texts)

        reagent_candidate_category_indices: List[int] = []
        reagent_candidate_reagent_indices: List[int] = []
        reagent_texts: List[str] = []
        candidate_positions_by_category: Dict[int, List[int]] = defaultdict(list)

        for category_id in unique_positive_category_ids:
            sampled_reagent_ids = self._sample_category_candidate_reagent_ids(
                category_id=category_id,
                positive_reagent_ids=positive_reagent_ids_by_category.get(category_id, ()),
            )
            for reagent_id in sampled_reagent_ids:
                current_index = len(reagent_texts)
                reagent_candidate_category_indices.append(category_id)
                reagent_candidate_reagent_indices.append(reagent_id)
                reagent_record = self.registry.get_reagent_record(reagent_id)
                reagent_texts.append(
                    self._reagent_encoder_input(
                        iupac=reagent_record.iupac,
                        smiles=reagent_record.smiles,
                    )
                )
                candidate_positions_by_category[category_id].append(current_index)

        positive_pair_sample_indices = torch.tensor(
            [sample_idx for sample_idx, _ in positive_pairs],
            dtype=torch.long,
        )
        positive_pair_category_indices = torch.tensor(
            [category_id for _, category_id in positive_pairs],
            dtype=torch.long,
        )

        reagent_encodings, reagent_is_dummy = self._tokenize_or_dummy(
            texts=reagent_texts,
            max_length=self.reagent_max_length,
            stream="reagent",
        )
        if reagent_is_dummy:
            reagent_candidate_category_indices_tensor = torch.tensor([-1], dtype=torch.long)
            reagent_candidate_reagent_indices_tensor = torch.tensor([-1], dtype=torch.long)
            positive_reagent_mask = torch.zeros((len(positive_pairs), 1), dtype=torch.bool)
            positive_reagent_weights = torch.zeros((len(positive_pairs), 1), dtype=torch.float32)
        else:
            reagent_candidate_category_indices_tensor = torch.tensor(
                reagent_candidate_category_indices,
                dtype=torch.long,
            )
            reagent_candidate_reagent_indices_tensor = torch.tensor(
                reagent_candidate_reagent_indices,
                dtype=torch.long,
            )
            # positive_reagent_mask: [num_positive_pairs, num_batch_candidate_reagents]
            positive_reagent_mask = torch.zeros(
                (len(positive_pairs), len(reagent_texts)),
                dtype=torch.bool,
            )
            positive_reagent_weights = torch.zeros(
                (len(positive_pairs), len(reagent_texts)),
                dtype=torch.float32,
            )

            for pair_idx, (sample_idx, category_id) in enumerate(positive_pairs):
                category_name = self.registry.get_category_record(category_id).name
                category_class_weight = float(
                    self.category_positive_weights_by_id.get(category_id, 1.0)
                )
                yield_positive_weight = float(sample_yield_positive_weights[sample_idx])
                positive_reagent_ids = {
                    reagent_id
                    for reagent_id in (
                        self.registry.lookup_reagent_id(reagent)
                        for reagent in batch[sample_idx]["positive_reagents_by_category"].get(category_name, [])
                    )
                    if reagent_id is not None
                }

                for candidate_position in candidate_positions_by_category.get(category_id, []):
                    candidate_reagent_id = reagent_candidate_reagent_indices[candidate_position]
                    if candidate_reagent_id in positive_reagent_ids:
                        positive_reagent_mask[pair_idx, candidate_position] = True
                        reagent_weight = float(
                            self.reagent_positive_weights_by_id.get(candidate_reagent_id, 1.0)
                        )
                        reagent_weight *= yield_positive_weight
                        if self.reagent_reweight_with_category:
                            reagent_weight *= category_class_weight
                        positive_reagent_weights[pair_idx, candidate_position] = reagent_weight

        if self.reaction_encoder_type == "drfp":
            reaction_encodings = {
                "backbone_features": encode_drfp(
                    reaction_texts,
                    fingerprint_size=self.drfp_fingerprint_size,
                    radius=self.drfp_radius,
                )
            }
        elif self.reaction_encoder_type == "rxnfp":
            reaction_encodings = self.rxnfp_tokenizer(
                reaction_texts,
                max_length=self.reaction_max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
        else:
            reaction_encodings = self._tokenize_cached(
                reaction_texts, max_length=self.reaction_max_length, stream="reaction"
            )
        outputs = {
            "reactions": reaction_encodings,
            "categories": self._clone_encoding(self._cached_category_encodings),
            "reagents": reagent_encodings,
            "yield_values": torch.tensor(yield_values, dtype=torch.float32),
            "yield_mask": torch.tensor(yield_mask_values, dtype=torch.bool),
            "yield_buckets": torch.tensor(yield_bucket_values, dtype=torch.long),
            "yield_positive_weights": torch.tensor(sample_yield_positive_weights, dtype=torch.float32),
            "positive_category_mask": positive_category_mask,
            "positive_category_weights": positive_category_weights,
            "positive_pair_sample_indices": positive_pair_sample_indices,
            "positive_pair_category_indices": positive_pair_category_indices,
            "reagent_candidate_category_indices": reagent_candidate_category_indices_tensor,
            "reagent_candidate_reagent_indices": reagent_candidate_reagent_indices_tensor,
            "positive_reagent_mask": positive_reagent_mask,
            "positive_reagent_weights": positive_reagent_weights,
        }

        explicit_negative_reagent_encodings, explicit_negative_reagent_is_dummy = self._tokenize_or_dummy(
            texts=explicit_negative_reagent_texts,
            max_length=self.reagent_max_length,
            stream="reagent",
        )
        outputs["explicit_negative_reagents"] = explicit_negative_reagent_encodings
        outputs["explicit_negative_condition_sample_indices"] = torch.tensor(
            explicit_negative_condition_sample_indices,
            dtype=torch.long,
        )
        outputs["explicit_negative_category_condition_indices"] = torch.tensor(
            explicit_negative_category_condition_indices,
            dtype=torch.long,
        )
        outputs["explicit_negative_category_ids"] = torch.tensor(
            explicit_negative_category_ids,
            dtype=torch.long,
        )
        outputs["explicit_negative_reagent_condition_indices"] = torch.tensor(
            explicit_negative_reagent_condition_indices,
            dtype=torch.long,
        )
        outputs["explicit_negative_reagent_category_ids"] = torch.tensor(
            explicit_negative_reagent_category_ids,
            dtype=torch.long,
        )
        if explicit_negative_reagent_is_dummy:
            outputs["explicit_negative_reagent_condition_indices"] = torch.tensor([-1], dtype=torch.long)
            outputs["explicit_negative_reagent_category_ids"] = torch.tensor([-1], dtype=torch.long)
        else:
            outputs["explicit_negative_reagent_condition_indices"] = torch.tensor(
                explicit_negative_reagent_condition_indices,
                dtype=torch.long,
            )
            outputs["explicit_negative_reagent_category_ids"] = torch.tensor(
                explicit_negative_reagent_category_ids,
                dtype=torch.long,
            )

        low_yield_reagent_encodings, low_yield_reagent_is_dummy = self._tokenize_or_dummy(
            texts=low_yield_reagent_texts,
            max_length=self.reagent_max_length,
            stream="reagent",
        )
        outputs["low_yield_condition_reagents"] = low_yield_reagent_encodings
        outputs["low_yield_condition_sample_indices"] = torch.tensor(
            low_yield_condition_sample_indices,
            dtype=torch.long,
        )
        outputs["low_yield_category_condition_indices"] = torch.tensor(
            low_yield_category_condition_indices,
            dtype=torch.long,
        )
        outputs["low_yield_category_ids"] = torch.tensor(low_yield_category_ids, dtype=torch.long)
        if low_yield_reagent_is_dummy:
            outputs["low_yield_reagent_condition_indices"] = torch.tensor([-1], dtype=torch.long)
            outputs["low_yield_reagent_category_ids"] = torch.tensor([-1], dtype=torch.long)
        else:
            outputs["low_yield_reagent_condition_indices"] = torch.tensor(
                low_yield_reagent_condition_indices,
                dtype=torch.long,
            )
            outputs["low_yield_reagent_category_ids"] = torch.tensor(
                low_yield_reagent_category_ids,
                dtype=torch.long,
            )

        return outputs
