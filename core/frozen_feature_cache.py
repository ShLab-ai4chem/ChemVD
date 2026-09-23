"""Content-addressed cache for frozen backbone outputs (never projected embeddings)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import torch
from safetensors.torch import load_file, save_file

from .experiment_runtime import replace_file, stable_hash


@dataclass(frozen=True)
class FeatureCacheKey:
    model_id: str
    model_revision: str
    tokenizer_id: str
    tokenizer_revision: str
    stream: str
    prompt_version: str
    pooling: str
    max_length: int
    dataset_hash: str
    dtype: str

    def digest(self) -> str:
        if self.stream not in {"reaction", "category", "reagent"}:
            raise ValueError("stream must be reaction, category, or reagent.")
        return stable_hash(asdict(self))


class FrozenFeatureCache:
    def __init__(self, root: str):
        self.root = Path(root).resolve()

    def entry_dir(self, key: FeatureCacheKey) -> Path:
        return self.root / key.digest()

    def contains(self, key: FeatureCacheKey) -> bool:
        entry = self.entry_dir(key)
        return (entry / "metadata.json").is_file() and (entry / "features.safetensors").is_file()

    def load(self, key: FeatureCacheKey) -> Mapping[str, torch.Tensor]:
        entry = self.entry_dir(key)
        with (entry / "metadata.json").open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata.get("key") != asdict(key) or metadata.get("kind") != "frozen_backbone_output":
            raise ValueError("Feature cache metadata does not match the requested key.")
        return load_file(str(entry / "features.safetensors"), device="cpu")

    def store(
        self,
        key: FeatureCacheKey,
        tensors: Mapping[str, torch.Tensor],
        identifiers: Optional[Sequence[str]] = None,
    ) -> Path:
        entry = self.entry_dir(key)
        entry.mkdir(parents=True, exist_ok=False)
        temporary = entry / "features.safetensors.tmp"
        save_file(
            {name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()},
            str(temporary),
        )
        replace_file(temporary, entry / "features.safetensors")
        with (entry / "metadata.json").open("x", encoding="utf-8") as handle:
            json.dump({
                "kind": "frozen_backbone_output",
                "key": asdict(key),
                "identifiers": list(identifiers) if identifiers is not None else None,
            }, handle, indent=2)
        return entry

    def load_feature_map(self, key: FeatureCacheKey) -> Mapping[str, torch.Tensor]:
        entry = self.entry_dir(key)
        with (entry / "metadata.json").open("r", encoding="utf-8") as handle:
            identifiers = json.load(handle).get("identifiers")
        features = self.load(key).get("features")
        if identifiers is None or features is None or len(identifiers) != features.shape[0]:
            raise ValueError("Cache entry does not contain aligned identifiers and features.")
        return {identifier: features[index] for index, identifier in enumerate(identifiers)}
