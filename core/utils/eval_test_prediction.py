"""Checkpoint loading for the hierarchical retriever used by every evaluation entry point.

Architecture fields are restored from ``model_config.json`` saved beside the
weights by :class:`core.hierarchical_condition_trainer.HierarchicalConditionTrainer`,
so a checkpoint directory is self-describing and evaluation YAML does not need
to duplicate the model structure.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Dict, Mapping, Tuple

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen2Tokenizer

from core.hierarchical_condition_retriever import (
    HierarchicalConditionRetriever,
    filter_hierarchical_condition_retriever_kwargs,
)

from .eval_test_config import resolve_tokenizer_kwargs


def extract_state_dict(checkpoint_obj):
    if isinstance(checkpoint_obj, dict):
        if "state_dict" in checkpoint_obj:
            return checkpoint_obj["state_dict"]
        if "model_state_dict" in checkpoint_obj:
            return checkpoint_obj["model_state_dict"]
    return checkpoint_obj


def strip_prefix(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in ("model.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def _load_category_tokenizer(model_path: str, model_cfg: Mapping[str, object]):
    tokenizer_load_kwargs = {"trust_remote_code": bool(model_cfg.get("trust_remote_code", False))}
    if os.path.isdir(model_path):
        tokenizer_load_kwargs["local_files_only"] = True
    if model_cfg.get("revision"):
        tokenizer_load_kwargs["revision"] = model_cfg.get("tokenizer_revision", model_cfg["revision"])
    tokenizer_source = str(model_cfg.get("tokenizer_id", model_path))
    try:
        return AutoTokenizer.from_pretrained(tokenizer_source, **tokenizer_load_kwargs)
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
            for key, value in tokenizer_load_kwargs.items()
            if key != "trust_remote_code"
        }
        return Qwen2Tokenizer.from_pretrained(tokenizer_source, **fallback_kwargs)


def load_model_and_tokenizer_for_arch(
    model_arch: str,
    model_cfg: Mapping[str, object],
    weights_path: str,
    device: torch.device,
) -> Tuple[HierarchicalConditionRetriever, object, Dict[str, object]]:
    if model_arch != "hierarchical":
        raise ValueError(
            f"Unsupported model_arch={model_arch!r}; this release evaluates the "
            "hierarchical retriever only."
        )
    tokenizer_kwargs = resolve_tokenizer_kwargs(model_cfg)
    model_path = str(model_cfg["model_path"])
    tokenizer = _load_category_tokenizer(model_path, model_cfg)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define either a pad token or an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token

    stream_tokenizers = {}
    for stream in ("reaction", "category", "reagent"):
        stream_path = str(model_cfg.get(f"{stream}_model_path") or model_path)
        if stream_path == model_path:
            stream_tokenizers[stream] = tokenizer
            continue
        stream_trust = model_cfg.get(f"{stream}_trust_remote_code")
        stream_load_kwargs = {
            "trust_remote_code": bool(
                model_cfg.get("trust_remote_code", False)
                if stream_trust is None else stream_trust
            )
        }
        if os.path.isdir(stream_path):
            stream_load_kwargs["local_files_only"] = True
        stream_tokenizer = AutoTokenizer.from_pretrained(stream_path, **stream_load_kwargs)
        if stream_tokenizer.pad_token_id is None:
            if stream_tokenizer.eos_token_id is None:
                raise ValueError(f"{stream} tokenizer must define pad or EOS token.")
            stream_tokenizer.pad_token = stream_tokenizer.eos_token
        stream_tokenizers[stream] = stream_tokenizer
    if len({id(value) for value in stream_tokenizers.values()}) > 1:
        tokenizer = stream_tokenizers

    resolved_weights_path = weights_path
    if os.path.isdir(resolved_weights_path):
        safetensors_path = os.path.join(resolved_weights_path, "trainable_weights.safetensors")
        legacy_path = os.path.join(resolved_weights_path, "projection_weights.pth")
        resolved_weights_path = safetensors_path if os.path.isfile(safetensors_path) else legacy_path
    checkpoint = (
        load_file(resolved_weights_path, device="cpu")
        if str(resolved_weights_path).endswith(".safetensors")
        else torch.load(resolved_weights_path, map_location="cpu")
    )
    state_dict = extract_state_dict(checkpoint)

    model = HierarchicalConditionRetriever(
        **filter_hierarchical_condition_retriever_kwargs(model_cfg)
    )
    cleaned_state_dict = {strip_prefix(str(key)): value for key, value in state_dict.items()}
    model.load_state_dict(cleaned_state_dict, strict=False)

    if int(model_cfg.get("lora_rank", 0)) > 0:
        for stream in ("reaction", "category", "reagent"):
            attribute = f"{stream}_encoder"
            encoder = getattr(model, attribute)
            if not hasattr(encoder, "merge_and_unload"):
                raise ValueError(f"LoRA encoder {stream} cannot be merged for inference.")
            setattr(model, attribute, encoder.merge_and_unload())
        model.reaction_backbone = model.reaction_encoder
        model.category_backbone = model.category_encoder
        model.reagent_backbone = model.reagent_encoder

    model.to(device)
    model.eval()
    return model, tokenizer, tokenizer_kwargs
