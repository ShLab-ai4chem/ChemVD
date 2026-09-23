"""Configuration and device helpers shared by the evaluation entry points."""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
import yaml

DEFAULT_MODEL_ARCH = "hierarchical"


def load_yaml(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def choose_device(device_name: Optional[str]) -> torch.device:
    if device_name:
        return torch.device(device_name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_model_arch(test_config: Mapping[str, object], override_arch: Optional[str]) -> str:
    if override_arch:
        model_arch = str(override_arch)
    else:
        model_section = dict(test_config.get("model") or {})
        model_arch = str(model_section.get("active_arch") or DEFAULT_MODEL_ARCH)
    if model_arch != DEFAULT_MODEL_ARCH:
        raise ValueError(
            f"Unsupported model_arch={model_arch!r}; this release evaluates the "
            "hierarchical retriever only."
        )
    return model_arch


def resolve_arch_model_entry(test_config: Mapping[str, object], model_arch: str) -> Dict[str, object]:
    model_section = dict(test_config.get("model") or {})
    arch_configs = dict(model_section.get("configs") or {})
    arch_entry = dict(arch_configs.get(model_arch) or {})
    if not arch_entry:
        raise ValueError(
            f"Missing model.configs.{model_arch} in eval config. "
            "Please configure the model YAML path and checkpoint path for the selected architecture."
        )
    return arch_entry


def resolve_model_config_path(
    test_config: Mapping[str, object], model_arch: str, override_path: Optional[str]
) -> str:
    if override_path:
        return override_path
    arch_entry = resolve_arch_model_entry(test_config=test_config, model_arch=model_arch)
    for key in ("model_config_path", "config_path"):
        if arch_entry.get(key):
            return str(arch_entry[key])
    raise ValueError(f"Missing model_config_path for model.configs.{model_arch}.")


def resolve_arch_eval_cfg(test_config: Mapping[str, object], model_arch: str) -> Dict[str, object]:
    eval_cfg = dict(test_config.get("eval") or {})
    arch_entry = resolve_arch_model_entry(test_config=test_config, model_arch=model_arch)
    for key in ("weights_path", "proj_ckpt_path", "output_path", "device"):
        if arch_entry.get(key) is not None:
            eval_cfg[key] = arch_entry[key]
    return eval_cfg


def resolve_weights_path(eval_cfg: Mapping[str, object]) -> str:
    for key in ("weights_path", "proj_ckpt_path"):
        if eval_cfg.get(key):
            return str(eval_cfg[key])
    raise ValueError("Missing weights path in eval config. Set 'weights_path' or pass --weights-path.")


def resolve_tokenizer_kwargs(model_cfg: Mapping[str, object]) -> Dict[str, object]:
    return dict(model_cfg.get("tokenizer_kwargs") or model_cfg.get("tokenizer") or {})
