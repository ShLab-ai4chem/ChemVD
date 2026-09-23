import os
from copy import deepcopy

import yaml


def _deep_merge(base, overrides):
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _select_variant(config, group_name, selected):
    """Merge one named experiment/ablation variant into a loaded config."""
    group_cfg = config.pop(group_name, None)
    if not group_cfg:
        if selected:
            raise ValueError(
                f"--{group_name} was provided, but the config has no {group_name} variants"
            )
        return config

    variants = group_cfg.get("variants", {})
    selected = selected or group_cfg.get("default_variant")
    if selected not in variants:
        available = ", ".join(sorted(variants))
        raise ValueError(
            f"Unknown {group_name} variant {selected!r}; available: {available}"
        )
    config = _deep_merge(config, variants[selected])
    config["base"]["wandb_run_name"] = selected
    os.environ.setdefault("RUN_NAME", selected)
    return config


def load_config(config_path, ablation=None, experiment=None):
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    base_config_path = config.pop("base_config", None)
    if base_config_path:
        if not os.path.isabs(base_config_path):
            base_config_path = os.path.join(os.path.dirname(config_path), base_config_path)
        config = _deep_merge(load_config(base_config_path), config)

    if ablation and experiment:
        raise ValueError("--ablation and --experiment cannot be used together")
    if "ablation" in config or ablation:
        config = _select_variant(config, "ablation", ablation)
    if "experiment" in config or experiment:
        config = _select_variant(config, "experiment", experiment)
    return config
