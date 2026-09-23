"""Stable identities for condition levels that contain no reagent."""

from __future__ import annotations

from typing import Optional


NONE_REAGENT_NAMES = {
    "ligand": "No ligand",
    "base": "No base",
}
NONE_REAGENT_KEYS = {
    category: f"none::{category}" for category in NONE_REAGENT_NAMES
}
NONE_SOURCE_TOKENS = {"", "nothing", "none", "nan", "na", "n/a", "null"}


def normalize_none_category(category: object) -> Optional[str]:
    normalized = str(category or "").strip().lower().replace(" ", "_")
    return normalized if normalized in NONE_REAGENT_NAMES else None


def none_reagent_name(category: object) -> Optional[str]:
    normalized = normalize_none_category(category)
    return NONE_REAGENT_NAMES.get(normalized) if normalized is not None else None


def none_reagent_key(category: object) -> Optional[str]:
    normalized = normalize_none_category(category)
    return NONE_REAGENT_KEYS.get(normalized) if normalized is not None else None


def none_category_from_key(value: object) -> Optional[str]:
    normalized = str(value or "").strip().lower()
    for category, key in NONE_REAGENT_KEYS.items():
        if normalized == key:
            return category
    return None


def none_category_from_name(value: object) -> Optional[str]:
    normalized = str(value or "").strip().lower()
    for category, name in NONE_REAGENT_NAMES.items():
        if normalized == name.lower():
            return category
    return None


def is_none_source_value(value: object) -> bool:
    return str(value or "").strip().lower() in NONE_SOURCE_TOKENS
