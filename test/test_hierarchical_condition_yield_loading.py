import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.hierarchical_condition_data import (  # noqa: E402
    HierarchicalConditionDataCollator,
    HierarchicalConditionDataset,
)
from core.utils.yield_utils import (  # noqa: E402
    YIELD_BUCKET_HIGH,
    YIELD_BUCKET_LOW,
    YIELD_BUCKET_MID,
    YIELD_BUCKET_UNKNOWN,
)


class ToyTokenizer:
    def __call__(self, texts, padding=True, truncation=True, return_tensors="pt", max_length=16):
        del padding, truncation, return_tensors
        width = min(int(max_length), max((len(str(text)) for text in texts), default=1), 8)
        input_ids = torch.zeros((len(texts), width), dtype=torch.long)
        attention_mask = torch.zeros((len(texts), width), dtype=torch.long)
        for row, text in enumerate(texts):
            encoded = [ord(char) % 101 for char in str(text)[:width]]
            if encoded:
                input_ids[row, : len(encoded)] = torch.tensor(encoded, dtype=torch.long)
                attention_mask[row, : len(encoded)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _write_yield_probe_samples(data_path: Path) -> None:
    raw_samples = [
        ("low", "10%", "low-base", "C[NH2]"),
        ("mid", "45%", "mid-base", "CC[NH2]"),
        ("high", "75%", "high-base", "CCC[NH2]"),
        ("missing", None, "missing-yield-base", "CCCC[NH2]"),
        ("invalid", "N/A", "invalid-yield-base", "CCCCC[NH2]"),
    ]
    with data_path.open("w", encoding="utf-8") as handle:
        for original_index, raw_yield, iupac, smiles in raw_samples:
            sample = {
                "original_index": original_index,
                "reaction": "CCBr.B(O)O>>CCB",
                "positive_reagents_by_category": {
                    "base": [{"iupac": iupac, "smiles": smiles}],
                },
            }
            if raw_yield is not None:
                sample["yield"] = raw_yield
            handle.write(json.dumps(sample) + "\n")


def _bucket_name(bucket: int) -> str:
    return {
        YIELD_BUCKET_UNKNOWN: "unknown",
        YIELD_BUCKET_LOW: "low",
        YIELD_BUCKET_MID: "mid",
        YIELD_BUCKET_HIGH: "high",
    }[int(bucket)]


@pytest.mark.parametrize("use_low_yield_negative_loss", [True])
def test_dataset_loading_extracts_yield_and_collator_builds_expected_stage7_pattern(
    tmp_path,
    monkeypatch,
    use_low_yield_negative_loss,
):
    monkeypatch.setattr(
        HierarchicalConditionDataset,
        "_normalize_smiles",
        staticmethod(lambda smiles: str(smiles or "").strip()),
    )
    data_path = tmp_path / "yield_probe.jsonl"
    _write_yield_probe_samples(data_path)

    dataset = HierarchicalConditionDataset(
        str(data_path),
        low_yield_threshold=0.2,
        high_yield_threshold=0.7,
    )
    collator = HierarchicalConditionDataCollator(
        tokenizer=ToyTokenizer(),
        registry=dataset.registry,
        reaction_max_length=16,
        category_max_length=16,
        reagent_max_length=16,
        use_yield_weighting=True,
        use_low_yield_negative_loss=use_low_yield_negative_loss,
        low_yield_threshold=0.2,
        high_yield_threshold=0.7,
        yield_positive_weight_max=2.0,
        reagent_reweight_with_category=False,
    )
    batch = collator([dataset[idx] for idx in range(len(dataset))])

    bucket_distribution = Counter(_bucket_name(sample["yield_bucket"]) for sample in dataset.data)
    sample_rows = [
        {
            "idx": sample["original_index"],
            "raw_yield": sample.get("yield"),
            "yield_value": sample["yield_value"],
            "bucket": _bucket_name(sample["yield_bucket"]),
        }
        for sample in dataset.data
    ]
    print("\n[yield-loading probe] dataset_summary=", dataset.get_summary())
    print("[yield-loading probe] bucket_distribution=", dict(bucket_distribution))
    print("[yield-loading probe] sample_rows=", sample_rows)
    print("[yield-loading probe] batch_yield_values=", batch["yield_values"].tolist())
    print("[yield-loading probe] batch_yield_mask=", batch["yield_mask"].tolist())
    print("[yield-loading probe] batch_yield_buckets=", [_bucket_name(v) for v in batch["yield_buckets"].tolist()])
    print("[yield-loading probe] batch_positive_weights=", batch["yield_positive_weights"].tolist())
    print("[yield-loading probe] positive_pair_sample_indices=", batch["positive_pair_sample_indices"].tolist())
    print("[yield-loading probe] low_yield_condition_sample_indices=", batch["low_yield_condition_sample_indices"].tolist())

    assert len(dataset) == 5
    assert dataset.get_summary()["invalid_yield_values"] == 1
    assert [sample["yield_value"] for sample in dataset.data] == [0.1, 0.45, 0.75, None, None]
    assert [sample["yield_bucket"] for sample in dataset.data] == [
        YIELD_BUCKET_LOW,
        YIELD_BUCKET_MID,
        YIELD_BUCKET_HIGH,
        YIELD_BUCKET_UNKNOWN,
        YIELD_BUCKET_UNKNOWN,
    ]
    assert bucket_distribution == {"low": 1, "mid": 1, "high": 1, "unknown": 2}

    assert batch["yield_values"].tolist() == pytest.approx([0.1, 0.45, 0.75, 0.0, 0.0])
    assert batch["yield_mask"].tolist() == [True, True, True, False, False]
    assert batch["yield_positive_weights"].tolist() == pytest.approx([0.0, 1.5, 2.0, 1.0, 1.0])

    base_category_id = dataset.registry.get_category_id("base")
    assert batch["positive_category_mask"][:, base_category_id].tolist() == [False, True, True, True, True]
    assert batch["positive_pair_sample_indices"].tolist() == [1, 2, 3, 4]
    assert batch["positive_category_weights"][:, base_category_id].tolist() == pytest.approx(
        [0.0, 1.5, 2.0, 1.0, 1.0]
    )
    assert batch["positive_reagent_weights"].masked_select(
        batch["positive_reagent_mask"]
    ).tolist() == pytest.approx([1.5, 2.0, 1.0, 1.0])

    assert batch["low_yield_condition_sample_indices"].tolist() == [0]
    assert batch["low_yield_category_ids"].tolist() == [base_category_id]


@pytest.mark.parametrize(
    ("reagent_reweight_with_category", "expected_category_scale"),
    [(False, 1.0), (True, 3.0)],
)
def test_reagent_yield_weight_is_independent_of_category_reweighting(
    tmp_path,
    monkeypatch,
    reagent_reweight_with_category,
    expected_category_scale,
):
    monkeypatch.setattr(
        HierarchicalConditionDataset,
        "_normalize_smiles",
        staticmethod(lambda smiles: str(smiles or "").strip()),
    )
    data_path = tmp_path / "yield_probe.jsonl"
    _write_yield_probe_samples(data_path)
    dataset = HierarchicalConditionDataset(
        str(data_path),
        low_yield_threshold=0.2,
        high_yield_threshold=0.7,
    )
    collator = HierarchicalConditionDataCollator(
        tokenizer=ToyTokenizer(),
        registry=dataset.registry,
        reaction_max_length=16,
        category_max_length=16,
        reagent_max_length=16,
        reagent_reweight_with_category=reagent_reweight_with_category,
        use_yield_weighting=True,
        low_yield_threshold=0.2,
        high_yield_threshold=0.7,
        yield_positive_weight_max=2.0,
    )

    base_category_id = dataset.registry.get_category_id("base")
    collator.category_positive_weights_by_id[base_category_id] = 3.0
    collator.reagent_positive_weights_by_id = {
        record.reagent_id: 4.0 for record in dataset.registry.reagent_records
    }

    batch = collator([dataset[idx] for idx in range(len(dataset))])
    positive_reagent_weights = batch["positive_reagent_weights"].masked_select(
        batch["positive_reagent_mask"]
    )
    expected_yield_weights = torch.tensor([1.5, 2.0, 1.0, 1.0])
    expected_weights = expected_yield_weights * 4.0 * expected_category_scale

    assert positive_reagent_weights.tolist() == pytest.approx(expected_weights.tolist())
