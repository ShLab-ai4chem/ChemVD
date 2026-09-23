import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.utils.yield_utils import (
    YIELD_BUCKET_HIGH,
    YIELD_BUCKET_LOW,
    YIELD_BUCKET_MID,
    YIELD_BUCKET_UNKNOWN,
    bucket_yield_value,
    compute_yield_positive_weight,
    parse_yield_value,
)


def test_parse_yield_value_accepts_percent_fraction_and_spaced_percent():
    assert parse_yield_value(80) == 0.8
    assert parse_yield_value("80%") == 0.8
    assert parse_yield_value(0.8) == 0.8
    assert parse_yield_value(" 80 % ") == 0.8


def test_parse_yield_value_unknown_and_invalid_values():
    assert parse_yield_value(None) is None
    assert parse_yield_value("") is None
    assert parse_yield_value("N/A") is None
    assert parse_yield_value("not a yield") is None
    assert parse_yield_value(120) is None
    assert parse_yield_value(-1) is None


def test_yield_bucket_boundaries():
    assert bucket_yield_value(None, 0.2, 0.7) == YIELD_BUCKET_UNKNOWN
    assert bucket_yield_value(0.19, 0.2, 0.7) == YIELD_BUCKET_LOW
    assert bucket_yield_value(0.2, 0.2, 0.7) == YIELD_BUCKET_MID
    assert bucket_yield_value(0.69, 0.2, 0.7) == YIELD_BUCKET_MID
    assert bucket_yield_value(0.7, 0.2, 0.7) == YIELD_BUCKET_HIGH


def test_compute_yield_positive_weight():
    assert compute_yield_positive_weight(None, 0.2, 0.7, 2.0) == 1.0
    assert compute_yield_positive_weight(0.1, 0.2, 0.7, 2.0) == 0.0
    assert compute_yield_positive_weight(0.7, 0.2, 0.7, 2.0) == 2.0
    mid_weight = compute_yield_positive_weight(0.45, 0.2, 0.7, 2.0)
    assert 1.0 < mid_weight < 2.0
