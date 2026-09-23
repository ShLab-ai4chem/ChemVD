import math
import re
from typing import Optional, Tuple


YIELD_BUCKET_UNKNOWN = 0
YIELD_BUCKET_LOW = 1
YIELD_BUCKET_MID = 2
YIELD_BUCKET_HIGH = 3


def parse_yield_value(raw_yield: object) -> Optional[float]:
    """Parse reaction yield into a normalized [0, 1] value, or None for unknown/invalid inputs."""
    if raw_yield is None:
        return None
    if isinstance(raw_yield, bool):
        return None
    if isinstance(raw_yield, (int, float)):
        value = float(raw_yield)
    else:
        text = str(raw_yield).strip()
        if not text or text.lower() in {"n/a", "na", "none", "null", "unknown", "-"}:
            return None
        text = re.sub(r"\s*%\s*$", "", text)
        try:
            value = float(text)
        except ValueError:
            return None

    if not math.isfinite(value) or value < 0.0:
        return None
    if value > 1.0:
        if value <= 100.0:
            value = value / 100.0
        else:
            return None
    return max(0.0, min(1.0, value))


def bucket_yield_value(
    yield_value: Optional[float],
    low_yield_threshold: float,
    high_yield_threshold: float,
) -> int:
    if yield_value is None:
        return YIELD_BUCKET_UNKNOWN
    if yield_value < float(low_yield_threshold):
        return YIELD_BUCKET_LOW
    if yield_value < float(high_yield_threshold):
        return YIELD_BUCKET_MID
    return YIELD_BUCKET_HIGH


def compute_yield_positive_weight(
    yield_value: Optional[float],
    low_yield_threshold: float,
    high_yield_threshold: float,
    yield_positive_weight_max: float,
) -> float:
    if yield_value is None:
        return 1.0
    max_weight = max(float(yield_positive_weight_max), 1.0)
    low = float(low_yield_threshold)
    high = float(high_yield_threshold)
    if yield_value < low:
        return 0.0
    if high <= low:
        return max_weight
    interpolated = 1.0 + ((yield_value - low) / (high - low)) * (max_weight - 1.0)
    return max(1.0, min(max_weight, interpolated))


def parse_and_bucket_yield(
    raw_yield: object,
    low_yield_threshold: float,
    high_yield_threshold: float,
) -> Tuple[Optional[float], int]:
    yield_value = parse_yield_value(raw_yield)
    return yield_value, bucket_yield_value(
        yield_value=yield_value,
        low_yield_threshold=low_yield_threshold,
        high_yield_threshold=high_yield_threshold,
    )
