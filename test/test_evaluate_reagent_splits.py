import pytest

from evaluate_reagent_splits import MetricAccumulator, query_yield_weight


def test_metric_accumulator_reports_unweighted_and_yield_weighted_metrics():
    accumulator = MetricAccumulator(topks=(1, 2))
    accumulator.update(
        ranked_ids=["a", "b", "c", "d"],
        positives=["b", "d"],
        judged_negatives=["c"],
        yield_weight=0.9,
    )
    accumulator.update(
        ranked_ids=["c", "d", "b", "a"],
        positives=["a"],
        judged_negatives=["b"],
        yield_weight=0.1,
    )

    result = accumulator.result()

    assert result["mrr"] == pytest.approx((1 / 2 + 1 / 4) / 2)
    assert result["yield_weighted_mrr"] == pytest.approx(0.9 * 0.5 + 0.1 * 0.25)
    assert result["mean_positive_rank"] == pytest.approx((2 + 4 + 4) / 3)
    assert result["yield_weighted_mean_positive_rank"] == pytest.approx(
        (0.9 * (2 + 4) + 0.1 * 4) / (0.9 * 2 + 0.1)
    )
    assert result["hit@2"] == pytest.approx(0.5)
    assert result["yield_weighted_hit@2"] == pytest.approx(0.9)
    assert result["recall@2"] == pytest.approx(0.25)
    assert result["yield_weighted_recall@2"] == pytest.approx(0.45)
    assert result["all_positives_covered@2"] == pytest.approx(0.0)
    assert result["yield_weighted_all_positives_covered@2"] == pytest.approx(0.0)
    assert result["all_positives_over_all_judged_negatives_rate"] == pytest.approx(0.0)
    assert result[
        "yield_weighted_all_positives_over_all_judged_negatives_rate"
    ] == pytest.approx(0.0)
    assert result["positive_vs_judged_negative_pair_accuracy"] == pytest.approx(1 / 3)
    assert result[
        "yield_weighted_positive_vs_judged_negative_pair_accuracy"
    ] == pytest.approx(0.9 / 1.9)


def test_zero_yield_produces_null_weighted_metrics_without_changing_original_metrics():
    accumulator = MetricAccumulator(topks=(1,))
    accumulator.update(["a", "b"], ["b"], [], yield_weight=0.0)

    result = accumulator.result()

    assert result["mrr"] == pytest.approx(0.5)
    assert result["yield_weight_sum"] == 0.0
    assert result["yield_weighted_mrr"] is None
    assert result["yield_weighted_mean_positive_rank"] is None
    assert result["yield_weighted_hit@1"] is None


@pytest.mark.parametrize("value", [None, True, float("nan"), -0.1, 1.1])
def test_query_yield_weight_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        query_yield_weight({"query_id": "q1", "yield": value})
