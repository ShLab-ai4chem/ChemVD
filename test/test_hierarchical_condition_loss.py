import torch

from core.hierarchical_condition_loss import (
    multi_positive_contrastive_loss,
    pairwise_margin_ranking_loss,
    positive_coverage_contrastive_loss,
)


def test_multi_positive_loss_ignores_masked_candidates_and_backpropagates():
    scores = torch.tensor([[4.0, 1.0, 100.0]], requires_grad=True)
    positives = torch.tensor([[True, False, False]])
    candidates = torch.tensor([[True, True, False]])

    loss = multi_positive_contrastive_loss(scores, positives, temperature=1.0, candidate_mask=candidates)
    loss.backward()

    assert loss.item() > 0
    assert scores.grad is not None
    assert scores.grad[0, 2].item() == 0.0


def test_coverage_loss_penalizes_each_positive_and_margin_loss_is_zero_when_satisfied():
    scores = torch.tensor([[3.0, 2.0, 0.0]])
    positives = torch.tensor([[True, True, False]])

    coverage = positive_coverage_contrastive_loss(scores, positives, temperature=1.0)
    margin = pairwise_margin_ranking_loss(torch.tensor([1.0]), torch.tensor([0.0]), margin=0.5)

    assert torch.isfinite(coverage)
    assert coverage.item() > 0
    assert margin.item() == 0.0
