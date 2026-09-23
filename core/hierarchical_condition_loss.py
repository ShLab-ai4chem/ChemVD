from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _prepare_contrastive_inputs(
    scores: torch.Tensor,
    positive_mask: torch.Tensor,
    candidate_mask: Optional[torch.Tensor] = None,
    positive_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if scores.ndim != 2:
        raise ValueError(f"scores must be a 2D tensor, got shape={tuple(scores.shape)}")

    if positive_mask.shape != scores.shape:
        raise ValueError(
            "positive_mask must have the same shape as scores, "
            f"got positive_mask={tuple(positive_mask.shape)} and scores={tuple(scores.shape)}"
        )

    if candidate_mask is None:
        candidate_mask = torch.ones_like(positive_mask, dtype=torch.bool, device=scores.device)
    else:
        if candidate_mask.shape != scores.shape:
            raise ValueError(
                "candidate_mask must have the same shape as scores, "
                f"got candidate_mask={tuple(candidate_mask.shape)} and scores={tuple(scores.shape)}"
            )
        candidate_mask = candidate_mask.to(device=scores.device, dtype=torch.bool)

    if positive_weights is not None:
        if positive_weights.shape != scores.shape:
            raise ValueError(
                "positive_weights must have the same shape as scores, "
                f"got positive_weights={tuple(positive_weights.shape)} and scores={tuple(scores.shape)}"
            )
        positive_weights = positive_weights.to(device=scores.device, dtype=scores.dtype)

    positive_mask = positive_mask.to(device=scores.device, dtype=torch.bool)
    effective_positive_mask = positive_mask & candidate_mask
    valid_rows = effective_positive_mask.any(dim=1)
    return scores, candidate_mask, effective_positive_mask, valid_rows, positive_weights


def multi_positive_contrastive_loss(
    scores: torch.Tensor,
    positive_mask: torch.Tensor,
    temperature: float,
    candidate_mask: Optional[torch.Tensor] = None,
    positive_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if scores.numel() == 0:
        return scores.new_zeros(())

    scores, candidate_mask, effective_positive_mask, valid_rows, positive_weights = _prepare_contrastive_inputs(
        scores=scores,
        positive_mask=positive_mask,
        candidate_mask=candidate_mask,
        positive_weights=positive_weights,
    )
    if not torch.any(valid_rows):
        return scores.new_zeros(())

    logits = scores / temperature
    min_value = torch.finfo(logits.dtype).min
    numerator_logits = logits.masked_fill(~effective_positive_mask, min_value)
    denominator_logits = logits.masked_fill(~candidate_mask, min_value)

    log_numerator = torch.logsumexp(numerator_logits[valid_rows], dim=1)
    log_denominator = torch.logsumexp(denominator_logits[valid_rows], dim=1)
    row_losses = log_denominator - log_numerator

    if positive_weights is None:
        return row_losses.mean()

    valid_positive_weights = positive_weights[valid_rows] * effective_positive_mask[valid_rows].to(dtype=scores.dtype)
    row_weights = valid_positive_weights.sum(dim=1)
    weighted_loss = (row_losses * row_weights).sum()
    normalizer = row_weights.sum().clamp_min(torch.finfo(scores.dtype).eps)
    return weighted_loss / normalizer


def positive_coverage_contrastive_loss(
    scores: torch.Tensor,
    positive_mask: torch.Tensor,
    temperature: float,
    candidate_mask: Optional[torch.Tensor] = None,
    positive_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if scores.numel() == 0:
        return scores.new_zeros(())

    scores, candidate_mask, effective_positive_mask, valid_rows, positive_weights = _prepare_contrastive_inputs(
        scores=scores,
        positive_mask=positive_mask,
        candidate_mask=candidate_mask,
        positive_weights=positive_weights,
    )
    if not torch.any(valid_rows):
        return scores.new_zeros(())

    logits = scores / temperature
    min_value = torch.finfo(logits.dtype).min
    denominator_logits = logits.masked_fill(~candidate_mask, min_value)
    log_denominator = torch.logsumexp(denominator_logits[valid_rows], dim=1, keepdim=True)

    valid_positive_mask = effective_positive_mask[valid_rows]
    per_positive_losses = log_denominator - logits[valid_rows]

    if positive_weights is None:
        return per_positive_losses.masked_select(valid_positive_mask).mean()

    valid_positive_weights = positive_weights[valid_rows] * valid_positive_mask.to(dtype=scores.dtype)
    weighted_loss = (per_positive_losses * valid_positive_weights).sum()
    normalizer = valid_positive_weights.sum().clamp_min(torch.finfo(scores.dtype).eps)
    return weighted_loss / normalizer


class MultiPositiveContrastiveLoss(nn.Module):
    def __init__(self, temperature: float):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        scores: torch.Tensor,
        positive_mask: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
        positive_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return multi_positive_contrastive_loss(
            scores=scores,
            positive_mask=positive_mask,
            temperature=self.temperature,
            candidate_mask=candidate_mask,
            positive_weights=positive_weights,
        )


class PositiveCoverageContrastiveLoss(nn.Module):
    def __init__(self, temperature: float):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        scores: torch.Tensor,
        positive_mask: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
        positive_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return positive_coverage_contrastive_loss(
            scores=scores,
            positive_mask=positive_mask,
            temperature=self.temperature,
            candidate_mask=candidate_mask,
            positive_weights=positive_weights,
        )


def pairwise_margin_ranking_loss(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    if positive_scores.shape != negative_scores.shape:
        raise ValueError(
            "positive_scores and negative_scores must have identical shapes, "
            f"got {tuple(positive_scores.shape)} and {tuple(negative_scores.shape)}"
        )
    if positive_scores.numel() == 0:
        return positive_scores.new_zeros(())
    return torch.relu(float(margin) - (positive_scores - negative_scores)).mean()


def masked_binary_presence_loss(
    scores: torch.Tensor,
    target_mask: torch.Tensor,
    supervision_mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    if scores.shape != target_mask.shape or scores.shape != supervision_mask.shape:
        raise ValueError(
            "scores, target_mask, and supervision_mask must have identical shapes, "
            f"got scores={tuple(scores.shape)}, target_mask={tuple(target_mask.shape)}, "
            f"supervision_mask={tuple(supervision_mask.shape)}"
        )
    if scores.numel() == 0:
        return scores.new_zeros(())

    supervision_mask = supervision_mask.to(device=scores.device, dtype=torch.bool)
    if not torch.any(supervision_mask):
        return scores.new_zeros(())

    target = target_mask.to(device=scores.device, dtype=scores.dtype)
    logits = scores / max(float(temperature), torch.finfo(scores.dtype).eps)
    per_item_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return per_item_loss.masked_select(supervision_mask).mean()
