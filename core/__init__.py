"""Hierarchical condition retriever training package.

Only the modules required by the public training entry point are exported here.
Import concrete submodules (``core.hierarchical_condition_data`` and friends)
when you need something that is not re-exported below.
"""

from .dmpnn import DirectedMessagePassingEncoder, batch_molecule_graphs
from .frozen_feature_cache import FeatureCacheKey, FrozenFeatureCache
from .hierarchical_condition_data import (
    CategoryRecord,
    HierarchicalConditionDataCollator,
    HierarchicalConditionDataset,
    HierarchicalConditionRegistry,
    ReagentRecord,
)
from .hierarchical_condition_eval import (
    build_reagent_popularity_by_category,
    build_sample_truth,
    evaluate_retriever_metrics,
)
from .hierarchical_condition_loss import (
    MultiPositiveContrastiveLoss,
    PositiveCoverageContrastiveLoss,
    masked_binary_presence_loss,
    multi_positive_contrastive_loss,
    pairwise_margin_ranking_loss,
    positive_coverage_contrastive_loss,
)
from .hierarchical_condition_retriever import (
    HierarchicalConditionRetriever,
    HierarchicalConditionRetrieverConfig,
    filter_hierarchical_condition_retriever_kwargs,
    validate_frozen_architecture,
)
from .hierarchical_condition_trainer import HierarchicalConditionTrainer
from .prompt_renderer import PromptRenderer
from .reaction_features import encode_drfp, encode_morgan
from .reagent_sentinels import (
    is_none_source_value,
    none_category_from_key,
    none_category_from_name,
    none_reagent_key,
    none_reagent_name,
    normalize_none_category,
)
from .rxnfp import RXNFPTokenizer

__all__ = [
    "CategoryRecord",
    "DirectedMessagePassingEncoder",
    "FeatureCacheKey",
    "FrozenFeatureCache",
    "HierarchicalConditionDataCollator",
    "HierarchicalConditionDataset",
    "HierarchicalConditionRegistry",
    "HierarchicalConditionRetriever",
    "HierarchicalConditionRetrieverConfig",
    "HierarchicalConditionTrainer",
    "MultiPositiveContrastiveLoss",
    "PositiveCoverageContrastiveLoss",
    "PromptRenderer",
    "RXNFPTokenizer",
    "ReagentRecord",
    "batch_molecule_graphs",
    "build_reagent_popularity_by_category",
    "build_sample_truth",
    "encode_drfp",
    "encode_morgan",
    "evaluate_retriever_metrics",
    "filter_hierarchical_condition_retriever_kwargs",
    "is_none_source_value",
    "masked_binary_presence_loss",
    "multi_positive_contrastive_loss",
    "none_category_from_key",
    "none_category_from_name",
    "none_reagent_key",
    "none_reagent_name",
    "normalize_none_category",
    "pairwise_margin_ranking_loss",
    "positive_coverage_contrastive_loss",
    "validate_frozen_architecture",
]
