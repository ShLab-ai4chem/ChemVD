from dataclasses import asdict, dataclass, fields
import os
from types import SimpleNamespace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, BertModel, T5EncoderModel

from .dmpnn import DirectedMessagePassingEncoder, batch_molecule_graphs
from .hierarchical_condition_data import CategoryRecord, HierarchicalConditionRegistry, ReagentRecord
from .hierarchical_condition_loss import (
    masked_binary_presence_loss,
    multi_positive_contrastive_loss,
    pairwise_margin_ranking_loss,
    positive_coverage_contrastive_loss,
)
from .prompt_renderer import PromptRenderer
from .reaction_features import encode_drfp, encode_morgan
from .reagent_sentinels import none_category_from_name, none_reagent_key
from .rxnfp import RXNFPTokenizer


@dataclass
class HierarchicalConditionRetrieverConfig:
    model_path: str
    model_id: Optional[str] = None
    backbone_type: str = "t5"
    pooling_type: str = "mean"
    reaction_model_path: Optional[str] = None
    category_model_path: Optional[str] = None
    reagent_model_path: Optional[str] = None
    reaction_backbone_type: Optional[str] = None
    category_backbone_type: Optional[str] = None
    reagent_backbone_type: Optional[str] = None
    reaction_pooling_type: Optional[str] = None
    category_pooling_type: Optional[str] = None
    reagent_pooling_type: Optional[str] = None
    reaction_trust_remote_code: Optional[bool] = None
    category_trust_remote_code: Optional[bool] = None
    reagent_trust_remote_code: Optional[bool] = None
    embedding_dim: int = 256
    projection_hidden_dim: Optional[int] = None
    projection_hidden_layers: int = 1
    fusion_hidden_dim: Optional[int] = None
    fusion_hidden_layers: int = 1
    tau_cat: float = 0.07
    tau_reag: float = 0.07
    lambda_cat: float = 1.0
    lambda_reag: float = 1.0
    reagent_mp_infonce_weight: float = 1.0
    reagent_coverage_gamma: float = 0.0
    category_reweighting_strategy: str = "none"
    reagent_reweighting_strategy: str = "none"
    category_reweighting_beta: float = 0.999
    reagent_reweighting_beta: float = 0.9999
    reagent_reweight_with_category: bool = True
    reweighting_max_factor: Optional[float] = 10.0
    use_explicit_negative_loss: bool = False
    lambda_explicit_neg: float = 1.0
    explicit_negative_margin: float = 0.2
    use_yield_weighting: bool = False
    use_low_yield_negative_loss: bool = False
    low_yield_threshold: float = 0.2
    high_yield_threshold: float = 0.7
    yield_positive_weight_max: float = 1.0
    lambda_low_yield_neg: float = 0.2
    low_yield_score_margin: float = 0.0
    use_presence_loss: bool = False
    lambda_presence: float = 1.0
    presence_temperature: float = 1.0
    presence_reagent_weight: float = 1.0
    topk_categories: int = 5
    topk_reagents_per_category: int = 5
    category_threshold: float = 0.0
    reaction_max_length: int = 512
    category_max_length: int = 256
    reagent_max_length: int = 256
    share_encoder_weights: bool = False
    freeze_encoders: bool = True
    max_negative_reagents_per_category: int = 64
    enable_category_embedding_cache: bool = True
    revision: Optional[str] = None
    trust_remote_code: bool = False
    unfreeze_top_n_layers: int = 0
    encoder_learning_rate: Optional[float] = None
    head_learning_rate: Optional[float] = None
    lora_rank: int = 0
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_target_modules: str = "attention"
    reaction_prompt: str = "R0"
    category_prompt: str = "C_LEGACY"
    reagent_prompt: str = "G_LEGACY"
    reaction_encoder_type: str = "text"
    rxnfp_model_path: Optional[str] = None
    drfp_fingerprint_size: int = 2048
    drfp_radius: int = 3
    reagent_encoder_type: str = "text"
    morgan_fingerprint_size: int = 2048
    morgan_radius: int = 2
    morgan_include_chirality: bool = True
    dmpnn_hidden_size: int = 300
    dmpnn_depth: int = 3
    dmpnn_dropout: float = 0.0
    precomputed_backbone_hidden_size: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


def filter_hierarchical_condition_retriever_kwargs(kwargs: Mapping[str, object]) -> Dict[str, object]:
    config_field_names = {field.name for field in fields(HierarchicalConditionRetrieverConfig)}
    return {
        key: value
        for key, value in kwargs.items()
        if key in config_field_names
    }


def validate_frozen_architecture(config: Mapping[str, object]) -> None:
    forbidden_tokens = ("knn", "popularity", "rerank", "score_fusion", "gating")
    violations = sorted(
        str(key) for key in config
        if any(token in str(key).lower() for token in forbidden_tokens)
    )
    if violations:
        raise ValueError(f"Forbidden ChemVD ranking/architecture options: {violations}")
    stream_models = [config.get(name) for name in ("reaction_model_id", "category_model_id", "reagent_model_id") if config.get(name)]
    if stream_models and len(set(map(str, stream_models))) != 1:
        raise ValueError("All three streams must use the same backbone model ID.")


class _FrozenFeaturePlaceholder(nn.Module):
    def __init__(self, hidden_size: int, hidden_size_attr: str):
        super().__init__()
        self.config = SimpleNamespace(**{hidden_size_attr: hidden_size})

    def forward(self, **kwargs):
        raise RuntimeError("This run requires frozen backbone_features from the configured cache.")


class HierarchicalConditionRetriever(nn.Module):
    def __init__(self, config: Optional[HierarchicalConditionRetrieverConfig] = None, **kwargs):
        super().__init__()
        self.config = config or HierarchicalConditionRetrieverConfig(**kwargs)
        if str(self.config.reaction_encoder_type or "text").strip().lower() in {"drfp", "rxnfp"}:
            self.config.reaction_prompt = "R0"
        if str(self.config.reagent_encoder_type or "text").strip().lower() in {"morgan", "dmpnn"}:
            self.config.reagent_prompt = "G0"
        self._category_feature_cache: Dict[tuple, torch.Tensor] = {}
        self._backbone_feature_maps: Dict[str, Mapping[str, torch.Tensor]] = {}
        self.prompt_renderer = PromptRenderer(
            reaction_version=self.config.reaction_prompt,
            category_version=self.config.category_prompt,
            reagent_version=self.config.reagent_prompt,
        )
        self.reaction_encoder_type = str(self.config.reaction_encoder_type or "text").strip().lower()
        if self.reaction_encoder_type not in {"text", "drfp", "rxnfp"}:
            raise ValueError(
                f"Unsupported reaction_encoder_type={self.config.reaction_encoder_type!r}; "
                "expected 'text', 'drfp', or 'rxnfp'."
            )
        if self.reaction_encoder_type == "drfp":
            if self.config.drfp_fingerprint_size <= 0:
                raise ValueError("drfp_fingerprint_size must be positive.")
            if self.config.drfp_radius < 0:
                raise ValueError("drfp_radius must be non-negative.")
            if self.config.share_encoder_weights:
                raise ValueError("share_encoder_weights is incompatible with the DRFP reaction encoder.")
            if self.config.reaction_prompt != "R0":
                raise ValueError("The DRFP reaction encoder requires reaction_prompt='R0'.")
            if self.config.unfreeze_top_n_layers > 0 or self.config.lora_rank > 0:
                raise ValueError(
                    "DRFP currently requires unfreeze_top_n_layers=0 and lora_rank=0."
                )
        self.rxnfp_tokenizer = None
        if self.reaction_encoder_type == "rxnfp":
            if not self.config.rxnfp_model_path:
                raise ValueError("rxnfp_model_path is required for the RXNFP reaction encoder.")
            if not os.path.isdir(self.config.rxnfp_model_path):
                raise FileNotFoundError(
                    f"RXNFP model directory not found: {self.config.rxnfp_model_path}"
                )
            if self.config.share_encoder_weights:
                raise ValueError("share_encoder_weights is incompatible with the RXNFP reaction encoder.")
            if self.config.reaction_prompt != "R0":
                raise ValueError("The RXNFP reaction encoder requires reaction_prompt='R0'.")
            self.rxnfp_tokenizer = RXNFPTokenizer.from_pretrained(self.config.rxnfp_model_path)
        self.reagent_encoder_type = str(self.config.reagent_encoder_type or "text").strip().lower()
        if self.reagent_encoder_type not in {"text", "morgan", "dmpnn"}:
            raise ValueError(
                f"Unsupported reagent_encoder_type={self.config.reagent_encoder_type!r}; "
                "expected 'text', 'morgan', or 'dmpnn'."
            )
        if self.reagent_encoder_type == "morgan":
            if self.config.morgan_fingerprint_size <= 0:
                raise ValueError("morgan_fingerprint_size must be positive.")
            if self.config.morgan_radius < 0:
                raise ValueError("morgan_radius must be non-negative.")
        if self.reagent_encoder_type in {"morgan", "dmpnn"}:
            if self.config.share_encoder_weights:
                raise ValueError(
                    "share_encoder_weights is incompatible with molecular reagent encoders."
                )
            if self.config.unfreeze_top_n_layers > 0 or self.config.lora_rank > 0:
                raise ValueError(
                    "Molecular reagent encoders require unfreeze_top_n_layers=0 and lora_rank=0."
                )
        if self.reagent_encoder_type == "dmpnn":
            if self.config.dmpnn_hidden_size <= 0:
                raise ValueError("dmpnn_hidden_size must be positive.")
            if self.config.dmpnn_depth <= 0:
                raise ValueError("dmpnn_depth must be positive.")
            if not 0.0 <= self.config.dmpnn_dropout < 1.0:
                raise ValueError("dmpnn_dropout must be in [0.0, 1.0).")

        if self.config.share_encoder_weights and (
            not self.config.freeze_encoders
            or self.config.unfreeze_top_n_layers > 0
            or self.config.lora_rank > 0
        ):
            raise ValueError("share_encoder_weights is only valid while all encoders are frozen.")

        def text_encoder_spec(stream: str):
            model_path = getattr(self.config, f"{stream}_model_path") or self.config.model_path
            backbone_type = (
                getattr(self.config, f"{stream}_backbone_type") or self.config.backbone_type
            ).lower()
            trust_override = getattr(self.config, f"{stream}_trust_remote_code")
            trust_remote_code = self.config.trust_remote_code if trust_override is None else trust_override
            if backbone_type == "t5":
                encoder_cls, kwargs, hidden_attr = T5EncoderModel, {}, "d_model"
            elif backbone_type == "llm":
                encoder_cls, kwargs, hidden_attr = AutoModel, {
                    "trust_remote_code": trust_remote_code,
                    "torch_dtype": torch.bfloat16,
                }, "hidden_size"
            else:
                raise ValueError(f"Unsupported {stream}_backbone_type={backbone_type!r}.")
            if os.path.isdir(model_path):
                kwargs["local_files_only"] = True
            if self.config.revision:
                kwargs["revision"] = self.config.revision
            return model_path, encoder_cls, kwargs, hidden_attr

        reaction_spec = text_encoder_spec("reaction")
        category_spec = text_encoder_spec("category")
        reagent_spec = text_encoder_spec("reagent")

        if self.config.precomputed_backbone_hidden_size is not None:
            if self.reaction_encoder_type in {"drfp", "rxnfp"} or self.reagent_encoder_type in {"morgan", "dmpnn"}:
                raise ValueError(
                    "precomputed_backbone_hidden_size cannot be combined with chemical encoders."
                )
            hidden_size = int(self.config.precomputed_backbone_hidden_size)
            self.reaction_encoder = _FrozenFeaturePlaceholder(hidden_size, reaction_spec[3])
            self.category_encoder = _FrozenFeaturePlaceholder(hidden_size, category_spec[3])
            self.reagent_encoder = _FrozenFeaturePlaceholder(hidden_size, reagent_spec[3])
        else:
            if self.config.share_encoder_weights:
                if reaction_spec != category_spec or category_spec != reagent_spec:
                    raise ValueError("share_encoder_weights requires identical three-stream backbones.")
                shared_encoder = category_spec[1].from_pretrained(category_spec[0], **category_spec[2])
                self.reaction_encoder = shared_encoder
                self.category_encoder = shared_encoder
                self.reagent_encoder = shared_encoder
            else:
                if self.reaction_encoder_type == "drfp":
                    self.reaction_encoder = _FrozenFeaturePlaceholder(
                        int(self.config.drfp_fingerprint_size),
                        reaction_spec[3],
                    )
                elif self.reaction_encoder_type == "rxnfp":
                    self.reaction_encoder = BertModel.from_pretrained(
                        self.config.rxnfp_model_path,
                        local_files_only=True,
                    )
                else:
                    self.reaction_encoder = reaction_spec[1].from_pretrained(reaction_spec[0], **reaction_spec[2])
                self.category_encoder = category_spec[1].from_pretrained(category_spec[0], **category_spec[2])
                if self.reagent_encoder_type == "morgan":
                    self.reagent_encoder = _FrozenFeaturePlaceholder(
                        int(self.config.morgan_fingerprint_size),
                        reagent_spec[3],
                    )
                elif self.reagent_encoder_type == "dmpnn":
                    self.reagent_encoder = DirectedMessagePassingEncoder(
                        hidden_size=int(self.config.dmpnn_hidden_size),
                        depth=int(self.config.dmpnn_depth),
                        dropout=float(self.config.dmpnn_dropout),
                    )
                else:
                    self.reagent_encoder = reagent_spec[1].from_pretrained(reagent_spec[0], **reagent_spec[2])

        self.reaction_backbone = self.reaction_encoder
        self.category_backbone = self.category_encoder
        self.reagent_backbone = self.reagent_encoder

        if self.config.freeze_encoders:
            self._freeze_unique_encoders()

        if self.config.unfreeze_top_n_layers > 0:
            self._unfreeze_top_layers(self.config.unfreeze_top_n_layers)
        if self.config.lora_rank > 0:
            self._install_lora_adapters()

        reaction_hidden_size_attr = (
            "hidden_size" if self.reaction_encoder_type == "rxnfp" else reaction_spec[3]
        )
        reaction_hidden_size = self._encoder_hidden_size(
            self.reaction_encoder, reaction_hidden_size_attr
        )
        category_hidden_size = self._encoder_hidden_size(self.category_encoder, category_spec[3])
        reagent_hidden_size = self._encoder_hidden_size(self.reagent_encoder, reagent_spec[3])
        projection_hidden_dim = self.config.projection_hidden_dim or category_hidden_size
        fusion_hidden_dim = self.config.fusion_hidden_dim or self.config.embedding_dim

        self.reaction_proj = self._build_projection_head(
            input_dim=reaction_hidden_size,
            hidden_dim=projection_hidden_dim,
            output_dim=self.config.embedding_dim,
            hidden_layers=self.config.projection_hidden_layers,
        )
        self.category_proj = self._build_projection_head(
            input_dim=category_hidden_size,
            hidden_dim=projection_hidden_dim,
            output_dim=self.config.embedding_dim,
            hidden_layers=self.config.projection_hidden_layers,
        )
        self.reagent_proj = self._build_projection_head(
            input_dim=reagent_hidden_size,
            hidden_dim=projection_hidden_dim,
            output_dim=self.config.embedding_dim,
            hidden_layers=self.config.projection_hidden_layers,
        )
        self.query_fusion = self._build_projection_head(
            input_dim=self.config.embedding_dim * 3,
            hidden_dim=fusion_hidden_dim,
            output_dim=self.config.embedding_dim,
            hidden_layers=self.config.fusion_hidden_layers,
        )

    @staticmethod
    def _build_projection_head(
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        hidden_layers: int,
    ) -> nn.Sequential:
        layers: List[nn.Module] = []
        current_dim = input_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.GELU())
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))
        return nn.Sequential(*layers)

    @staticmethod
    def _encoder_hidden_size(encoder: nn.Module, hidden_size_attr: str) -> int:
        config = encoder.config
        hidden_size = getattr(config, hidden_size_attr, None)
        if hidden_size is None:
            text_config = getattr(config, "text_config", None)
            hidden_size = getattr(text_config, hidden_size_attr, None)
        if hidden_size is None:
            raise ValueError(
                f"Cannot determine {encoder.__class__.__name__} hidden size from "
                f"config.{hidden_size_attr} or config.text_config.{hidden_size_attr}."
            )
        return int(hidden_size)

    def _freeze_unique_encoders(self) -> None:
        for encoder in self._iter_unique_encoders():
            if self.reagent_encoder_type == "dmpnn" and encoder is self.reagent_encoder:
                continue
            for parameter in encoder.parameters():
                parameter.requires_grad = False
            encoder.eval()

    @staticmethod
    def _transformer_layers(encoder: nn.Module) -> Sequence[nn.Module]:
        candidates = (
            "encoder.block", "encoder.layer", "model.layers", "transformer.h", "layers"
        )
        for path in candidates:
            current = encoder
            for component in path.split("."):
                current = getattr(current, component, None)
                if current is None:
                    break
            if isinstance(current, (nn.ModuleList, list, tuple)):
                return current
        raise ValueError(
            f"Cannot locate transformer layers for {encoder.__class__.__name__}; "
            "partial unfreezing is unsupported for this backbone."
        )

    def _unfreeze_top_layers(self, count: int) -> None:
        if not self.config.freeze_encoders:
            raise ValueError("Set freeze_encoders=true when using unfreeze_top_n_layers.")
        for encoder in self._iter_unique_encoders():
            layers = self._transformer_layers(encoder)
            if count > len(layers):
                raise ValueError(f"Requested {count} layers, but backbone has only {len(layers)}.")
            for layer in layers[-count:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True

    def _lora_targets(self, encoder: nn.Module) -> List[str]:
        mode = self.config.lora_target_modules
        if mode not in {"attention", "attention_and_mlp"}:
            raise ValueError("lora_target_modules must be attention or attention_and_mlp.")
        attention_tokens = ("attn", "attention", "q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value")
        mlp_tokens = ("mlp", "ffn", "feed_forward", "gate_proj", "up_proj", "down_proj", "wi", "wo")
        suffixes = set()
        for name, module in encoder.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            lowered = name.lower()
            allowed = any(token in lowered for token in attention_tokens)
            if mode == "attention_and_mlp":
                allowed = allowed or any(token in lowered for token in mlp_tokens)
            if allowed:
                suffixes.add(name.rsplit(".", 1)[-1])
        if not suffixes:
            raise ValueError(f"No LoRA target modules found in {encoder.__class__.__name__}.")
        return sorted(suffixes)

    def _install_lora_adapters(self) -> None:
        if not self.config.freeze_encoders or self.config.unfreeze_top_n_layers:
            raise ValueError("LoRA requires frozen encoders and cannot be combined with partial unfreezing.")
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError("Install peft to use lora_rank > 0.") from exc
        for attribute in ("reaction_encoder", "category_encoder", "reagent_encoder"):
            encoder = getattr(self, attribute)
            adapter_config = LoraConfig(
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=self._lora_targets(encoder),
                bias="none",
            )
            setattr(self, attribute, get_peft_model(encoder, adapter_config))
        self.reaction_backbone = self.reaction_encoder
        self.category_backbone = self.category_encoder
        self.reagent_backbone = self.reagent_encoder

    def validate_trainable_strategy(self) -> None:
        encoder_trainable = [
            name for name, parameter in self.named_parameters()
            if parameter.requires_grad and any(
                prefix in name for prefix in ("reaction_encoder", "category_encoder", "reagent_encoder")
            )
        ]
        if self.config.lora_rank > 0:
            unexpected = [name for name in encoder_trainable if "lora_" not in name.lower()]
            if unexpected:
                raise ValueError(f"LoRA unexpectedly made base encoder parameters trainable: {unexpected[:5]}")
        elif self.config.unfreeze_top_n_layers == 0 and self.config.freeze_encoders:
            unexpected = [
                name for name in encoder_trainable
                if not (
                    self.reagent_encoder_type == "dmpnn"
                    and name.startswith("reagent_encoder.")
                )
            ]
            if unexpected:
                raise ValueError(f"Frozen strategy has trainable encoder parameters: {unexpected[:5]}")

    @staticmethod
    def assert_shared_encoder_equivalence(
        shared_model: "HierarchicalConditionRetriever",
        separate_model: "HierarchicalConditionRetriever",
        tokenized_inputs: Dict[str, torch.Tensor],
        atol: float = 1e-6,
        rtol: float = 1e-5,
    ) -> None:
        shared_model.eval()
        separate_model.eval()
        pairs = (
            (shared_model.reaction_encoder, separate_model.reaction_encoder),
            (shared_model.category_encoder, separate_model.category_encoder),
            (shared_model.reagent_encoder, separate_model.reagent_encoder),
        )
        with torch.no_grad():
            for shared_encoder, separate_encoder in pairs:
                shared = shared_encoder(**tokenized_inputs).last_hidden_state
                separate = separate_encoder(**tokenized_inputs).last_hidden_state
                if not torch.allclose(shared, separate, atol=atol, rtol=rtol):
                    raise AssertionError("Shared and separately loaded frozen encoders are not equivalent.")

    def _iter_unique_encoders(self) -> Iterable[nn.Module]:
        visited = set()
        for encoder in [self.reaction_encoder, self.category_encoder, self.reagent_encoder]:
            if id(encoder) in visited:
                continue
            visited.add(id(encoder))
            yield encoder

    @staticmethod
    def _encoder_is_trainable(encoder: nn.Module) -> bool:
        return any(parameter.requires_grad for parameter in encoder.parameters())

    def _set_frozen_encoders_eval(self) -> None:
        if not self.config.freeze_encoders:
            return
        for encoder in self._iter_unique_encoders():
            if not self._encoder_is_trainable(encoder):
                encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._set_frozen_encoders_eval()
            self._clear_category_feature_cache()
        return self

    def _clear_category_feature_cache(self) -> None:
        self._category_feature_cache.clear()

    def _pool_last_hidden_state(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        pooling_type: Optional[str] = None,
    ) -> torch.Tensor:
        pooling_type = pooling_type or self.config.pooling_type
        if pooling_type == "cls":
            return last_hidden_state[:, 0, :]

        if pooling_type == "last":
            if attention_mask is None:
                return last_hidden_state[:, -1, :]
            token_positions = torch.arange(
                attention_mask.shape[1],
                device=attention_mask.device,
            ).unsqueeze(0)
            last_token_indices = token_positions.masked_fill(
                attention_mask == 0,
                -1,
            ).max(dim=1).values
            if torch.any(last_token_indices < 0):
                raise ValueError("Last-token pooling received an empty token sequence.")
            batch_indices = torch.arange(
                last_hidden_state.shape[0],
                device=last_hidden_state.device,
            )
            return last_hidden_state[batch_indices, last_token_indices]

        if pooling_type != "mean":
            raise ValueError(f"Unsupported pooling_type={pooling_type!r}.")

        if attention_mask is None:
            attention_mask = torch.ones(
                last_hidden_state.shape[:2],
                dtype=torch.long,
                device=last_hidden_state.device,
            )

        expanded_mask = attention_mask.unsqueeze(-1).expand_as(last_hidden_state).float()
        summed_embeddings = torch.sum(last_hidden_state * expanded_mask, dim=1)
        summed_mask = expanded_mask.sum(dim=1).clamp_min(1e-9)
        return summed_embeddings / summed_mask

    def _encode_stream(
        self,
        encoder: nn.Module,
        projection: nn.Module,
        tokenized_inputs: Dict[str, torch.Tensor],
        pooling_type: Optional[str] = None,
    ) -> torch.Tensor:
        backbone_features = tokenized_inputs.get("backbone_features")
        if backbone_features is not None:
            return F.normalize(self._project_features(projection, backbone_features), dim=-1)
        if self._encoder_is_trainable(encoder):
            outputs = encoder(**tokenized_inputs)
        else:
            with torch.no_grad():
                outputs = encoder(**tokenized_inputs)
        pooled = self._pool_last_hidden_state(
            last_hidden_state=outputs.last_hidden_state,
            attention_mask=tokenized_inputs.get("attention_mask"),
            pooling_type=pooling_type,
        )
        return F.normalize(self._project_features(projection, pooled), dim=-1)

    @staticmethod
    def _project_features(projection: nn.Module, features: torch.Tensor) -> torch.Tensor:
        """Run a projection head with features cast to its parameter dtype."""
        parameter = next(projection.parameters(), None)
        if parameter is not None and features.dtype != parameter.dtype:
            features = features.to(dtype=parameter.dtype)
        return projection(features)

    @staticmethod
    def _tensor_cache_key(tensor: Optional[torch.Tensor]) -> Optional[tuple]:
        if tensor is None:
            return None
        detached = tensor.detach()
        return (
            tuple(detached.shape),
            str(detached.dtype),
            detached.cpu().contiguous().numpy().tobytes(),
        )

    def _encode_cached_category_stream(
        self,
        tokenized_inputs: Dict[str, torch.Tensor],
        pooling_type: Optional[str] = None,
    ) -> torch.Tensor:
        if tokenized_inputs.get("backbone_features") is not None:
            return self._encode_stream(self.category_encoder, self.category_proj, tokenized_inputs, pooling_type)
        cache_enabled = (
            self.config.enable_category_embedding_cache
            and not self._encoder_is_trainable(self.category_encoder)
        )
        if not cache_enabled:
            return self._encode_stream(self.category_encoder, self.category_proj, tokenized_inputs, pooling_type)

        input_ids = tokenized_inputs.get("input_ids")
        attention_mask = tokenized_inputs.get("attention_mask")
        device = input_ids.device if isinstance(input_ids, torch.Tensor) else next(self.parameters()).device
        cache_key = (
            str(device),
            self._tensor_cache_key(input_ids),
            self._tensor_cache_key(attention_mask),
        )
        cached_pooled = self._category_feature_cache.get(cache_key)
        if cached_pooled is None:
            with torch.no_grad():
                outputs = self.category_encoder(**tokenized_inputs)
            cached_pooled = self._pool_last_hidden_state(
                last_hidden_state=outputs.last_hidden_state,
                attention_mask=attention_mask,
                pooling_type=pooling_type,
            ).detach()
            self._category_feature_cache[cache_key] = cached_pooled
        return F.normalize(self._project_features(self.category_proj, cached_pooled), dim=-1)

    @staticmethod
    def _move_encoding_to_device(
        tokenized_inputs: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        return {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in tokenized_inputs.items()
        }

    def _default_max_length(self, kind: str) -> int:
        if kind == "reaction":
            return self.config.reaction_max_length
        if kind == "category":
            return self.config.category_max_length
        if kind == "reagent":
            return self.config.reagent_max_length
        raise KeyError(f"Unknown text kind: {kind}")

    def _tokenize_texts(
        self,
        texts: Sequence[str],
        tokenizer,
        max_length: int,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> Dict[str, torch.Tensor]:
        kwargs = dict(tokenizer_kwargs or {})
        kwargs.setdefault("padding", True)
        kwargs.setdefault("truncation", True)
        kwargs.setdefault("return_tensors", "pt")
        kwargs["max_length"] = max_length
        encoded = tokenizer(list(texts), **kwargs)
        if device is not None:
            encoded = self._move_encoding_to_device(encoded, device=device)
        return encoded

    def _category_to_text(self, category: Union[str, Mapping[str, str], CategoryRecord]) -> str:
        if isinstance(category, CategoryRecord):
            return category.text
        if isinstance(category, str):
            return self.prompt_renderer.render_category(name=category, inclusion="N/A", notes="N/A")
        return self.prompt_renderer.render_category(
            name=str(category.get("name", category.get("category", ""))).strip(),
            inclusion=str(category.get("inclusion", "")).strip(),
            notes=str(category.get("notes", "")).strip(),
        )

    def _reagent_to_text(self, reagent: Union[str, Mapping[str, str], ReagentRecord]) -> str:
        if isinstance(reagent, ReagentRecord) or (
            not isinstance(reagent, (str, Mapping))
            and hasattr(reagent, "iupac")
            and hasattr(reagent, "smiles")
        ):
            return self.prompt_renderer.render_reagent(
                iupac=reagent.iupac,
                smiles=reagent.smiles,
            )
        if isinstance(reagent, str):
            raise ValueError("Raw reagent strings are ambiguous; provide reagent metadata with SMILES.")
        return self.prompt_renderer.render_reagent(
            iupac=str(reagent.get("iupac", "")).strip(),
            smiles=str(reagent.get("smiles", "")).strip(),
        )

    @staticmethod
    def _reagent_to_smiles(
        reagent: Union[str, Mapping[str, str], ReagentRecord],
    ) -> str:
        if isinstance(reagent, ReagentRecord) or (
            not isinstance(reagent, (str, Mapping))
            and hasattr(reagent, "smiles")
        ):
            iupac = getattr(reagent, "iupac", "")
            smiles = reagent.smiles
        elif isinstance(reagent, str):
            iupac = ""
            smiles = reagent
        else:
            iupac = reagent.get("iupac", "")
            smiles = reagent.get("smiles", "")
        smiles = str(smiles or "").strip()
        none_category = none_category_from_name(iupac)
        if none_category is not None and not smiles:
            return str(none_reagent_key(none_category))
        if not smiles:
            raise ValueError("Molecular reagent encoding requires a non-empty SMILES value.")
        return smiles

    def _prepare_tokenized_inputs(
        self,
        inputs: Union[Sequence[str], Sequence[Mapping[str, str]], Dict[str, torch.Tensor], str],
        tokenizer,
        kind: str,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> Dict[str, torch.Tensor]:
        if isinstance(inputs, Mapping): # <------ 改为 Mapping
            if device is not None:
                return self._move_encoding_to_device(inputs, device=device)
            return inputs

        if isinstance(inputs, str):
            inputs = [inputs]

        if kind == "reagent" and self.reagent_encoder_type in {"morgan", "dmpnn"}:
            smiles = [self._reagent_to_smiles(item) for item in inputs]
            if self.reagent_encoder_type == "morgan":
                features = encode_morgan(
                    smiles,
                    fingerprint_size=self.config.morgan_fingerprint_size,
                    radius=self.config.morgan_radius,
                    include_chirality=self.config.morgan_include_chirality,
                )
                return {"backbone_features": features.to(device) if device is not None else features}
            graph_batch = batch_molecule_graphs(smiles)
            if device is not None:
                graph_batch = self._move_encoding_to_device(graph_batch, device=device)
            return graph_batch

        if kind == "reaction":
            texts = [self.prompt_renderer.render_reaction(str(item)) for item in inputs]
        elif kind == "category":
            texts = [self._category_to_text(item) for item in inputs]
        elif kind == "reagent":
            texts = [self._reagent_to_text(item) for item in inputs]
        else:
            raise KeyError(f"Unknown input kind: {kind}")

        if kind == "reaction" and self.reaction_encoder_type == "drfp":
            features = encode_drfp(
                texts,
                fingerprint_size=self.config.drfp_fingerprint_size,
                radius=self.config.drfp_radius,
            )
            return {"backbone_features": features.to(device) if device is not None else features}

        if kind == "reaction" and self.reaction_encoder_type == "rxnfp":
            return self._tokenize_texts(
                texts=texts,
                tokenizer=self.rxnfp_tokenizer,
                max_length=self._default_max_length(kind),
                device=device,
            )

        feature_map = self._backbone_feature_maps.get(kind)
        if feature_map is not None:
            missing = [text for text in texts if text not in feature_map]
            if missing:
                raise KeyError(f"Frozen feature cache misses {len(missing)} {kind} inputs.")
            features = torch.stack([feature_map[text] for text in texts])
            return {"backbone_features": features.to(device) if device is not None else features}

        if tokenizer is None:
            raise ValueError(f"Tokenizer is required when {kind} inputs are raw texts or metadata.")
        if isinstance(tokenizer, Mapping):
            try:
                tokenizer = tokenizer[kind]
            except KeyError as exc:
                raise KeyError(
                    f"Tokenizer mapping is missing the {kind!r} stream; "
                    "expected reaction, category, and reagent tokenizers."
                ) from exc

        return self._tokenize_texts(
            texts=texts,
            tokenizer=tokenizer,
            max_length=self._default_max_length(kind),
            device=device,
            tokenizer_kwargs=tokenizer_kwargs,
        )

    def set_backbone_feature_maps(
        self,
        feature_maps: Optional[Mapping[str, Mapping[str, torch.Tensor]]],
    ) -> None:
        self._backbone_feature_maps = {
            stream: dict(mapping) for stream, mapping in (feature_maps or {}).items()
        }

    def encode_reactions(
        self,
        reactions: Union[Sequence[str], Dict[str, torch.Tensor], str],
        tokenizer=None,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> torch.Tensor:
        tokenized = self._prepare_tokenized_inputs(
            inputs=reactions,
            tokenizer=tokenizer,
            kind="reaction",
            device=device,
            tokenizer_kwargs=tokenizer_kwargs,
        )
        return self._encode_stream(
            self.reaction_encoder,
            self.reaction_proj,
            tokenized,
            pooling_type=(
                "cls" if self.reaction_encoder_type == "rxnfp"
                else self.config.reaction_pooling_type or self.config.pooling_type
            ),
        )

    def encode_categories(
        self,
        categories: Union[Sequence[Union[str, Mapping[str, str], CategoryRecord]], Dict[str, torch.Tensor], str],
        tokenizer=None,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> torch.Tensor:
        tokenized = self._prepare_tokenized_inputs(
            inputs=categories,
            tokenizer=tokenizer,
            kind="category",
            device=device,
            tokenizer_kwargs=tokenizer_kwargs,
        )
        return self._encode_cached_category_stream(
            tokenized,
            pooling_type=self.config.category_pooling_type or self.config.pooling_type,
        )

    def encode_reagents(
        self,
        reagents: Union[Sequence[Union[str, Mapping[str, str], ReagentRecord]], Dict[str, torch.Tensor], str],
        tokenizer=None,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> torch.Tensor:
        tokenized = self._prepare_tokenized_inputs(
            inputs=reagents,
            tokenizer=tokenizer,
            kind="reagent",
            device=device,
            tokenizer_kwargs=tokenizer_kwargs,
        )
        return self._encode_stream(
            self.reagent_encoder,
            self.reagent_proj,
            tokenized,
            pooling_type=self.config.reagent_pooling_type or self.config.pooling_type,
        )

    def _build_category_conditioned_queries(
        self,
        reaction_embeddings: torch.Tensor,
        category_embeddings: torch.Tensor,
        positive_pair_sample_indices: torch.Tensor,
        positive_pair_category_indices: torch.Tensor,
    ) -> torch.Tensor:
        if positive_pair_sample_indices.numel() == 0 or positive_pair_category_indices.numel() == 0:
            return reaction_embeddings.new_zeros((0, self.config.embedding_dim))

        pair_reactions = reaction_embeddings[positive_pair_sample_indices]
        pair_categories = category_embeddings[positive_pair_category_indices]
        fusion_inputs = torch.cat(
            [pair_reactions, pair_categories, pair_reactions * pair_categories],
            dim=-1,
        )
        return F.normalize(self.query_fusion(fusion_inputs), dim=-1)

    @staticmethod
    def _scatter_mean(
        values: torch.Tensor,
        group_indices: torch.Tensor,
        num_groups: int,
    ) -> torch.Tensor:
        if num_groups <= 0:
            return values.new_zeros((0,))
        if values.numel() == 0 or group_indices.numel() == 0:
            return values.new_zeros((num_groups,))

        if values.ndim != 1 or group_indices.ndim != 1:
            raise ValueError("values and group_indices must be 1D tensors.")

        output = values.new_zeros((num_groups,))
        counts = values.new_zeros((num_groups,))
        output.index_add_(0, group_indices, values)
        counts.index_add_(0, group_indices, torch.ones_like(values))
        return output / counts.clamp_min(1.0)

    def _compute_positive_condition_scores(
        self,
        category_scores: torch.Tensor,
        positive_pair_sample_indices: torch.Tensor,
        positive_pair_category_indices: torch.Tensor,
        positive_reagent_mask: torch.Tensor,
        reagent_scores: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = category_scores.shape[0]
        if positive_pair_sample_indices.numel() == 0 or positive_pair_category_indices.numel() == 0:
            return category_scores.new_zeros((batch_size,))

        sample_category_scores = category_scores[positive_pair_sample_indices, positive_pair_category_indices]
        sample_category_mean = self._scatter_mean(
            values=sample_category_scores,
            group_indices=positive_pair_sample_indices,
            num_groups=batch_size,
        )

        if reagent_scores.numel() == 0 or positive_reagent_mask.numel() == 0:
            return sample_category_mean

        positive_reagent_counts = positive_reagent_mask.sum(dim=1)
        valid_positive_pairs = positive_reagent_counts > 0
        if not torch.any(valid_positive_pairs):
            return sample_category_mean

        positive_pair_reagent_scores = (
            reagent_scores.masked_fill(~positive_reagent_mask, 0.0).sum(dim=1)
            / positive_reagent_counts.clamp_min(1).to(dtype=reagent_scores.dtype)
        )
        sample_reagent_mean = self._scatter_mean(
            values=positive_pair_reagent_scores[valid_positive_pairs],
            group_indices=positive_pair_sample_indices[valid_positive_pairs],
            num_groups=batch_size,
        )
        return sample_category_mean + sample_reagent_mean

    def _compute_explicit_negative_condition_scores(
        self,
        reaction_embeddings: torch.Tensor,
        category_embeddings: torch.Tensor,
        category_scores: torch.Tensor,
        explicit_negative_reagents: Optional[Dict[str, torch.Tensor]],
        explicit_negative_condition_sample_indices: Optional[torch.Tensor],
        explicit_negative_category_condition_indices: Optional[torch.Tensor],
        explicit_negative_category_ids: Optional[torch.Tensor],
        explicit_negative_reagent_condition_indices: Optional[torch.Tensor],
        explicit_negative_reagent_category_ids: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if explicit_negative_condition_sample_indices is None or explicit_negative_condition_sample_indices.numel() == 0:
            empty_scores = category_scores.new_zeros((0,))
            return empty_scores, empty_scores, empty_scores

        num_conditions = explicit_negative_condition_sample_indices.shape[0]
        negative_condition_scores = category_scores.new_zeros((num_conditions,))
        negative_category_scores = category_scores.new_zeros((0,))
        negative_reagent_scores = category_scores.new_zeros((0,))

        if (
            explicit_negative_category_condition_indices is not None
            and explicit_negative_category_ids is not None
            and explicit_negative_category_condition_indices.numel() > 0
            and explicit_negative_category_ids.numel() > 0
        ):
            negative_pair_sample_indices = explicit_negative_condition_sample_indices[
                explicit_negative_category_condition_indices
            ]
            negative_category_scores = category_scores[negative_pair_sample_indices, explicit_negative_category_ids]
            negative_condition_scores = negative_condition_scores + self._scatter_mean(
                values=negative_category_scores,
                group_indices=explicit_negative_category_condition_indices,
                num_groups=num_conditions,
            )

        if (
            explicit_negative_reagents is None
            or explicit_negative_reagent_condition_indices is None
            or explicit_negative_reagent_category_ids is None
            or explicit_negative_reagent_condition_indices.numel() == 0
            or explicit_negative_reagent_category_ids.numel() == 0
        ):
            return negative_condition_scores, negative_category_scores, negative_reagent_scores

        valid_negative_reagent_mask = (
            (explicit_negative_reagent_condition_indices >= 0)
            & (explicit_negative_reagent_category_ids >= 0)
        )
        if not torch.any(valid_negative_reagent_mask):
            return negative_condition_scores, negative_category_scores, negative_reagent_scores

        negative_reagent_embeddings = self.encode_reagents(explicit_negative_reagents)[valid_negative_reagent_mask]
        negative_reagent_condition_indices = explicit_negative_reagent_condition_indices[valid_negative_reagent_mask]
        negative_reagent_category_ids = explicit_negative_reagent_category_ids[valid_negative_reagent_mask]
        negative_reagent_sample_indices = explicit_negative_condition_sample_indices[
            negative_reagent_condition_indices
        ]
        negative_reagent_queries = self._build_category_conditioned_queries(
            reaction_embeddings=reaction_embeddings,
            category_embeddings=category_embeddings,
            positive_pair_sample_indices=negative_reagent_sample_indices,
            positive_pair_category_indices=negative_reagent_category_ids,
        )
        negative_reagent_scores = torch.sum(negative_reagent_queries * negative_reagent_embeddings, dim=-1)
        negative_condition_reagent_mean = self._scatter_mean(
            values=negative_reagent_scores,
            group_indices=negative_reagent_condition_indices,
            num_groups=num_conditions,
        )
        return (
            negative_condition_scores + negative_condition_reagent_mean,
            negative_category_scores,
            negative_reagent_scores,
        )

    def forward(
        self,
        reactions: Dict[str, torch.Tensor],
        categories: Dict[str, torch.Tensor],
        reagents: Optional[Dict[str, torch.Tensor]] = None,
        positive_category_mask: Optional[torch.Tensor] = None,
        positive_category_weights: Optional[torch.Tensor] = None,
        positive_pair_sample_indices: Optional[torch.Tensor] = None,
        positive_pair_category_indices: Optional[torch.Tensor] = None,
        reagent_candidate_category_indices: Optional[torch.Tensor] = None,
        reagent_candidate_reagent_indices: Optional[torch.Tensor] = None,
        positive_reagent_mask: Optional[torch.Tensor] = None,
        positive_reagent_weights: Optional[torch.Tensor] = None,
        explicit_negative_reagents: Optional[Dict[str, torch.Tensor]] = None,
        explicit_negative_condition_sample_indices: Optional[torch.Tensor] = None,
        explicit_negative_category_condition_indices: Optional[torch.Tensor] = None,
        explicit_negative_category_ids: Optional[torch.Tensor] = None,
        explicit_negative_reagent_condition_indices: Optional[torch.Tensor] = None,
        explicit_negative_reagent_category_ids: Optional[torch.Tensor] = None,
        low_yield_condition_reagents: Optional[Dict[str, torch.Tensor]] = None,
        low_yield_condition_sample_indices: Optional[torch.Tensor] = None,
        low_yield_category_condition_indices: Optional[torch.Tensor] = None,
        low_yield_category_ids: Optional[torch.Tensor] = None,
        low_yield_reagent_condition_indices: Optional[torch.Tensor] = None,
        low_yield_reagent_category_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        reaction_embeddings = self.encode_reactions(reactions)
        category_embeddings = self.encode_categories(categories)

        # category_scores: [batch_size, num_categories]
        category_scores = torch.matmul(reaction_embeddings, category_embeddings.T)
        if positive_category_mask is not None:
            positive_category_mask = positive_category_mask.to(
                device=category_scores.device,
                dtype=torch.bool,
            )
            if positive_category_weights is not None:
                positive_category_weights = positive_category_weights.to(
                    device=category_scores.device,
                    dtype=category_scores.dtype,
                )
            loss_cat = multi_positive_contrastive_loss(
                scores=category_scores,
                positive_mask=positive_category_mask,
                temperature=self.config.tau_cat,
                positive_weights=positive_category_weights,
            )
        else:
            loss_cat = category_scores.new_zeros(())

        loss_reag = category_scores.new_zeros(())
        loss_reag_mp = category_scores.new_zeros(())
        loss_reag_cover = category_scores.new_zeros(())
        loss_explicit_neg = category_scores.new_zeros(())
        loss_presence = category_scores.new_zeros(())
        loss_category_presence = category_scores.new_zeros(())
        loss_reagent_presence = category_scores.new_zeros(())
        reagent_scores = category_scores.new_zeros((0, 0))
        conditioned_queries = reaction_embeddings.new_zeros((0, self.config.embedding_dim))
        reagent_embeddings = reaction_embeddings.new_zeros((0, self.config.embedding_dim))
        positive_condition_scores = category_scores.new_zeros((category_scores.shape[0],))
        explicit_negative_condition_scores = category_scores.new_zeros((0,))
        explicit_negative_category_scores = category_scores.new_zeros((0,))
        explicit_negative_reagent_scores = category_scores.new_zeros((0,))
        low_yield_condition_scores = category_scores.new_zeros((0,))
        low_yield_category_scores = category_scores.new_zeros((0,))
        low_yield_reagent_scores = category_scores.new_zeros((0,))
        loss_low_yield_neg = category_scores.new_zeros(())
        pos_vs_explicit_neg_margin_accuracy = category_scores.new_zeros(())
        avg_pos_minus_explicit_neg_margin = category_scores.new_zeros(())

        if (
            reagents is not None
            and positive_pair_sample_indices is not None
            and positive_pair_category_indices is not None
            and reagent_candidate_category_indices is not None
            and positive_reagent_mask is not None
        ):
            positive_pair_sample_indices = positive_pair_sample_indices.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
            positive_pair_category_indices = positive_pair_category_indices.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
            reagent_candidate_category_indices = reagent_candidate_category_indices.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
            positive_reagent_mask = positive_reagent_mask.to(
                device=reaction_embeddings.device,
                dtype=torch.bool,
            )
            if positive_reagent_weights is not None:
                positive_reagent_weights = positive_reagent_weights.to(
                    device=reaction_embeddings.device,
                    dtype=category_scores.dtype,
                )

            valid_candidate_mask = reagent_candidate_category_indices >= 0
            if torch.any(valid_candidate_mask) and positive_pair_sample_indices.numel() > 0:
                encoded_reagents = self.encode_reagents(reagents)
                reagent_embeddings = encoded_reagents[valid_candidate_mask]
                valid_candidate_categories = reagent_candidate_category_indices[valid_candidate_mask]
                valid_positive_reagent_mask = positive_reagent_mask[:, valid_candidate_mask]
                valid_positive_reagent_weights = None
                if positive_reagent_weights is not None:
                    valid_positive_reagent_weights = positive_reagent_weights[:, valid_candidate_mask]

                conditioned_queries = self._build_category_conditioned_queries(
                    reaction_embeddings=reaction_embeddings,
                    category_embeddings=category_embeddings,
                    positive_pair_sample_indices=positive_pair_sample_indices,
                    positive_pair_category_indices=positive_pair_category_indices,
                )

                # reagent_scores: [num_positive_pairs, num_batch_candidates]
                reagent_scores = torch.matmul(conditioned_queries, reagent_embeddings.T)
                # reagent_candidate_mask restricts each (reaction, category) query to its own category-specific candidate pool.
                reagent_candidate_mask = (
                    positive_pair_category_indices.unsqueeze(1)
                    == valid_candidate_categories.unsqueeze(0)
                )
                if self.config.reagent_mp_infonce_weight > 0.0:
                    loss_reag_mp = multi_positive_contrastive_loss(
                        scores=reagent_scores,
                        positive_mask=valid_positive_reagent_mask,
                        candidate_mask=reagent_candidate_mask,
                        temperature=self.config.tau_reag,
                        positive_weights=valid_positive_reagent_weights,
                    )
                if self.config.reagent_coverage_gamma > 0.0:
                    loss_reag_cover = positive_coverage_contrastive_loss(
                        scores=reagent_scores,
                        positive_mask=valid_positive_reagent_mask,
                        candidate_mask=reagent_candidate_mask,
                        temperature=self.config.tau_reag,
                        positive_weights=valid_positive_reagent_weights,
                    )
                loss_reag = (
                    self.config.reagent_mp_infonce_weight * loss_reag_mp
                    + self.config.reagent_coverage_gamma * loss_reag_cover
                )
                positive_condition_scores = self._compute_positive_condition_scores(
                    category_scores=category_scores,
                    positive_pair_sample_indices=positive_pair_sample_indices,
                    positive_pair_category_indices=positive_pair_category_indices,
                    positive_reagent_mask=valid_positive_reagent_mask,
                    reagent_scores=reagent_scores,
                )

        if explicit_negative_condition_sample_indices is not None:
            explicit_negative_condition_sample_indices = explicit_negative_condition_sample_indices.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
        if explicit_negative_category_condition_indices is not None:
            explicit_negative_category_condition_indices = explicit_negative_category_condition_indices.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
        if explicit_negative_category_ids is not None:
            explicit_negative_category_ids = explicit_negative_category_ids.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
        if explicit_negative_reagent_condition_indices is not None:
            explicit_negative_reagent_condition_indices = explicit_negative_reagent_condition_indices.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
        if explicit_negative_reagent_category_ids is not None:
            explicit_negative_reagent_category_ids = explicit_negative_reagent_category_ids.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
        if low_yield_condition_sample_indices is not None:
            low_yield_condition_sample_indices = low_yield_condition_sample_indices.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
        if low_yield_category_condition_indices is not None:
            low_yield_category_condition_indices = low_yield_category_condition_indices.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
        if low_yield_category_ids is not None:
            low_yield_category_ids = low_yield_category_ids.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
        if low_yield_reagent_condition_indices is not None:
            low_yield_reagent_condition_indices = low_yield_reagent_condition_indices.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )
        if low_yield_reagent_category_ids is not None:
            low_yield_reagent_category_ids = low_yield_reagent_category_ids.to(
                device=reaction_embeddings.device,
                dtype=torch.long,
            )

        if (
            explicit_negative_reagents is not None
            and explicit_negative_condition_sample_indices is not None
            and explicit_negative_condition_sample_indices.numel() > 0
        ):
            explicit_negative_reagents = self._move_encoding_to_device(
                explicit_negative_reagents,
                device=reaction_embeddings.device,
            )
            (
                explicit_negative_condition_scores,
                explicit_negative_category_scores,
                explicit_negative_reagent_scores,
            ) = self._compute_explicit_negative_condition_scores(
                reaction_embeddings=reaction_embeddings,
                category_embeddings=category_embeddings,
                category_scores=category_scores,
                explicit_negative_reagents=explicit_negative_reagents,
                explicit_negative_condition_sample_indices=explicit_negative_condition_sample_indices,
                explicit_negative_category_condition_indices=explicit_negative_category_condition_indices,
                explicit_negative_category_ids=explicit_negative_category_ids,
                explicit_negative_reagent_condition_indices=explicit_negative_reagent_condition_indices,
                explicit_negative_reagent_category_ids=explicit_negative_reagent_category_ids,
            )
            if explicit_negative_condition_scores.numel() > 0:
                aligned_positive_scores = positive_condition_scores[explicit_negative_condition_sample_indices]
                score_margins = aligned_positive_scores - explicit_negative_condition_scores
                avg_pos_minus_explicit_neg_margin = score_margins.mean()
                pos_vs_explicit_neg_margin_accuracy = (
                    score_margins > self.config.explicit_negative_margin
                ).to(dtype=category_scores.dtype).mean()
                loss_explicit_neg = pairwise_margin_ranking_loss(
                    positive_scores=aligned_positive_scores,
                    negative_scores=explicit_negative_condition_scores,
                    margin=self.config.explicit_negative_margin,
                )

        if (
            self.config.use_low_yield_negative_loss
            and low_yield_condition_reagents is not None
            and low_yield_condition_sample_indices is not None
            and low_yield_condition_sample_indices.numel() > 0
        ):
            low_yield_condition_reagents = self._move_encoding_to_device(
                low_yield_condition_reagents,
                device=reaction_embeddings.device,
            )
            (
                low_yield_condition_scores,
                low_yield_category_scores,
                low_yield_reagent_scores,
            ) = self._compute_explicit_negative_condition_scores(
                reaction_embeddings=reaction_embeddings,
                category_embeddings=category_embeddings,
                category_scores=category_scores,
                explicit_negative_reagents=low_yield_condition_reagents,
                explicit_negative_condition_sample_indices=low_yield_condition_sample_indices,
                explicit_negative_category_condition_indices=low_yield_category_condition_indices,
                explicit_negative_category_ids=low_yield_category_ids,
                explicit_negative_reagent_condition_indices=low_yield_reagent_condition_indices,
                explicit_negative_reagent_category_ids=low_yield_reagent_category_ids,
            )
            if low_yield_condition_scores.numel() > 0:
                loss_low_yield_neg = torch.relu(
                    low_yield_condition_scores - float(self.config.low_yield_score_margin)
                ).mean()

        if self.config.use_presence_loss and positive_category_mask is not None:
            category_presence_supervision_mask = positive_category_mask.clone()
            category_presence_target_mask = positive_category_mask.clone()
            explicit_negative_category_mask = torch.zeros_like(positive_category_mask)
            if (
                explicit_negative_category_condition_indices is not None
                and explicit_negative_category_ids is not None
                and explicit_negative_condition_sample_indices is not None
                and explicit_negative_category_condition_indices.numel() > 0
                and explicit_negative_category_ids.numel() > 0
            ):
                negative_category_sample_indices = explicit_negative_condition_sample_indices[
                    explicit_negative_category_condition_indices
                ]
                valid_negative_categories = (
                    (negative_category_sample_indices >= 0)
                    & (negative_category_sample_indices < category_scores.shape[0])
                    & (explicit_negative_category_ids >= 0)
                    & (explicit_negative_category_ids < category_scores.shape[1])
                )
                if torch.any(valid_negative_categories):
                    explicit_negative_category_mask[
                        negative_category_sample_indices[valid_negative_categories],
                        explicit_negative_category_ids[valid_negative_categories],
                    ] = True
            explicit_negative_category_mask = explicit_negative_category_mask & ~positive_category_mask
            category_presence_supervision_mask = (
                category_presence_supervision_mask | explicit_negative_category_mask
            )
            loss_category_presence = masked_binary_presence_loss(
                scores=category_scores,
                target_mask=category_presence_target_mask,
                supervision_mask=category_presence_supervision_mask,
                temperature=self.config.presence_temperature,
            )

            positive_reagent_scores = reagent_scores.new_zeros((0,))
            if reagent_scores.numel() > 0 and positive_reagent_mask is not None and positive_reagent_mask.numel() > 0:
                positive_reagent_scores = reagent_scores.masked_select(
                    positive_reagent_mask.to(device=reagent_scores.device, dtype=torch.bool)
                )
            if positive_reagent_scores.numel() > 0 or explicit_negative_reagent_scores.numel() > 0:
                reagent_presence_scores = torch.cat(
                    [positive_reagent_scores, explicit_negative_reagent_scores],
                    dim=0,
                )
                reagent_presence_targets = torch.cat(
                    [
                        torch.ones_like(positive_reagent_scores, dtype=torch.bool),
                        torch.zeros_like(explicit_negative_reagent_scores, dtype=torch.bool),
                    ],
                    dim=0,
                )
                reagent_presence_supervision = torch.ones_like(reagent_presence_targets, dtype=torch.bool)
                loss_reagent_presence = masked_binary_presence_loss(
                    scores=reagent_presence_scores,
                    target_mask=reagent_presence_targets,
                    supervision_mask=reagent_presence_supervision,
                    temperature=self.config.presence_temperature,
                )
            loss_presence = loss_category_presence + self.config.presence_reagent_weight * loss_reagent_presence

        loss_total = self.config.lambda_cat * loss_cat + self.config.lambda_reag * loss_reag
        if self.config.use_explicit_negative_loss:
            loss_total = loss_total + self.config.lambda_explicit_neg * loss_explicit_neg
        if self.config.use_low_yield_negative_loss:
            loss_total = loss_total + self.config.lambda_low_yield_neg * loss_low_yield_neg
        if self.config.use_presence_loss:
            loss_total = loss_total + self.config.lambda_presence * loss_presence

        return {
            "reaction_embeddings": reaction_embeddings,
            "category_embeddings": category_embeddings,
            "reagent_embeddings": reagent_embeddings,
            "conditioned_queries": conditioned_queries,
            "category_scores": category_scores,
            "reagent_scores": reagent_scores,
            "loss_cat": loss_cat,
            "loss_reag_mp": loss_reag_mp,
            "loss_reag_cover": loss_reag_cover,
            "loss_reag": loss_reag,
            "loss_explicit_neg": loss_explicit_neg,
            "loss_low_yield_neg": loss_low_yield_neg,
            "loss_presence": loss_presence,
            "loss_category_presence": loss_category_presence,
            "loss_reagent_presence": loss_reagent_presence,
            "loss_total": loss_total,
            "loss": loss_total,
            "positive_pair_sample_indices": positive_pair_sample_indices,
            "positive_pair_category_indices": positive_pair_category_indices,
            "reagent_candidate_category_indices": reagent_candidate_category_indices,
            "reagent_candidate_reagent_indices": reagent_candidate_reagent_indices,
            "positive_condition_scores": positive_condition_scores,
            "explicit_negative_condition_scores": explicit_negative_condition_scores,
            "explicit_negative_category_scores": explicit_negative_category_scores,
            "explicit_negative_reagent_scores": explicit_negative_reagent_scores,
            "explicit_negative_condition_sample_indices": explicit_negative_condition_sample_indices,
            "low_yield_condition_scores": low_yield_condition_scores,
            "low_yield_category_scores": low_yield_category_scores,
            "low_yield_reagent_scores": low_yield_reagent_scores,
            "low_yield_condition_sample_indices": low_yield_condition_sample_indices,
            "pos_vs_explicit_neg_margin_accuracy": pos_vs_explicit_neg_margin_accuracy,
            "avg_pos_minus_explicit_neg_margin": avg_pos_minus_explicit_neg_margin,
        }

    def export_config(self) -> Dict[str, object]:
        return asdict(self.config)

    def build_inference_index(
        self,
        registry: HierarchicalConditionRegistry,
        tokenizer,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        device = device or next(self.parameters()).device
        with torch.no_grad():
            category_embeddings = self.encode_categories(
                registry.category_records,
                tokenizer=tokenizer,
                device=device,
                tokenizer_kwargs=tokenizer_kwargs,
            )

            reagent_embeddings_by_category: Dict[int, torch.Tensor] = {}
            candidate_reagent_ids_by_category: Dict[int, List[int]] = {}
            for category_record in registry.category_records:
                reagent_ids = registry.get_candidate_reagent_ids(category_record.category_id)
                candidate_reagent_ids_by_category[category_record.category_id] = reagent_ids
                if reagent_ids:
                    reagent_embeddings_by_category[category_record.category_id] = self.encode_reagents(
                        [registry.get_reagent_record(reagent_id) for reagent_id in reagent_ids],
                        tokenizer=tokenizer,
                        device=device,
                        tokenizer_kwargs=tokenizer_kwargs,
                    )
                else:
                    reagent_embeddings_by_category[category_record.category_id] = torch.empty(
                        (0, self.config.embedding_dim),
                        device=device,
                        dtype=category_embeddings.dtype,
                    )

        return {
            "category_embeddings": category_embeddings,
            "reagent_embeddings_by_category": reagent_embeddings_by_category,
            "candidate_reagent_ids_by_category": candidate_reagent_ids_by_category,
        }

    @staticmethod
    def _format_category_prediction(
        record: CategoryRecord,
        score: float,
    ) -> Dict[str, object]:
        return {
            "category_id": record.category_id,
            "category": record.name,
            "score": float(score),
            "inclusion": record.inclusion,
            "notes": record.notes,
        }

    def predict_categories_topk(
        self,
        reaction: str,
        registry: HierarchicalConditionRegistry,
        tokenizer,
        topk: Optional[int] = None,
        inference_index: Optional[Dict[str, object]] = None,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> List[Dict[str, object]]:
        topk = topk or self.config.topk_categories
        device = device or next(self.parameters()).device

        with torch.no_grad():
            reaction_embedding = self.encode_reactions(
                reaction,
                tokenizer=tokenizer,
                device=device,
                tokenizer_kwargs=tokenizer_kwargs,
            )[0]
            if inference_index and "category_embeddings" in inference_index:
                category_embeddings = inference_index["category_embeddings"]
            else:
                category_embeddings = self.encode_categories(
                    registry.category_records,
                    tokenizer=tokenizer,
                    device=device,
                    tokenizer_kwargs=tokenizer_kwargs,
                )

            scores = torch.matmul(reaction_embedding, category_embeddings.T)
            topk = min(topk, scores.shape[0])
            top_scores, top_indices = torch.topk(scores, k=topk, dim=0)

        return [
            self._format_category_prediction(
                record=registry.get_category_record(category_index.item()),
                score=score.item(),
            )
            for score, category_index in zip(top_scores, top_indices)
        ]

    def predict_categories_threshold(
        self,
        reaction: str,
        registry: HierarchicalConditionRegistry,
        tokenizer,
        threshold: Optional[float] = None,
        inference_index: Optional[Dict[str, object]] = None,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> List[Dict[str, object]]:
        threshold = self.config.category_threshold if threshold is None else threshold
        device = device or next(self.parameters()).device

        with torch.no_grad():
            reaction_embedding = self.encode_reactions(
                reaction,
                tokenizer=tokenizer,
                device=device,
                tokenizer_kwargs=tokenizer_kwargs,
            )[0]
            if inference_index and "category_embeddings" in inference_index:
                category_embeddings = inference_index["category_embeddings"]
            else:
                category_embeddings = self.encode_categories(
                    registry.category_records,
                    tokenizer=tokenizer,
                    device=device,
                    tokenizer_kwargs=tokenizer_kwargs,
                )
            scores = torch.matmul(reaction_embedding, category_embeddings.T)
            sorted_scores, sorted_indices = torch.sort(scores, descending=True)

        results: List[Dict[str, object]] = []
        for score, category_index in zip(sorted_scores, sorted_indices):
            if score.item() < threshold:
                continue
            results.append(
                self._format_category_prediction(
                    record=registry.get_category_record(category_index.item()),
                    score=score.item(),
                )
            )
        return results

    def retrieve_reagents_for_category(
        self,
        reaction: str,
        category: Union[str, int, CategoryRecord],
        registry: HierarchicalConditionRegistry,
        tokenizer,
        topk: Optional[int] = None,
        reaction_embedding: Optional[torch.Tensor] = None,
        category_embedding: Optional[torch.Tensor] = None,
        inference_index: Optional[Dict[str, object]] = None,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> List[Dict[str, object]]:
        topk = topk or self.config.topk_reagents_per_category
        device = device or next(self.parameters()).device

        if isinstance(category, CategoryRecord):
            category_record = category
        else:
            category_record = registry.get_category_record(category)

        candidate_reagent_ids = registry.get_candidate_reagent_ids(category_record.category_id)
        if not candidate_reagent_ids:
            return []

        with torch.no_grad():
            if reaction_embedding is None:
                reaction_embedding = self.encode_reactions(
                    reaction,
                    tokenizer=tokenizer,
                    device=device,
                    tokenizer_kwargs=tokenizer_kwargs,
                )[0]

            if category_embedding is None:
                if inference_index and "category_embeddings" in inference_index:
                    category_embedding = inference_index["category_embeddings"][category_record.category_id]
                else:
                    category_embedding = self.encode_categories(
                        [category_record],
                        tokenizer=tokenizer,
                        device=device,
                        tokenizer_kwargs=tokenizer_kwargs,
                    )[0]

            if inference_index and "reagent_embeddings_by_category" in inference_index:
                reagent_embeddings = inference_index["reagent_embeddings_by_category"][category_record.category_id]
            else:
                reagent_embeddings = self.encode_reagents(
                    [registry.get_reagent_record(reagent_id) for reagent_id in candidate_reagent_ids],
                    tokenizer=tokenizer,
                    device=device,
                    tokenizer_kwargs=tokenizer_kwargs,
                )

            query = F.normalize(
                self.query_fusion(
                    torch.cat(
                        [
                            reaction_embedding.unsqueeze(0),
                            category_embedding.unsqueeze(0),
                            (reaction_embedding * category_embedding).unsqueeze(0),
                        ],
                        dim=-1,
                    )
                ),
                dim=-1,
            )[0]
            scores = torch.matmul(query, reagent_embeddings.T)
            topk = min(topk, scores.shape[0])
            top_scores, top_indices = torch.topk(scores, k=topk, dim=0)

        results: List[Dict[str, object]] = []
        for score, reagent_index in zip(top_scores, top_indices):
            reagent_id = candidate_reagent_ids[reagent_index.item()]
            reagent_record = registry.get_reagent_record(reagent_id)
            reagent_key = registry.reagent_key(
                iupac=reagent_record.iupac,
                smiles=reagent_record.smiles,
            )
            results.append(
                {
                    "reagent_id": reagent_record.reagent_id,
                    "key": reagent_key,
                    "iupac": reagent_record.iupac,
                    "smiles": reagent_record.smiles,
                    "encoding_type": (
                        "zero_morgan"
                        if str(reagent_key or "").startswith("none::")
                        else "molecule"
                    ),
                    "score": float(score.item()),
                }
            )
        return results

    def score_condition_set(
        self,
        reaction: str,
        condition_reagents_by_category: Mapping[str, Sequence[Mapping[str, str]]],
        registry: HierarchicalConditionRegistry,
        tokenizer,
        reaction_embedding: Optional[torch.Tensor] = None,
        category_embeddings: Optional[torch.Tensor] = None,
        inference_index: Optional[Dict[str, object]] = None,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        device = device or next(self.parameters()).device
        category_ids: List[int] = []
        flattened_reagents: List[Mapping[str, str]] = []
        reagent_category_pair_indices: List[int] = []

        for category_name, reagents in condition_reagents_by_category.items():
            if category_name not in registry.category_name_to_id:
                continue
            category_id = registry.get_category_id(category_name)
            category_pair_index = len(category_ids)
            category_ids.append(category_id)
            for reagent in reagents:
                reagent_key = HierarchicalConditionRegistry.reagent_key(
                    iupac=str(reagent.get("iupac", "")).strip(),
                    smiles=str(reagent.get("smiles", "")).strip(),
                )
                if reagent_key is None:
                    continue
                flattened_reagents.append(reagent)
                reagent_category_pair_indices.append(category_pair_index)

        if not category_ids:
            return {
                "total_score": 0.0,
                "category_score_mean": 0.0,
                "reagent_score_mean": 0.0,
                "category_ids": [],
            }

        with torch.no_grad():
            if reaction_embedding is None:
                reaction_embedding = self.encode_reactions(
                    reaction,
                    tokenizer=tokenizer,
                    device=device,
                    tokenizer_kwargs=tokenizer_kwargs,
                )[0]

            if category_embeddings is None:
                if inference_index and "category_embeddings" in inference_index:
                    category_embeddings = inference_index["category_embeddings"]
                else:
                    category_embeddings = self.encode_categories(
                        registry.category_records,
                        tokenizer=tokenizer,
                        device=device,
                        tokenizer_kwargs=tokenizer_kwargs,
                    )

            category_ids_tensor = torch.tensor(category_ids, dtype=torch.long, device=device)
            condition_sample_indices = torch.zeros_like(category_ids_tensor)
            category_scores = torch.matmul(reaction_embedding, category_embeddings.T)
            category_score_mean = category_scores[category_ids_tensor].mean()

            reagent_score_mean = category_score_mean.new_zeros(())
            if flattened_reagents:
                condition_queries = self._build_category_conditioned_queries(
                    reaction_embeddings=reaction_embedding.unsqueeze(0),
                    category_embeddings=category_embeddings,
                    positive_pair_sample_indices=condition_sample_indices,
                    positive_pair_category_indices=category_ids_tensor,
                )
                reagent_embeddings = self.encode_reagents(
                    flattened_reagents,
                    tokenizer=tokenizer,
                    device=device,
                    tokenizer_kwargs=tokenizer_kwargs,
                )
                reagent_pair_indices_tensor = torch.tensor(
                    reagent_category_pair_indices,
                    dtype=torch.long,
                    device=device,
                )
                reagent_scores = torch.sum(
                    condition_queries[reagent_pair_indices_tensor] * reagent_embeddings,
                    dim=-1,
                )
                reagent_pair_score_mean = self._scatter_mean(
                    values=reagent_scores,
                    group_indices=reagent_pair_indices_tensor,
                    num_groups=len(category_ids),
                )
                reagent_score_mean = reagent_pair_score_mean.mean()

            total_score = category_score_mean + reagent_score_mean

        return {
            "total_score": float(total_score.item()),
            "category_score_mean": float(category_score_mean.item()),
            "reagent_score_mean": float(reagent_score_mean.item()),
            "category_ids": category_ids,
        }

    def hierarchical_predict(
        self,
        reaction: str,
        registry: HierarchicalConditionRegistry,
        tokenizer,
        topk_categories: Optional[int] = None,
        topk_reagents_per_category: Optional[int] = None,
        category_threshold: Optional[float] = None,
        reaction_embedding: Optional[torch.Tensor] = None,
        inference_index: Optional[Dict[str, object]] = None,
        device: Optional[torch.device] = None,
        tokenizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        device = device or next(self.parameters()).device

        with torch.no_grad():
            if reaction_embedding is None:
                reaction_embedding = self.encode_reactions(
                    reaction,
                    tokenizer=tokenizer,
                    device=device,
                    tokenizer_kwargs=tokenizer_kwargs,
                )[0]

            if inference_index and "category_embeddings" in inference_index:
                category_embeddings = inference_index["category_embeddings"]
            else:
                category_embeddings = self.encode_categories(
                    registry.category_records,
                    tokenizer=tokenizer,
                    device=device,
                    tokenizer_kwargs=tokenizer_kwargs,
                )

            category_scores = torch.matmul(reaction_embedding, category_embeddings.T)

        if category_threshold is None:
            topk = min(topk_categories or self.config.topk_categories, category_scores.shape[0])
            selected_scores, selected_indices = torch.topk(category_scores, k=topk, dim=0)
        else:
            sorted_scores, sorted_indices = torch.sort(category_scores, descending=True)
            keep_mask = sorted_scores >= category_threshold
            selected_scores = sorted_scores[keep_mask]
            selected_indices = sorted_indices[keep_mask]

        category_predictions = [
            self._format_category_prediction(
                record=registry.get_category_record(category_index.item()),
                score=score.item(),
            )
            for score, category_index in zip(selected_scores, selected_indices)
        ]

        per_category_results: List[Dict[str, object]] = []
        for prediction in category_predictions:
            category_id = prediction["category_id"]
            category_record = registry.get_category_record(category_id)
            reagent_predictions = self.retrieve_reagents_for_category(
                reaction=reaction,
                category=category_record,
                registry=registry,
                tokenizer=tokenizer,
                topk=topk_reagents_per_category,
                reaction_embedding=reaction_embedding,
                category_embedding=category_embeddings[category_id],
                inference_index=inference_index,
                device=device,
                tokenizer_kwargs=tokenizer_kwargs,
            )
            per_category_results.append(
                {
                    **prediction,
                    "reagents": reagent_predictions,
                }
            )

        return {
            "reaction": reaction,
            "ranking_source": "chemvd_raw_cosine_similarity",
            "ranking_postprocessing": None,
            "category_scores": {
                registry.get_category_record(category_id).name: float(score.item())
                for category_id, score in enumerate(category_scores)
            },
            "predictions": per_category_results,
        }
