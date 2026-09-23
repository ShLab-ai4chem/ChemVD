import json
import math
import os
import shutil
from pathlib import Path
from typing import Dict, Optional

import torch
from safetensors.torch import load_file, save_file
from transformers import Trainer, TrainerCallback
from transformers.utils import logging

from .experiment_runtime import replace_file
from .hierarchical_condition_eval import evaluate_retriever_metrics


logger = logging.get_logger(__name__)


class FiniteMetricGuardCallback(TrainerCallback):
    """Fail a trial immediately when a reported loss becomes NaN or Inf."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        for name, value in dict(logs or {}).items():
            if "loss" in name.lower() and isinstance(value, (int, float)) and not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training metric {name}={value} at step {state.global_step}.")
        return control


class OptimizerStepManifestCallback(TrainerCallback):
    def __init__(self, output_path: str):
        self.output_path = Path(output_path)
        self.previous_step = 0
        self.rows = []

    def on_epoch_end(self, args, state, control, **kwargs):
        current_step = int(state.global_step)
        self.rows.append({
            "epoch": float(state.epoch or 0.0),
            "optimizer_steps": current_step - self.previous_step,
            "global_step": current_step,
        })
        self.previous_step = current_step
        temporary = self.output_path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump({"epochs": self.rows}, handle, indent=2)
        replace_file(temporary, self.output_path)
        return control


class HierarchicalConditionTrainer(Trainer):
    def __init__(
        self,
        *args,
        retriever_eval_cfg: Optional[Dict[str, object]] = None,
        retriever_registry=None,
        retriever_tokenizer=None,
        retriever_tokenizer_kwargs: Optional[Dict[str, object]] = None,
        checkpoint_policy: Optional[Dict[str, object]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.retriever_eval_cfg = dict(retriever_eval_cfg or {})
        self.retriever_registry = retriever_registry
        self.retriever_tokenizer = retriever_tokenizer
        self.retriever_tokenizer_kwargs = dict(retriever_tokenizer_kwargs or {})
        self.checkpoint_policy = dict(checkpoint_policy or {})

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        if "loss_total" not in outputs:
            raise KeyError("HierarchicalConditionRetriever.forward must return loss_total.")
        loss = outputs["loss_total"]
        return (loss, outputs) if return_outputs else loss

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        encoder_lr = getattr(self.model.config, "encoder_learning_rate", None)
        head_lr = getattr(self.model.config, "head_learning_rate", None)
        if encoder_lr is None and head_lr is None:
            return super().create_optimizer()

        encoder_lr = float(encoder_lr if encoder_lr is not None else self.args.learning_rate)
        head_lr = float(head_lr if head_lr is not None else self.args.learning_rate)
        parameter_groups = {
            ("encoders", True): [], ("encoders", False): [],
            ("heads", True): [], ("heads", False): [],
        }
        decay_names = set(self.get_decay_parameter_names(self.model))
        seen = set()
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            component = "encoders" if any(
                token in name for token in ("reaction_encoder", "category_encoder", "reagent_encoder")
            ) else "heads"
            parameter_groups[(component, name in decay_names)].append(parameter)
        groups = []
        for (component, use_decay), parameters in parameter_groups.items():
            if parameters:
                groups.append({
                    "params": parameters,
                    "lr": encoder_lr if component == "encoders" else head_lr,
                    "weight_decay": self.args.weight_decay if use_decay else 0.0,
                    "group_name": f"{component}_{'decay' if use_decay else 'no_decay'}",
                })
        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, self.model)
        optimizer_kwargs.pop("lr", None)
        optimizer_kwargs.pop("weight_decay", None)
        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        return self.optimizer

    def prediction_step(self, model, inputs, prediction_loss_only=False, ignore_keys=None):
        with torch.no_grad():
            outputs = model(**inputs)
            loss = outputs["loss_total"]

            if prediction_loss_only:
                return (loss, None, None)

            predictions = {}
            for key, value in outputs.items():
                if ignore_keys and key in ignore_keys:
                    continue
                if isinstance(value, torch.Tensor):
                    predictions[key] = value.cpu()
                else:
                    predictions[key] = value
            return (loss, predictions, None)

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ):
        metrics = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        target_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if not self.retriever_eval_cfg or target_dataset is None:
            return metrics
        if self.retriever_registry is None or self.retriever_tokenizer is None:
            return metrics

        category_topks = self.retriever_eval_cfg.get("category_topks") or []
        reagent_topks = self.retriever_eval_cfg.get("reagent_topks") or []
        if not category_topks or not reagent_topks:
            return metrics

        model = self.model
        was_training = model.training
        model.eval()
        try:
            retriever_metrics = evaluate_retriever_metrics(
                model=model,
                dataset=target_dataset,
                registry=self.retriever_registry,
                tokenizer=self.retriever_tokenizer,
                device=self.args.device,
                candidate_pool_k=int(self.retriever_eval_cfg.get("candidate_pool_k", 200)),
                category_topks=category_topks,
                reagent_topks=reagent_topks,
                reagent_hit_topk=int(self.retriever_eval_cfg.get("reagent_hit_topk", 10)),
                tokenizer_kwargs=self.retriever_tokenizer_kwargs,
                filter_low_yield_positives=bool(
                    self.retriever_eval_cfg.get("filter_low_yield_positives", True)
                ),
                low_yield_threshold=float(getattr(model.config, "low_yield_threshold", 0.2)),
            )
        finally:
            if was_training:
                model.train()

        prefixed_metrics = {
            f"{metric_key_prefix}_{metric_name}": metric_value
            for metric_name, metric_value in retriever_metrics.items()
        }
        metrics.update(prefixed_metrics)
        self.log(prefixed_metrics)
        return metrics

    def _save(self, output_dir: Optional[str] = None, state_dict: Optional[Dict[str, torch.Tensor]] = None):
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        model = self.model
        trainable_state = {
            name: parameter.detach().cpu()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

        if not trainable_state:
            return super()._save(output_dir, state_dict)

        trainable_state = {
            name: value.contiguous() for name, value in trainable_state.items()
        }
        weights_name = "trainable_weights.safetensors"
        save_file(trainable_state, os.path.join(output_dir, weights_name))
        self._save_config(output_dir)
        checkpoint_kind = self._checkpoint_kind()
        checkpoint_manifest = {
            "schema_version": 1,
            "format": "safetensors",
            "weights": weights_name,
            "base_model_included": checkpoint_kind == "full_finetune",
            "trainable_parameter_names": sorted(trainable_state),
            "checkpoint_kind": checkpoint_kind,
            "selection_metric": self.checkpoint_policy.get("selection_metric", "retrieval_proxy"),
            "selection_metric_value": self._latest_selection_metric(),
            "retrieval_proxy": self._latest_retrieval_proxy(),
            "base_model_id": getattr(model.config, "model_id", None) or getattr(model.config, "model_path", None),
            "base_model_revision": getattr(model.config, "revision", None),
        }
        with open(os.path.join(output_dir, "checkpoint_manifest.json"), "w", encoding="utf-8") as handle:
            json.dump(checkpoint_manifest, handle, indent=2, sort_keys=True)

    def _load_best_model(self):
        best_checkpoint = self.state.best_model_checkpoint
        if not best_checkpoint:
            return super()._load_best_model()

        checkpoint_path = os.path.join(best_checkpoint, "trainable_weights.safetensors")
        legacy_checkpoint_path = os.path.join(best_checkpoint, "projection_weights.pth")
        if not os.path.exists(checkpoint_path) and not os.path.exists(legacy_checkpoint_path):
            return super()._load_best_model()

        logger.info("Loading best projection weights from %s", checkpoint_path)
        checkpoint = (
            load_file(checkpoint_path, device="cpu")
            if os.path.exists(checkpoint_path)
            else torch.load(legacy_checkpoint_path, map_location="cpu")
        )
        incompatible_keys = self.model.load_state_dict(checkpoint, strict=False)
        self.model.to(self.args.device)

        if incompatible_keys.missing_keys:
            logger.warning("Missing keys when loading best model: %s", incompatible_keys.missing_keys)
        if incompatible_keys.unexpected_keys:
            logger.warning("Unexpected keys when loading best model: %s", incompatible_keys.unexpected_keys)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        target_model = model or self.model
        safetensors_path = os.path.join(resume_from_checkpoint, "trainable_weights.safetensors")
        legacy_path = os.path.join(resume_from_checkpoint, "projection_weights.pth")
        if not os.path.isfile(safetensors_path) and not os.path.isfile(legacy_path):
            return super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        state = (
            load_file(safetensors_path, device="cpu")
            if os.path.isfile(safetensors_path)
            else torch.load(legacy_path, map_location="cpu")
        )
        incompatible = target_model.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"Unexpected checkpoint keys while resuming: {incompatible.unexpected_keys}")
        logger.info("Resumed trainable parameters from %s", resume_from_checkpoint)

    def _save_config(self, output_dir: str):
        model = self.model
        config_info = {
            "model_type": model.__class__.__name__,
            "model_config": model.export_config() if hasattr(model, "export_config") else {},
            "trainable_parameters": [
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            ],
        }
        with open(os.path.join(output_dir, "model_config.json"), "w", encoding="utf-8") as handle:
            json.dump(config_info, handle, indent=2)

    def _checkpoint_kind(self) -> str:
        model = self.model
        if not getattr(model.config, "freeze_encoders", True):
            return "full_finetune"
        trainable_encoder_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad and "encoder" in name
        ]
        if any("lora_" in name.lower() for name in trainable_encoder_names):
            return "lora"
        if trainable_encoder_names:
            return "partial_unfreeze"
        return "frozen"

    def _latest_retrieval_proxy(self):
        for item in reversed(self.state.log_history):
            if item.get("eval_retrieval_proxy") is not None:
                return float(item["eval_retrieval_proxy"])
        return None

    def _latest_selection_metric(self):
        metric_name = str(self.checkpoint_policy.get("selection_metric", "retrieval_proxy"))
        log_key = metric_name if metric_name.startswith("eval_") else f"eval_{metric_name}"
        for item in reversed(self.state.log_history):
            if item.get(log_key) is not None:
                return float(item[log_key])
        return None

    def _rotate_checkpoints(self, use_mtime=False, output_dir=None) -> None:
        output_dir = Path(output_dir or self.args.output_dir)
        checkpoints = [
            path for path in output_dir.glob("checkpoint-*")
            if path.is_dir() and not path.is_symlink()
        ]
        top_n = int(self.checkpoint_policy.get("save_top_n_by_proxy", 1))
        if len(checkpoints) <= top_n + 1:
            return

        def step(path: Path) -> int:
            try:
                return int(path.name.rsplit("-", 1)[-1])
            except ValueError:
                return -1

        def proxy(path: Path) -> float:
            manifest_path = path / "checkpoint_manifest.json"
            if not manifest_path.is_file():
                return float("-inf")
            with manifest_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
                value = payload.get("selection_metric_value", payload.get("retrieval_proxy"))
            return float(value) if value is not None else float("-inf")

        ranked = sorted(checkpoints, key=lambda path: (-proxy(path), -step(path)))
        keep = set(ranked[:top_n])
        if self.checkpoint_policy.get("keep_latest_for_resume", True):
            keep.add(max(checkpoints, key=step))
        for checkpoint in checkpoints:
            if checkpoint not in keep:
                shutil.rmtree(checkpoint)
