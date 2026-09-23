"""Runtime helpers required by the public training entry point."""

import os

import torch


def get_train_data_source(dataset_cfg):
    """Return the configured training file, directory, or glob."""
    for key in ("dataset_path_dir", "train_dataset_path_dir", "train_dataset_paths", "dataset_path"):
        if dataset_cfg.get(key):
            return dataset_cfg[key]
    raise ValueError(
        "dataset config must contain one of: "
        "dataset_path_dir/train_dataset_path_dir/train_dataset_paths/dataset_path"
    )


def configure_training_runtime(base_cfg, tensorboard_logging_dir=None):
    """Resolve ``TrainingArguments`` extras and apply the requested FP32 policy."""
    trainer_args = dict(base_cfg.get("trainer_args", {}))
    tf32_enabled = trainer_args.pop("tf32", None)
    torch_compile_enabled = bool(trainer_args.get("torch_compile", False))

    if tensorboard_logging_dir:
        os.environ["TENSORBOARD_LOGGING_DIR"] = tensorboard_logging_dir

    if tf32_enabled is not None:
        if torch_compile_enabled and _should_disable_torch_compile_for_tf32():
            # inductor in this PyTorch generation crashes when it inspects the
            # TF32 state across the legacy/new precision APIs.
            trainer_args["torch_compile"] = False
            print(
                "Disabling torch_compile because this PyTorch runtime crashes when "
                "inductor checks TF32 state through mixed legacy/new APIs."
            )
        else:
            _configure_tf32_runtime(tf32_enabled)

    return trainer_args


def _should_disable_torch_compile_for_tf32():
    return hasattr(torch.backends.cuda.matmul, "fp32_precision")


def _configure_tf32_runtime(enabled):
    # PyTorch 2.9+ exposes TF32 control through backend fp32_precision. Avoid
    # mixing it with the legacy allow_tf32 API used by older integrations.
    precision = "tf32" if enabled else "ieee"

    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = precision
    elif hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = bool(enabled)

    if hasattr(torch.backends.cudnn, "fp32_precision"):
        torch.backends.cudnn.fp32_precision = precision
    elif hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = bool(enabled)
