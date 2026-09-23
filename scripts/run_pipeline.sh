#!/usr/bin/env bash
# Mainline pipeline: train one model per seed, then run the three evaluation
# tracks on each checkpoint and aggregate metrics across seeds.
#
# Usage:
#   bash scripts/run_pipeline.sh                 # train 5 seeds and evaluate
#   TRAIN_SEEDS="42" bash scripts/run_pipeline.sh
#   SKIP_TRAIN=1 bash scripts/run_pipeline.sh    # evaluate existing checkpoints
set -eo pipefail

cd "$(dirname "$0")/.."

train_config="${TRAIN_CONFIG:-configs/hierarchical_condition_retriever.yaml}"
output_root="${OUTPUT_ROOT:-outputs}"
train_seeds_string="${TRAIN_SEEDS:-42}"
device="${DEVICE:-}"
skip_train="${SKIP_TRAIN:-0}"
read -r -a train_seeds <<< "${train_seeds_string}"

reagent_eval_config="${REAGENT_EVAL_CONFIG:-configs/reagent_split_eval.yaml}"
closed_space_config="${CLOSED_SPACE_CONFIG:-configs/csv_eval.yaml}"
closed_space_info_json="${CLOSED_SPACE_INFO_JSON:-configs/closed_space_manifest.json}"
category_eval_config="${CATEGORY_EVAL_CONFIG:-configs/category_fixed_label_eval.yaml}"

# Keep tokenizer forks quiet and CPU ops predictable during evaluation.
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

device_args=()
if [[ -n "${device}" ]]; then
  device_args=(--device "${device}")
fi

reagent_metric_files=()
closed_space_metric_files=()
category_metric_files=()
for seed in "${train_seeds[@]}"; do
  if [[ "${skip_train}" == "1" ]]; then
    echo "Skipping training for seed ${seed}"
  else
    echo "Training seed ${seed}"
    RUN_NAME="seed-${seed}" python train_hierarchical_condition_retriever.py \
      --config "${train_config}" --seed "${seed}" \
      --output-dir "${output_root}" --logging-dir "${output_root}/logs"
  fi

  mapfile -t checkpoint_candidates < <(
    find "${output_root}" -type f \
      -path "*/hierarchical_condition_retriever/seed-${seed}/checkpoint-*/trainable_weights.safetensors" \
      -printf '%T@ %p\n' | sort -nr
  )
  if (( ${#checkpoint_candidates[@]} == 0 )); then
    echo "No checkpoint found for training seed ${seed}" >&2
    exit 1
  fi
  weights_path="${checkpoint_candidates[0]#* }"
  eval_root="${output_root}/evaluations/seed-${seed}"
  reagent_eval_dir="${eval_root}/reagent_seen_unseen"
  closed_space_eval_dir="${eval_root}/closed_space"
  category_eval_dir="${eval_root}/category_fixed_label"

  echo "Evaluating checkpoint ${weights_path}"
  python evaluate_reagent_splits.py \
    --config "${reagent_eval_config}" --weights-path "${weights_path}" \
    "${device_args[@]}" --seed "${seed}" --output-dir "${reagent_eval_dir}" \
    --yield-weighted-metrics

  python evaluate_closed_csv_space.py \
    --info-json "${closed_space_info_json}" --test-config-path "${closed_space_config}" \
    --weights-path "${weights_path}" "${device_args[@]}" --seed "${seed}" \
    --output-dir "${closed_space_eval_dir}" --output-json "closed_space.json" \
    --reagent-budget-multipliers 0.04 0.08 0.12 0.16 0.20 0.30 0.40 0.50 0.60 0.80 1.00

  python evaluate_category_fixed_label.py \
    --config-path "${category_eval_config}" --weights-path "${weights_path}" \
    --seed "${seed}" --output-root "${category_eval_dir}"

  reagent_metric_files+=("${reagent_eval_dir}/metrics.json")
  closed_space_metric_files+=("${closed_space_eval_dir}/closed_space.json")
  mapfile -t category_candidates < <(
    find "${category_eval_dir}" -type f -name metrics.json -printf '%T@ %p\n' | sort -nr
  )
  if (( ${#category_candidates[@]} == 0 )); then
    echo "No category metrics found for seed ${seed}" >&2
    exit 1
  fi
  category_metric_files+=("${category_candidates[0]#* }")
done

summary_root="${output_root}/evaluations/summary"
python scripts/summarize_seed_metrics.py --output "${summary_root}/reagent_seen_unseen.json" "${reagent_metric_files[@]}"
python scripts/summarize_seed_metrics.py --output "${summary_root}/closed_space.json" "${closed_space_metric_files[@]}"
python scripts/summarize_seed_metrics.py --output "${summary_root}/category_fixed_label.json" "${category_metric_files[@]}"
