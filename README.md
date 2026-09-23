# ChemVD

ChemVD is a hierarchical condition retriever for Suzuki coupling reactions: a
frozen [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
backbone encodes condition text, reactions are encoded with
[DRFP](https://github.com/reymond-group/drfp) fingerprints, and reagents with
Morgan fingerprints. Only the projection and fusion heads are trained
(~14 M parameters). Given a reaction, the model retrieves condition categories
and then reagents within each category.

| Artifact | Link |
| --- | --- |
| Training + evaluation data | [AI4Chem/ChemVD-Train-Eval](https://huggingface.co/datasets/AI4Chem/ChemVD-Train-Eval) |
| Released checkpoint (ChemVD-8B-Full) | [AI4Chem/ChemVD-8B-Full](https://huggingface.co/AI4Chem/ChemVD-8B-Full) |
| Code | This repository |

## Install

Python 3.10+, a CUDA GPU, and RDKit are required.

```bash
conda create -n chemvd python=3.11 -y
conda activate chemvd
pip install -r requirements.txt
```

## Data setup

Download the dataset and link it into the layout the configs expect (run from
the repository root):

```bash
huggingface-cli download AI4Chem/ChemVD-Train-Eval --repo-type dataset --local-dir chemvd_data

mkdir -p data/eval/category_fixed_label data/closed_spaces
ln -s "$(pwd)/chemvd_data/Suzuki-RANG-split/train" data/train
ln -s "$(pwd)/chemvd_data/Suzuki-RANG-split/eval/data_0000.jsonl" data/eval/data_0000.jsonl
ln -s "$(pwd)/chemvd_data/reagent_split" data/eval/reagent_seen_unseen
ln -s "$(pwd)/chemvd_data/category-level-eval/Suzuki_lt_0-9.jsonl" data/eval/category_fixed_label/Suzuki_lt_0-9.jsonl
ln -s "$(pwd)/chemvd_data/category-level-eval/Buchwald_raw.jsonl" data/eval/category_fixed_label/Buchwald_raw.jsonl
for i in $(seq 1 15); do
  ln -s "$(pwd)/chemvd_data/hte-ood/suzuki_sub_${i}" data/closed_spaces/suzuki_sub_${i}
done
```

`data/` is Git-ignored; copies work as well as symlinks.

## Backbone

The default configuration already points at
`meta-llama/Llama-3.1-8B-Instruct`. That repository is gated: accept its
license on Hugging Face and `huggingface-cli login` before use. To use a
local copy of the weights instead, change `model.model_path` in
`configs/hierarchical_condition_retriever.yaml` to the download directory.

## Train

The shipped configuration reproduces the released checkpoints: 6 epochs,
effective batch size 240 (bf16), 2442 optimizer steps on the full ~98k
training reactions. One seed trains in ~2.5 hours on a single H200 (80 GB);
lower `per_device_train_batch_size` on smaller GPUs and keep
`gradient_accumulation_steps * batch_size = 240` for equivalent results.

```bash
# one seed
RUN_NAME="seed-42" python train_hierarchical_condition_retriever.py \
  --config configs/hierarchical_condition_retriever.yaml --seed 42 \
  --output-dir outputs --logging-dir logs

# or the full pipeline: train N seeds, run all evaluations, aggregate
bash scripts/run_pipeline.sh                  # default 5 seeds
TRAIN_SEEDS="42" bash scripts/run_pipeline.sh # one seed
```

## Evaluate

Every evaluation restores the architecture from `model_config.json` saved
beside the weights, so only the checkpoint path is needed.

**Released weights.** Download
[AI4Chem/ChemVD-8B-Full](https://huggingface.co/AI4Chem/ChemVD-8B-Full) and
edit `model_path` in the downloaded `model_config.json` to point at your
Llama-3.1-8B-Instruct copy (the released file records an internal path), then
run the three tracks:

```bash
python evaluate_reagent_splits.py \
  --config configs/reagent_split_eval.yaml \
  --weights-path <ckpt>/trainable_weights.safetensors --device cuda \
  --seed 42 --output-dir outputs/eval/reagent_seen_unseen --yield-weighted-metrics

python evaluate_closed_csv_space.py \
  --info-json configs/closed_space_manifest.json --test-config-path configs/csv_eval.yaml \
  --weights-path <ckpt>/trainable_weights.safetensors --device cuda --seed 42 \
  --output-dir outputs/eval/closed_space --output-json closed_space.json \
  --reagent-budget-multipliers 0.04 0.08 0.12 0.16 0.20 0.30 0.40 0.50 0.60 0.80 1.00

python evaluate_category_fixed_label.py \
  --config-path configs/category_fixed_label_eval.yaml \
  --weights-path <ckpt>/trainable_weights.safetensors --seed 42 \
  --output-root outputs/eval/category_fixed_label
```

The three tracks are reagent seen/unseen retrieval, closed-space CSV subspace
ranking, and fixed-label category ranking (metric definitions in
[docs/eval_category_fixed_label.md](docs/eval_category_fixed_label.md)).

**Your own checkpoints.** `SKIP_TRAIN=1 bash scripts/run_pipeline.sh` runs the
same three tracks on existing checkpoints and aggregates metrics across seeds.

## Tests

```bash
pytest -q test
```

## License

Code and the bundled category table (`candidates/categories/categories.json`):
MIT — see [LICENSE](LICENSE). The dataset and released weights are distributed
under their own licenses on Hugging Face. Llama-3.1-8B-Instruct is gated and
governed by the [Meta Llama 3.1 Community License](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct);
users must accept it before downloading the backbone.

## Citation

If you use ChemVD, cite the accompanying paper once its bibliographic record
is released; until then, cite this repository and the exact commit SHA.
