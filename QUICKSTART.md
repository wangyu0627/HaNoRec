# HaNoRec quick start

## Run the offline smoke test

Open the repository root, where `main_mllm.py` is located, and activate a Python 3.11 environment. For GPU training, install PyTorch 2.7.1 and torchvision 0.22.1 builds compatible with your CUDA setup before installing the remaining dependencies.

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test.py --work-dir smoke-demo
```

Look for `Smoke test passed`. The test prepares synthetic data, trains a tiny model with SFT and DPO, reloads the adapters and checks the predictions. Use a new directory for each test. The command above keeps the model, images, data, adapters and predictions in `smoke-demo`.

To run prediction again using the saved adapters, run this command from the same repository root.

```bash
python main_mllm.py --repo-root smoke-demo --model smoke-demo/tiny-model --hit 3 --training-mode dpo --do-predict
```

## Train on a full dataset

Download the dataset archive linked in the [README](README.md#formal-inputs). Place the title CSV, `train.tsv`, `val.tsv`, `test.tsv` and the `images/` directory under `data/microlens/` or `data/movielens/`. Replace the model path below with the local directory containing your Qwen2.5-VL weights.

```bash
python scripts/prepare_data.py --dataset microlens
python main_mllm.py --dataset microlens --hit 3 --model /models/Qwen2.5-VL-3B-Instruct --do-train --do-predict
```

| Goal | Entry point or option |
|---|---|
| Use images and text | `main_mllm.py` |
| Use text only | `main_llm.py` with text-only Qwen2.5 weights |
| Evaluate binary predictions with AUC | `--hit 1` |
| Evaluate ranking with HR@3 and NDCG@3 | `--hit 3` |
| Train SFT followed by DPO | `--training-mode both --do-train` (default) |
| Train DPO using an existing SFT adapter | `--training-mode dpo --do-train` |
| Evaluate an existing DPO run | `--training-mode dpo --do-predict` |
| Inspect settings and paths | `--dry-run` |
| Keep previous runs intact | `--run-dir runs/new-run` |

Each training stage selects its best checkpoint using the full validation split. Prediction scores the full test split and writes `predictions.jsonl` and `metrics.json` to a new subdirectory under `checkpoints/<dataset>/<mode>_hit<task>/results/` by default. Choose a fresh `--run-dir` if a training stage directory already exists.

## Prepare Netflix interactions

The published Netflix sequences lack timestamps. Supply a CSV or TSV file with the columns `user`, `item` and `timestamp`. Match item IDs to the title catalog and resolve ties within each user's history using more precise timestamps. The data builder checks the timestamps, orders the interactions and splits users into training, validation and test sets in an 8:1:1 ratio.

```bash
python scripts/prepare_data.py --dataset netflix --interactions data/netflix/events.csv
```

Pass the same `--interactions` file to the training and prediction commands.

## Troubleshooting

- **Stale cache.** Check the source files and settings. Rebuild derived files with `--force` on the data preparation command or `--force-prepare` on the training command.
- **GPU memory.** Lower `--image-max-pixels` consistently across stages. Each DPO microbatch needs at least three pairs across all workers before gradient accumulation. Gradient checkpointing stays disabled to preserve NoDO noise during backpropagation.
- **Undefined AUC.** Include both positive and negative labels in each validation and test split.
- **Legacy adapters.** Older adapters lack the task and weight metadata needed for verification. Retrain both stages with the current code.
