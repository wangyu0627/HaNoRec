# HaNoRec | SIGIR 2026

[Multimodal Large Language Models with Adaptive Preference Optimization for Sequential Recommendation](https://arxiv.org/abs/2511.18740) | [DOI](https://doi.org/10.1145/3805712.3809590) | [Quick start and troubleshooting](QUICKSTART.md)

This refactor uses PyTorch, Transformers and PEFT directly. It includes the dataset builder, HaRS catalog encoder, NoDO hooks, SFT and DPO training, validation, checkpoint loading and test scoring. No private LLaMA-Factory fork is required.

The CPU smoke test creates a tiny model, 24 images and synthetic user histories. It trains for one epoch each of SFT and DPO, reloads both adapters and checks the predictions. Once the dependencies are installed, the test runs offline without a GPU, a dataset download or pretrained weights. Scores from the randomly initialized model only verify that the pipeline runs.

## Quick start

Run these commands in the repository root inside an activated Python 3.11 environment.

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

The last line should start with `Smoke test passed`. The default test uses a tiny Qwen2.5-VL with real image inputs. Additional checks are available.

```bash
python scripts/smoke_test.py --hit 1
python scripts/smoke_test.py --text-only --hit 3
python scripts/smoke_test.py --text-only --hit 1
python -m unittest discover -s tests -t . -p "test_*.py" -v
```

Add `--work-dir smoke-demo` to keep a smoke test's input files, adapters and results. Use a new directory for each run. Without the flag the temporary workspace is removed on success or failure. For example, after `python scripts/smoke_test.py --work-dir smoke-demo` the following reruns just the evaluation.

```bash
python main_mllm.py --repo-root smoke-demo --model smoke-demo/tiny-model --dataset microlens --hit 3 --training-mode dpo --do-predict
```

## Formal inputs

1. Install a matching PyTorch 2.7.1 and torchvision 0.22.1 build for the host GPU, then install the remaining pinned requirements.
2. Extract the [dataset archive](https://drive.google.com/file/d/1hYlIN6qt7vnzCd4ZwBSFkvMBeqo63d4b/view) under the project root. The loader regenerates all tasks from IDs. It ignores historical SFT JSON, absolute server paths and old predictions.
3. Set `--model` to a **local** checkpoint for [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) or [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct). The model, dataset, adapters and predictions are external to the source ZIP.

```text
data/
  microlens/
    Microlens_titles.csv        # columns item,title
    images/                     # <item ID>.jpg
    train.tsv                   # user ID, TAB, ordered space-separated IDs
    val.tsv
    test.tsv
  movielens/                    # Movielens_titles.csv
  netflix/                      # Netflix_titles.csv and original timestamped events
```

For a different layout pass `--data-dir /path/to/microlens` for that dataset. The three published splits for Microlens and MovieLens are checked for disjoint user IDs. Their provided order is preserved and marked unverified. To supply raw events for any dataset, add `--interactions events.csv` to every invocation. Use a header of `user,item,timestamp` with IDs matching the local catalog. Numeric timestamps or consistent ISO 8601 times are supported. Duplicate user timestamps require finer time resolution. This route orders each user's events and assigns users to 8:1:1 splits with a fixed seed.

**Netflix** requires timestamped events. The published sequences are sorted by item ID, so they cannot establish viewing order. Replace `data/netflix/events.csv` below with the path to your original records. Pass the same `--interactions` file during training and prediction. The offline smoke tests work without it.

```bash
python scripts/prepare_data.py --dataset netflix --interactions data/netflix/events.csv
```

## Run a complete experiment

Inspect a plan or rebuild only the task data without loading a backbone.

```bash
python main_mllm.py --dataset microlens --hit 3 --dry-run
python scripts/prepare_data.py --dataset microlens
python scripts/prepare_data.py --dataset microlens --validate-only
```

The last command verifies the Microlens cache prepared by the preceding command.

The default training mode is `both`. It trains SFT, loads the best SFT adapter, merges it into the frozen backbone, trains a new DPO LoRA, then evaluates the best DPO adapter when requested.

```bash
python main_mllm.py --dataset microlens --hit 3 --model /models/Qwen2.5-VL-3B-Instruct --do-train --do-predict
python main_llm.py --dataset movielens --hit 1 --model /models/Qwen2.5-3B-Instruct --do-train --do-predict
```

To train in separate jobs or to evaluate a completed run, use the same data, seed, model directory and run directory in every step.

```bash
python main_mllm.py --dataset microlens --hit 1 --model /models/Qwen2.5-VL-3B-Instruct --training-mode sft --do-train
python main_mllm.py --dataset microlens --hit 1 --model /models/Qwen2.5-VL-3B-Instruct --training-mode dpo --do-train
python main_mllm.py --dataset microlens --hit 1 --model /models/Qwen2.5-VL-3B-Instruct --training-mode dpo --do-predict
```

A completed stage directory is protected. Use a new `--run-dir` for a repeat experiment. For a new DPO run using an existing SFT, add `--sft-dir /path/to/previous/run/sft` pointing to the directory containing `best.json`. Adapters from the old implementation lack this metadata.

For multi-GPU training, prepare once on a single process and then run with torchrun. Rank 0 performs validation and prediction. HaRS collects reward gaps across ranks. DPO consumes full microbatches only and needs at least three pairs globally before gradient accumulation. Without gradient checkpointing the largest sequences can require considerable GPU memory. Lower `--per-device-train-batch-size` when using multiple workers or adjust `--image-max-pixels` with the same setting in both stages.

```bash
python scripts/prepare_hanorec.py --dataset microlens --hit 3 --model /models/Qwen2.5-VL-3B-Instruct
torchrun --standalone --nproc-per-node=8 scripts/train_hanorec.py --dataset microlens --hit 3 --model /models/Qwen2.5-VL-3B-Instruct --skip-prepare --do-train --do-predict
```

## Data and objective

- The last six interactions supply five chronological history items and one target. Ranking uses that target and nine distinct unseen negatives. The data builder rejects duplicate negative titles and keeps item IDs throughout. History images are included when available. Missing images are marked explicitly. Samples with unresolvable history or target titles are counted and skipped.
- Binary examples present one target query and no candidate list. AUC uses the log-likelihood difference between Yes and No. Ranking scores all ten answer titles by their mean token log probability including the end-of-turn token. Ties follow the shuffled candidate order. HR@3 and NDCG@3 use one ground-truth ID. The same scoring function runs on validation and test.
- SFT computes loss only over answer tokens. DPO uses summed answer log probabilities, offline HaRS weights and a global batch responsiveness factor. NoDO perturbs the active policy LoRA only. The reference is the merged SFT with the new adapter disabled. Gradient checkpointing is explicitly disabled so backward recomputation cannot lose the noise.
- The six YAML recipes in `configs/hanorec` select defaults. MLLM runs up to 5 epochs per stage, text-only runs up to 10. LoRA rank is 8, learning rate is 0.0001 and accumulation is 8. The best checkpoint is selected by validation AUC or NDCG@3. `--patience N` enables early stopping after N consecutive non-improving epochs. Zero disables early stopping. `--epochs` overrides the per-stage limit.
- `--top-k` controls HaRS neighbors and is independent of ranking candidate count. `--seed` controls sampling, shuffling and initialization. `--train-sample-size` is an optional training-only subset. `--skip-prepare` validates cached files. `--force-prepare` rebuilds derived data, never the source files. Changing sample content, model or task requires matching checkpoints. The prediction command uses the stored training recipe in its output metadata.

## Outputs

| Path under the run root | Purpose |
|---|---|
| `artifacts/hanorec/<dataset>/` | Shared SFT and DPO JSON, catalog vectors, neighbors, hardness and manifests |
| `checkpoints/<dataset>/<mllm or llm>_hit<1 or 3>/sft/` | SFT validation history and selected epoch |
| `checkpoints/<dataset>/<mllm or llm>_hit<1 or 3>/dpo/` | DPO validation history and selected epoch paired with its SFT |
| `.../results/<stage>-<run ID>/` | Fresh predictions.jsonl and metrics.json with adapter hashes |

The test command scores the full split and fails on an invalid or single-class AUC split. It never reads an earlier prediction file. The refactor verifies execution on small offline models. It does not establish equivalence to historical paper results.

![HaNoRec architecture](model.png)
