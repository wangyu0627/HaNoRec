"""Run an offline CPU smoke test through the real SFT, DPO and prediction CLI."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
# At seed 2025 these held-out users each provide one Yes and one No per split.
USERS = {"train": range(1, 9), "val": (9, 11), "test": (13, 15)}


def make_data(work: Path) -> None:
    from PIL import Image

    folder = work / "data" / "microlens"
    images = folder / "images"
    images.mkdir(parents=True)
    with (folder / "Microlens_titles.csv").open("w", encoding="utf-8") as catalog:
        catalog.write("item,title\n")
        for i in range(1, 25):
            catalog.write(f"{i},Clip {i}\n")
            color = ((i * 73) % 256, (i * 31) % 256, (i * 19) % 256)
            with Image.new("RGB", (56, 56), color) as image:
                image.save(images / f"{i}.jpg")
    for split, users in USERS.items():
        with (folder / f"{split}.tsv").open("w", encoding="utf-8") as stream:
            for user in users:
                items = " ".join(str((user + 5 * j) % 24 + 1) for j in range(6))
                stream.write(f"{user}\t{items}\n")


def check_results(work: Path, mode: str, hit: int) -> None:
    results = work / "checkpoints" / "microlens" / f"{mode}_hit{hit}" / "results"
    files = list(results.glob("dpo-*/metrics.json"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one fresh DPO metrics file in {results}, found {len(files)}")
    report = json.loads(files[0].read_text(encoding="utf-8"))
    metrics = report["metrics"]
    predictions = files[0].with_name("predictions.jsonl")
    rows = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
    if report["stage"] != "dpo" or metrics["n"] != len(USERS["test"]) or len(rows) != metrics["n"]:
        raise RuntimeError("Missing DPO predictions or incorrect sample count")
    if {row["user_id"] for row in rows} != set(USERS["test"]):
        raise RuntimeError("Predictions do not cover exactly the test users")
    names = ("AUC",) if hit == 1 else ("HR@3", "NDCG@3")
    for key in names:
        if not math.isfinite(metrics[key]) or not 0 <= metrics[key] <= 1:
            raise RuntimeError(f"Invalid {key} value")
    if hit == 1:
        if {row["label"] for row in rows} != {0, 1} or not all(math.isfinite(row["score"]) for row in rows):
            raise RuntimeError("Expected both binary labels and finite scores")
    else:
        for row in rows:
            ids, scores = row["candidate_item_ids"], row["scores"]
            if len(ids) != 10 or len(set(ids)) != 10 or row["target_item_id"] not in ids:
                raise RuntimeError("Invalid candidate set")
            if len(scores) != 10 or not all(math.isfinite(s) for s in scores):
                raise RuntimeError("Expected ten finite title scores")
            ranked = sorted(range(10), key=lambda j: -scores[j])
            if row["top3"] != [ids[j] for j in ranked[:3]]:
                raise RuntimeError("Reported top three do not match scores")
    print(f"Smoke test passed ({mode}, hit={hit}, {len(rows)} test users). "
          "Tiny random weights only exercise the pipeline.")


def run(work: Path, text_only: bool, hit: int) -> None:
    from tests.hanorec.tiny_model import create_model

    mode = "llm" if text_only else "mllm"
    make_data(work)
    model = create_model(work / "tiny-model", text_only=text_only)
    subprocess.run(
        [
            sys.executable, str(ROOT / f"main_{mode}.py"),
            "--do_train", "--do_predict", "--training_mode", "both",
            "--dataset", "microlens", "--hit", str(hit), "--model", str(model),
            "--epochs", "1", "--repo-root", str(work), "--eval-batch-size", "4",
        ],
        cwd=ROOT, check=True,
    )
    check_results(work, mode, hit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, help="Keep all outputs at a new path. Must not already exist.")
    parser.add_argument("--text-only", action="store_true", help="Run main_llm.py with tiny Qwen2")
    parser.add_argument("--hit", type=int, choices=(1, 3), default=3)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
        WORLD_SIZE="1", RANK="0", LOCAL_RANK="0",
    )
    if args.work_dir is not None:
        work = args.work_dir.resolve()
        if work.exists():
            parser.error(f"--work-dir must be a new path: {work}")
        work.mkdir(parents=True)
        print(f"Keeping smoke test files in {work}", flush=True)
        run(work, args.text_only, args.hit)
    else:
        with tempfile.TemporaryDirectory(prefix="hanorec-smoke-") as directory:
            run(Path(directory).resolve(), args.text_only, args.hit)


if __name__ == "__main__":
    main()
