"""Encode the catalog and attach paper-aligned HaRS hardness values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hanorec.data.preference import TitleIndex
from hanorec.hars.cache import (
    SCHEMA_VERSION,
    artifact_key,
    atomic_json_dump,
    build_embedding_manifest,
    file_fingerprint,
    load_json,
    record_artifact,
    validate_artifact,
)
from hanorec.hars.encoder import encode_catalog
from hanorec.hars.hardness import attach_hardness, compute_sample_hardness, topk_neighbors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["microlens", "netflix", "movielens"])
    parser.add_argument("--hit", type=int, required=True, choices=[1, 3])
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--model", help="Local encoder directory or Hugging Face model ID")
    parser.add_argument("--text-only", action="store_true", help="Use a text backbone without image inputs")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-dir", type=Path, help="Override data/<dataset>/")
    parser.add_argument("--preferences", type=Path)
    parser.add_argument("--titles", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--neighbors", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device-map", default="auto")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true")
    mode.add_argument("--validate-only", action="store_true", help="Check the final file without running inference")
    return parser.parse_args()


def _resolve_model(model: str, root: Path) -> tuple[str, str | None]:
    path = Path(model).expanduser()
    if not path.is_absolute() and (root / path).is_dir():
        path = root / path
    if path.is_dir():
        return str(path.resolve()), None
    if path.is_absolute() or model.startswith("."):
        raise FileNotFoundError(f"Encoder not found: {model}")

    # Resolve mutable Hub names once, then load the tokenizer and model at the same commit.
    from huggingface_hub import model_info

    revision = model_info(model).sha
    if not revision:
        raise ValueError(f"Could not resolve the model revision: {model}")
    return model, revision


def _can_reuse(path: Path, inputs: dict, *, force: bool) -> bool:
    if force or not (path.exists() or path.with_suffix(".manifest.json").exists()):
        return False
    validate_artifact(path, inputs)
    return True


def main() -> None:
    args = parse_args()
    if args.top_k < 1 or args.block_size < 1:
        raise ValueError("top_k and block_size must be positive")
    root = args.repo_root.resolve()
    artifact_dir = root / "artifacts" / "hanorec" / args.dataset
    data_dir = (args.data_dir or root / "data" / args.dataset).resolve()
    mode = "llm" if args.text_only else "mllm"
    preferences_path = args.preferences or artifact_dir / f"{args.split}-mllm_dpo_{args.hit}.json"
    title_path = args.titles or data_dir / f"{args.dataset.capitalize()}_titles.csv"
    image_dir = None if args.text_only else (args.images or data_dir / "images")
    output_path = args.output or artifact_dir / f"{args.split}-{mode}_hanorec_{args.hit}.json"
    default_model = "Qwen-2.5-3B-Instruct" if args.text_only else "Qwen-2.5-VL-3B-Instruct"
    model, revision = _resolve_model(args.model or str(root / default_model), root)

    preferences = file_fingerprint(preferences_path)
    examples = load_json(preferences_path)
    if not isinstance(examples, list) or not examples:
        raise ValueError("Preference file must contain a non-empty JSON list")
    referenced_ids = {
        int(item_id)
        for example in examples
        for key in ("positive_item_ids", "negative_item_ids")
        for item_id in example.get(key, [])
    }
    # Only IDs absent from the shared title catalog change what gets encoded.
    extra_ids = referenced_ids.difference(item_id for item_id, _ in TitleIndex.from_csv(title_path).items())
    catalog_args = dict(
        dataset=args.dataset,
        model_id=model,
        revision=revision,
        title_path=title_path,
        image_dir=image_dir,
        extra_item_ids=extra_ids,
        text_only=args.text_only,
    )
    catalog_inputs = build_embedding_manifest(**catalog_args)
    inputs = {
        "schema_version": SCHEMA_VERSION,
        "catalog": catalog_inputs,
        "preferences": preferences,
        "split": args.split,
        "hit": args.hit,
        "top_k": args.top_k,
        "seed": args.seed,
    }
    # Validation of the training file does not require any intermediate arrays or model load.
    if args.validate_only:
        validate_artifact(output_path, inputs)
        print(json.dumps({"validated": str(output_path), "samples": len(examples)}))
        return
    if _can_reuse(output_path, inputs, force=args.force):
        print(json.dumps({"reused": str(output_path), "samples": len(examples)}))
        return

    key = artifact_key(catalog_inputs)
    embeddings_path = args.embeddings or artifact_dir / f"catalog-{key}.npz"
    neighbors_path = args.neighbors or artifact_dir / f"neighbors-{key}-k{args.top_k}.json"
    paths = [embeddings_path, neighbors_path, output_path]
    destinations = [path.resolve() for p in paths for path in (p, p.with_suffix(".manifest.json"))]
    protected = [data_dir]
    if image_dir is not None:
        protected.append(image_dir.resolve())
    if revision is None:
        protected.append(Path(model))
    if (len(set(destinations)) != len(destinations)
            or set(destinations) & {preferences_path.resolve(), title_path.resolve()}
            or any(dest.is_relative_to(folder) for dest in destinations for folder in protected)):
        raise ValueError("Artifact files and their manifests must use distinct paths from inputs")

    if not _can_reuse(embeddings_path, catalog_inputs, force=args.force):
        encode_catalog(
            title_path=title_path,
            image_dir=image_dir,
            model_name_or_path=model,
            output_path=embeddings_path,
            extra_item_ids=extra_ids,
            device_map=args.device_map,
            text_only=args.text_only,
            revision=revision,
        )
        # A full catalog pass can take hours. Do not bless a mix of input versions.
        if build_embedding_manifest(**catalog_args) != catalog_inputs:
            raise ValueError("Model or catalog changed during encoding. Run again with --force.")
        record_artifact(embeddings_path, catalog_inputs)

    neighbor_inputs = {"catalog": catalog_inputs, "top_k": args.top_k}
    if _can_reuse(neighbors_path, neighbor_inputs, force=args.force):
        neighbors = {int(key): value for key, value in load_json(neighbors_path).items()}
    else:
        with np.load(embeddings_path, allow_pickle=False) as cache:
            neighbors = topk_neighbors(
                cache["item_ids"], cache["fused_embeddings"], k=args.top_k, block_size=args.block_size
            )
        atomic_json_dump(neighbors, neighbors_path)
        record_artifact(neighbors_path, neighbor_inputs)

    hardness = compute_sample_hardness(examples, neighbors)
    if file_fingerprint(preferences_path) != preferences:
        raise ValueError("Preference file changed during preparation. Run again with --force.")
    atomic_json_dump(attach_hardness(examples, hardness), output_path)
    record_artifact(output_path, inputs)
    with np.load(embeddings_path, allow_pickle=False) as cache:
        missing_images = int(cache["missing_images"][0])
    print(json.dumps({
        "samples": len(examples),
        "mean_hardness": float(np.mean(hardness)),
        "min_hardness": float(np.min(hardness)),
        "max_hardness": float(np.max(hardness)),
        "text_only": args.text_only,
        "missing_images": missing_images,
        "embeddings": str(embeddings_path),
        "neighbors": str(neighbors_path),
        "output": str(output_path),
        "manifest": str(output_path.with_suffix(".manifest.json")),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
