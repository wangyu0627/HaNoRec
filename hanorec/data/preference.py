"""Build SFT and DPO records from item IDs. Never recover IDs from generated text."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .sequences import DATASETS, SPLITS, Rows, chronological_splits, read_splits

VERSION = "hanorec-next-item-2"
_INVALID = re.compile(r"(?:none|null|nan|\[unknown(?:\s+\d+)?\])", re.I)


class TitleIndex:
    """Keep valid catalog IDs, including different items that share a title."""

    def __init__(self, items: Iterable[tuple[int, str]]):
        self.titles: dict[int, str] = {}
        self.invalid = 0
        seen_ids = set()
        for item, raw in items:
            item = int(item)
            if item in seen_ids:
                raise ValueError(f"Duplicate item ID {item} in title catalog")
            seen_ids.add(item)
            title = " ".join((raw or "").split())
            if (not title or _INVALID.fullmatch(title)
                    or any(marker in title for marker in ("<|", "<image>", "<video>", "<audio>"))):
                self.invalid += 1
                continue
            self.titles[item] = title
        if not self.titles:
            raise ValueError("No usable titles in catalog")
        self.ids = sorted(self.titles)
        self.keys = {item: title.casefold() for item, title in self.titles.items()}

    @classmethod
    def from_csv(cls, path: str | Path) -> "TitleIndex":
        with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"item", "title"} <= set(reader.fieldnames or []):
                raise ValueError(f"{path} must contain item and title columns")
            return cls((int(row["item"]), row["title"]) for row in reader)

    def items(self) -> list[tuple[int, str]]:
        return [(i, self.titles[i]) for i in self.ids]

    def title(self, item_id: int) -> str:
        return self.titles[item_id]

    def negatives(self, sequence: list[int], count: int, rng: random.Random) -> list[int]:
        # Exclude all interactions, including older items outside the displayed history.
        blocked = {self.keys[i] for i in sequence if i in self.keys}
        result = []
        for _ in range(32 * count):
            item = rng.choice(self.ids)
            if self.keys[item] not in blocked:
                blocked.add(self.keys[item])
                result.append(item)
                if len(result) == count:
                    return result
        # Dense histories and small synthetic catalogs must terminate too.
        remaining = [i for i in self.ids if self.keys[i] not in blocked]
        rng.shuffle(remaining)
        for item in remaining:
            if self.keys[item] not in blocked:
                blocked.add(self.keys[item])
                result.append(item)
                if len(result) == count:
                    return result
        raise ValueError(f"Insufficient distinct unseen titles for {count} negative items")


def _fingerprint(data: Any) -> str:
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_info(path: Path) -> dict[str, str]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def _image_inventory(root: Path) -> tuple[dict[int, str], dict[str, Any]]:
    images, metadata = {}, []
    if root.exists():
        for file in sorted(root.iterdir()):
            if not re.fullmatch(r"(0|[1-9]\d*)\.jpg", file.name) or not file.is_file():
                continue
            stat = file.stat()
            metadata.append((file.name, stat.st_size, stat.st_mtime_ns))
            if stat.st_size > 0:
                images[int(file.stem)] = str(file.absolute())
    return images, {"root": str(root.resolve()), "count": len(images), "metadata_sha256": _fingerprint(metadata)}


def build_example(
    *, dataset: str, split: str, user_id: int, sequence: list[int], index: TitleIndex,
    images: dict[int, str], hit: int, seed: int, source_index: int = 0,
) -> tuple[dict, dict]:
    """Use a per-user RNG independent of model, file order and image availability."""
    if len(sequence) < 6 or hit not in (1, 3):
        raise ValueError("Need 6 or more interactions and hit 1 or 3")
    history, target = sequence[-6:-1], sequence[-1]
    rng = random.Random(f"{seed}:{dataset}:{split}:{user_id}")
    negatives = index.negatives(sequence, 9 if hit == 3 else 1, rng)
    negative = negatives[0]
    candidates: list[int] = []
    query = None
    lines = ["User history, oldest to newest:"]
    paths, missing = [], []
    for item in history:
        if item in images:
            prefix = "<image>"
            paths.append(images[item])
        else:
            prefix = "[image unavailable]"
            missing.append(item)
        lines.append(f"{prefix} {index.title(item)}")
    if hit == 3:
        candidates = [target, *negatives]
        rng.shuffle(candidates)
        lines += ["Candidates:", *(index.title(item) for item in candidates)]
        lines.append("Which candidate is the user most likely to choose next? Reply with its exact title only.")
        chosen, rejected = index.title(target), index.title(negative)
    else:
        yes = rng.random() < 0.5
        query = target if yes else negative
        lines += [f"Target: {index.title(query)}", "Will the user like this item? Reply Yes or No."]
        chosen, rejected = ("Yes", "No") if yes else ("No", "Yes")

    user = {"role": "user", "content": "\n".join(lines)}
    answer = {"role": "assistant", "content": chosen}
    common = {
        "source_index": source_index, "user_id": user_id, "history_item_ids": history,
        "target_item_id": target, "query_item_id": query,
        "candidate_item_ids": candidates, "candidate_titles": [index.title(i) for i in candidates],
        "positive_item_ids": [target], "negative_item_ids": [negative],
        "images": paths, "missing_image_item_ids": missing,
    }
    common["sample_id"] = _fingerprint([dataset, split, hit, common, user, chosen, rejected])
    return (
        {**common, "messages": [user, answer]},
        {**common, "messages": [user], "chosen": answer,
         "rejected": {"role": "assistant", "content": rejected}},
    )


def _atomic_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp",
        ) as target:
            temporary = Path(target.name)
            json.dump(value, target, ensure_ascii=False, separators=(",", ":"))
            target.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass
class _Job:
    split: str
    hit: int
    sft: Path
    dpo: Path
    manifest: Path
    inputs: dict[str, Any]

    def check(self, force: bool, validate_only: bool) -> dict | None:
        paths = (self.sft, self.dpo, self.manifest)
        if validate_only:
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(f"Required prepared file missing: {path}")
        if force or not any(p.exists() for p in paths):
            return None
        if all(p.is_file() for p in paths):
            cached = json.loads(self.manifest.read_text(encoding="utf-8"))
            if (isinstance(cached, dict) and isinstance(cached.get("report"), dict)
                    and cached.get("inputs") == self.inputs and cached.get("outputs") == self.outputs()):
                return dict(cached["report"], reused=True)
        raise FileExistsError(f"Stale or incomplete data for {self.dpo}. Review inputs and rebuild with --force.")

    def outputs(self) -> dict:
        return {"sft": _file_info(self.sft), "dpo": _file_info(self.dpo)}

    def run(self, rows: Rows, index: TitleIndex, images: dict[int, str]) -> dict:
        sft, dpo = [], []
        counts: Counter = Counter()
        for i, (user, sequence) in enumerate(rows):
            if len(sequence) < 6:
                counts["short_sequence"] += 1
                continue
            if any(it not in index.titles for it in sequence[-6:]):
                counts["missing_title"] += 1
                continue
            try:
                sample, pair = build_example(
                    dataset=self.inputs["dataset"], split=self.split, hit=self.hit, seed=self.inputs["seed"],
                    user_id=user, sequence=sequence, source_index=i, index=index, images=images,
                )
            except ValueError as error:
                raise ValueError(f"{self.split} user {user}: {error}") from error
            sft.append(sample)
            dpo.append(pair)
            counts["missing_history_images"] += len(sample["missing_image_item_ids"])
            if self.hit == 1:
                counts[pair["chosen"]["content"]] += 1
        if not sft:
            raise ValueError(f"No usable {self.split} samples after filtering: {dict(counts)}")
        _atomic_write(self.sft, sft)
        _atomic_write(self.dpo, dpo)
        report = {
            "split": self.split, "hit": self.hit, "seed": self.inputs["seed"],
            "chronology": self.inputs["chronology"], "users": len(rows), "samples": len(sft),
            "invalid_titles": index.invalid, "counts": dict(counts), "sft": str(self.sft),
            "output": str(self.dpo), "manifest": str(self.manifest), "reused": False,
        }
        _atomic_write(self.manifest, {"inputs": self.inputs, "outputs": self.outputs(), "report": report})
        return report


def prepare_data(
    *, dataset: str, repo_root: Path | str, splits: Sequence[str] = SPLITS, hits: Sequence[int] = (1, 3),
    seed: int = 2025, force: bool = False, interactions: Path | None = None,
    data_dir: Path | None = None, titles: Path | None = None, images: Path | None = None,
    tsv: Path | None = None, output: Path | None = None, sft_output: Path | None = None,
    validate_only: bool = False,
) -> list[dict]:
    """Prepare selected task/split pairs, validating source and output fingerprints on reuse."""
    if validate_only and force:
        raise ValueError("validate_only cannot be used with force")
    if dataset not in DATASETS or not splits or not hits or set(splits) - set(SPLITS) or set(hits) - {1, 3}:
        raise ValueError("Invalid dataset, split or hit")
    if dataset == "netflix" and interactions is None:
        raise ValueError("Netflix TSV sequences follow item IDs. Supply --interactions with real timestamps.")
    if tsv and (interactions or len(splits) != 1):
        raise ValueError("--tsv replaces one preassigned split and cannot be combined with --interactions")
    if (output or sft_output) and len(splits) * len(hits) != 1:
        raise ValueError("Custom output paths require a single split and task")
    root = Path(repo_root).resolve()
    source = Path(data_dir or root / "data" / dataset).resolve()
    target = root / "artifacts" / "hanorec" / dataset
    titles = Path(titles or source / f"{dataset.capitalize()}_titles.csv").resolve()
    images = Path(images or source / "images").resolve()
    paths = {name: source / f"{name}.tsv" for name in SPLITS}
    if tsv:
        paths[splits[0]] = Path(tsv).resolve()
    files = {"events": Path(interactions).resolve()} if interactions else paths
    image_paths, image_info = _image_inventory(images)
    shared = {
        "version": VERSION, "dataset": dataset, "seed": seed,
        "chronology": "timestamp" if interactions else "provided_order_unverified",
        "sources": {name: _file_info(path) for name, path in files.items()},
        "titles": _file_info(titles), "images": image_info,
    }
    jobs = []
    protected = {titles, *files.values()}
    for split in splits:
        for hit in hits:
            sft = Path(sft_output or target / f"{split}-mllm_sft_{hit}.json").resolve()
            dpo = Path(output or target / f"{split}-mllm_dpo_{hit}.json").resolve()
            manifest = dpo.with_suffix(".manifest.json")
            for path in (sft, dpo, manifest):
                if path in protected or path.is_relative_to(source) or path.is_relative_to(images):
                    raise ValueError(f"Unsafe output collision with source data or another artifact: {path}")
                protected.add(path)
            jobs.append(_Job(split, hit, sft, dpo, manifest, dict(shared, split=split, hit=hit)))
    cached = [job.check(force, validate_only) for job in jobs]
    if all(cached):
        return [info for info in cached if info]
    rows = chronological_splits(files["events"], seed) if interactions else read_splits(paths)
    index = TitleIndex.from_csv(titles)
    return [
        info or job.run(rows[job.split], index, image_paths)
        for job, info in zip(jobs, cached, strict=True)
    ]
