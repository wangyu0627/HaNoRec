"""Rebuild SFT and DPO from TSV or real timestamped events, with a shared candidate list."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hanorec.data.preference import prepare_data
from hanorec.data.sequences import DATASETS, SPLITS


def main(*, all_tasks: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--split", choices=SPLITS, default=None if all_tasks else "train")
    parser.add_argument("--hit", type=int, choices=[1, 3], required=not all_tasks)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-dir", type=Path, help="Override data/<dataset>/")
    parser.add_argument("--titles", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--tsv", type=Path, help="Override --split while checking all three user partitions")
    parser.add_argument("--interactions", type=Path, help="CSV/TSV with user,item,timestamp. Required for Netflix.")
    parser.add_argument("--output", type=Path, help="Custom DPO JSON for one split/task")
    parser.add_argument("--sft-output", type=Path, help="Custom SFT JSON for one split/task")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Check data and manifests without writing")
    args = vars(parser.parse_args())
    split, hit = args.pop("split"), args.pop("hit")
    try:
        reports = prepare_data(
            splits=(split,) if split else SPLITS, hits=(hit,) if hit else (1, 3), **args
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(reports if all_tasks else reports[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
