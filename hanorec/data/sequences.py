"""Sequence input. Preserve published users, or split real timestamped events."""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

SPLITS = ("train", "val", "test")
DATASETS = ("microlens", "movielens", "netflix")
Rows = list[tuple[int, list[int]]]


def read_splits(paths: dict[str, Path]) -> dict[str, Rows]:
    """Validate every partition even when preparing just one split."""
    membership: dict[int, str] = {}
    result: dict[str, Rows] = {name: [] for name in SPLITS}
    for name, split in result.items():
        path = paths[name]
        with path.open(encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, 1):
                try:
                    raw_user, raw_sequence = line.rstrip("\r\n").split("\t")
                    user = int(raw_user)
                    sequence = list(map(int, raw_sequence.split()))
                    if not sequence:
                        raise ValueError("empty sequence")
                except ValueError as error:
                    raise ValueError(f"{path}:{line_no}: expected a user and sequence separated by a tab") from error
                if user in membership:
                    raise ValueError(f"Repeated user {user} in {membership[user]} and {name}")
                membership[user] = name
                split.append((user, sequence))
    return result


def _timestamp(value: str) -> tuple[str, Decimal | datetime]:
    try:
        number = Decimal(value)
    except InvalidOperation:
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if instant.tzinfo is not None:
            return "offset", instant.astimezone(timezone.utc)
        return "local", instant
    if not number.is_finite():
        raise ValueError("timestamp must be finite")
    return "numeric", number


def chronological_splits(path: Path, seed: int) -> dict[str, Rows]:
    """Read event CSV/TSV with user,item,timestamp. Never infer order from item IDs."""
    events: dict[int, dict[Decimal | datetime, int]] = defaultdict(dict)
    time_type = None
    with path.open(encoding="utf-8-sig", newline="") as handle:
        delimiter = "\t" if "\t" in handle.readline() else ","
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        columns = set(reader.fieldnames or ())
        user_key = "user" if "user" in columns else "user_id"
        item_key = "item" if "item" in columns else "item_id"
        if not {user_key, item_key, "timestamp"} <= columns:
            raise ValueError(f"{path}: need user,item,timestamp columns with original interaction times")
        for i, row in enumerate(reader, 2):
            try:
                user = int(row[user_key])
                item = int(row[item_key])
                kind, instant = _timestamp((row["timestamp"] or "").strip())
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{i}: invalid user, item or timestamp") from error
            if time_type is not None and kind != time_type:
                raise ValueError(f"{path}:{i}: mixed timestamp formats or timezone conventions")
            time_type = kind
            if instant in events[user]:
                raise ValueError(f"{path}:{i}: tied timestamp for user {user}. Supply finer-grained times.")
            events[user][instant] = item

    users = sorted(events)
    random.Random(f"{seed}:split").shuffle(users)
    n = len(users)
    if n < 10:
        raise ValueError("An 8:1:1 split needs at least 10 users")
    boundaries = (0, 8*n//10, 9*n//10, n)
    return {
        name: [
            (u, [item for _, item in sorted(events[u].items())])
            for u in users[boundaries[index]:boundaries[index + 1]]
        ]
        for index, name in enumerate(SPLITS)
    }
