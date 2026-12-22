"""Compatibility exports. All tasks read the same deterministic ID-based data."""
from hanorec.data.preference import TitleIndex, build_example, prepare_data
from hanorec.data.sequences import chronological_splits, read_splits

__all__ = ["TitleIndex", "build_example", "prepare_data", "chronological_splits", "read_splits"]
