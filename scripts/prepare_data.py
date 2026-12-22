"""Build both tasks and all partitions. Call from the repository root."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hanorec.cli.build_preferences import main

    main(all_tasks=True)
