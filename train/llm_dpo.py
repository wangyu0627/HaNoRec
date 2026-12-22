from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hanorec.cli.run import main


if __name__ == "__main__":
    main([*sys.argv[1:], "--do-train", "--training-mode", "dpo"], text_only=True)
