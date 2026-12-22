#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
exec "${PYTHON:-python}" "$root/main_mllm.py" --do-train --training-mode sft "$@"
