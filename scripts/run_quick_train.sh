#!/usr/bin/env bash
set -euo pipefail

echo "[TODO] quick train script placeholder"
echo "This script currently does not train, infer, download data, or run long jobs."
echo "Planned steps:"
echo "  1. verify smoke test has completed"
echo "  2. run a short YOLO training job on a limited dataset"
echo "  3. save logs under outputs/runs"
echo "  4. keep weights out of git"
echo
echo "Example future command:"
echo "  python src/train_yolo.py --config configs/default.yaml --mode quick --dry-run"
