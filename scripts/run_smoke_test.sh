#!/usr/bin/env bash
set -euo pipefail

echo "[TODO] smoke test script placeholder"
echo "This script currently does not train, infer, download data, or run long jobs."
echo "Planned steps:"
echo "  1. check a tiny sample dataset"
echo "  2. convert a tiny sample to YOLO format"
echo "  3. run 1-epoch YOLO smoke test"
echo "  4. verify that metrics and outputs are written to the expected paths"
echo
echo "Example future command:"
echo "  python src/train_yolo.py --config configs/default.yaml --mode smoke --dry-run"
