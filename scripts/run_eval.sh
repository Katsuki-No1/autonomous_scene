#!/usr/bin/env bash
set -euo pipefail

echo "[TODO] evaluation script placeholder"
echo "This script currently does not evaluate, infer, download data, or run long jobs."
echo "Planned steps:"
echo "  1. evaluate the selected YOLO checkpoint"
echo "  2. write outputs/metrics.csv"
echo "  3. run slice analysis"
echo "  4. export failure case visualizations"
echo
echo "Example future commands:"
echo "  python src/evaluate_yolo.py --config configs/default.yaml --split val"
echo "  python src/slice_analysis.py --config configs/default.yaml --slice all"
echo "  python src/visualize_predictions.py --config configs/default.yaml --mode failure_cases"
