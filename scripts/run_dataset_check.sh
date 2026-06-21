#!/usr/bin/env bash
set -euo pipefail

echo "[dataset-check] Running the lightweight dummy-data checks."
echo "[dataset-check] This does not download BDD100K, train YOLO, or run inference."

python -m pytest tests/test_bdd100k_conversion.py -q

# Example commands for real local BDD100K data after the dataset is prepared:
# python src/convert_bdd100k_to_yolo.py \
#   --config configs/default.yaml \
#   --split train \
#   --annotation-json data/raw/bdd100k/labels/det_20/det_train.json \
#   --image-dir data/raw/bdd100k/images/100k/train \
#   --output-dir data/processed/bdd100k_yolo \
#   --link-mode symlink \
#   --limit 100 \
#   --visualize-n 5
#
# python src/check_dataset.py \
#   --config configs/default.yaml \
#   --dataset-dir data/processed/bdd100k_yolo \
#   --split train \
#   --visualize-n 10
