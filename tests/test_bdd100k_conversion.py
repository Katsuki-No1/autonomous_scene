from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.check_dataset import check_yolo_dataset, save_reports, visualize_dataset_samples
from src.convert_bdd100k_to_yolo import convert_dataset


def write_image(path: Path, width: int = 100, height: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (32, 32, 32)
    assert cv2.imwrite(str(path), image)


def write_config(path: Path, raw_dir: Path, output_dir: Path, annotation_json: Path) -> None:
    config = {
        "data": {
            "processed_dir": str(output_dir),
            "images": {"sample": str(raw_dir)},
            "annotations": {"sample": str(annotation_json)},
        },
        "classes": {
            "target": ["pedestrian", "car", "traffic light"],
            "aliases": {"person": "pedestrian"},
        },
        "outputs": {"dataset_check_dir": str(output_dir / "dataset_check")},
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


@pytest.fixture()
def dummy_bdd100k(tmp_path: Path) -> dict[str, Path]:
    image_dir = tmp_path / "raw_images"
    output_dir = tmp_path / "processed"
    annotation_json = tmp_path / "labels.json"
    config_path = tmp_path / "config.yaml"

    for name in ["0001.jpg", "0002.jpg", "0003.jpg"]:
        write_image(image_dir / name)

    labels = [
        {
            "name": "0001.jpg",
            "attributes": {"timeofday": "daytime", "weather": "clear", "scene": "city street"},
            "labels": [
                {"category": "car", "box2d": {"x1": 10, "y1": 20, "x2": 50, "y2": 60}},
                {"category": "person", "box2d": {"x1": 60, "y1": 10, "x2": 80, "y2": 50}},
                {
                    "category": "traffic light",
                    "box2d": {"x1": 0, "y1": 0, "x2": 10, "y2": 20},
                },
            ],
        },
        {
            "name": "0002.jpg",
            "attributes": {"timeofday": "night", "weather": "rainy", "scene": "highway"},
            "labels": [
                {"category": "car", "box2d": {"x1": -10, "y1": 0, "x2": 30, "y2": 100}},
                {"category": "dog", "box2d": {"x1": 10, "y1": 10, "x2": 20, "y2": 20}},
            ],
        },
        {
            "name": "0003.jpg",
            "attributes": {"timeofday": "dawn/dusk", "weather": "foggy", "scene": "residential"},
            "labels": [
                {"category": "car", "box2d": {"x1": 20, "y1": 20, "x2": 20, "y2": 40}},
            ],
        },
    ]
    annotation_json.write_text(json.dumps(labels), encoding="utf-8")
    write_config(config_path, image_dir, output_dir, annotation_json)
    return {
        "config": config_path,
        "image_dir": image_dir,
        "annotation_json": annotation_json,
        "output_dir": output_dir,
    }


def read_label_rows(path: Path) -> list[list[float]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rows.append([float(value) for value in line.split()])
    return rows


def test_convert_bdd100k_to_yolo_normalizes_clips_and_filters(dummy_bdd100k: dict[str, Path]) -> None:
    stats = convert_dataset(
        config_path=dummy_bdd100k["config"],
        split="sample",
        annotation_json=dummy_bdd100k["annotation_json"],
        image_dir=dummy_bdd100k["image_dir"],
        output_dir=dummy_bdd100k["output_dir"],
        link_mode="copy",
        visualize_n=1,
    )

    labels_dir = dummy_bdd100k["output_dir"] / "labels" / "sample"
    rows_0001 = read_label_rows(labels_dir / "0001.txt")
    rows_0002 = read_label_rows(labels_dir / "0002.txt")

    assert stats.images_converted == 3
    assert stats.labels_written == 4
    assert stats.empty_label_files == 1
    assert stats.skipped_unknown_classes == 1
    assert stats.skipped_invalid_boxes == 1

    assert rows_0001[0] == pytest.approx([1, 0.300000, 0.500000, 0.400000, 0.500000])
    assert rows_0001[1] == pytest.approx([0, 0.700000, 0.375000, 0.200000, 0.500000])
    assert rows_0001[2] == pytest.approx([2, 0.050000, 0.125000, 0.100000, 0.250000])
    assert rows_0002[0] == pytest.approx([1, 0.150000, 0.500000, 0.300000, 1.000000])
    assert (labels_dir / "0003.txt").read_text(encoding="utf-8") == ""

    metadata = [
        json.loads(line)
        for line in (dummy_bdd100k["output_dir"] / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert metadata[0]["timeofday"] == "daytime"
    assert metadata[1]["weather"] == "rainy"
    assert metadata[2]["scene"] == "residential"
    assert (dummy_bdd100k["output_dir"] / "visualizations" / "sample" / "0001.jpg").exists()


def test_check_dataset_reports_counts_and_writes_reports(dummy_bdd100k: dict[str, Path]) -> None:
    convert_dataset(
        config_path=dummy_bdd100k["config"],
        split="sample",
        annotation_json=dummy_bdd100k["annotation_json"],
        image_dir=dummy_bdd100k["image_dir"],
        output_dir=dummy_bdd100k["output_dir"],
        link_mode="copy",
    )

    class_names = ["pedestrian", "car", "traffic light"]
    result = check_yolo_dataset(
        dataset_dir=dummy_bdd100k["output_dir"],
        split="sample",
        class_names=class_names,
    )
    report_paths = save_reports(result, class_names, dummy_bdd100k["output_dir"] / "dataset_check")
    visualization_paths = visualize_dataset_samples(
        dummy_bdd100k["output_dir"] / "images" / "sample",
        dummy_bdd100k["output_dir"] / "labels" / "sample",
        dummy_bdd100k["output_dir"] / "dataset_check" / "visualizations",
        class_names,
        limit=2,
    )

    assert result.image_count == 3
    assert result.label_file_count == 3
    assert result.empty_label_file_count == 1
    assert result.object_count == 4
    assert result.invalid_label_count == 0
    assert result.class_distribution[0] == 1
    assert result.class_distribution[1] == 2
    assert result.class_distribution[2] == 1
    assert report_paths["markdown"].exists()
    assert report_paths["summary_csv"].exists()
    assert report_paths["invalid_labels_csv"].exists()
    assert len(visualization_paths) == 2


def test_check_dataset_detects_invalid_label(dummy_bdd100k: dict[str, Path]) -> None:
    convert_dataset(
        config_path=dummy_bdd100k["config"],
        split="sample",
        annotation_json=dummy_bdd100k["annotation_json"],
        image_dir=dummy_bdd100k["image_dir"],
        output_dir=dummy_bdd100k["output_dir"],
        link_mode="copy",
    )
    label_path = dummy_bdd100k["output_dir"] / "labels" / "sample" / "0001.txt"
    label_path.write_text("1 1.200000 0.500000 0.400000 0.500000\n", encoding="utf-8")

    result = check_yolo_dataset(
        dataset_dir=dummy_bdd100k["output_dir"],
        split="sample",
        class_names=["pedestrian", "car", "traffic light"],
    )

    assert result.invalid_label_count == 1
    assert result.invalid_labels[0].reason == "bbox values must be in [0, 1]"
