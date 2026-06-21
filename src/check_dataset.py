"""Check YOLO dataset structure and labels before training.

This module performs lightweight local validation only. It does not train a
model, download data, or run inference.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import yaml


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class InvalidLabel:
    label_file: str
    line_number: int
    line: str
    reason: str


@dataclass
class DatasetCheckResult:
    split: str
    images_dir: Path
    labels_dir: Path
    image_count: int = 0
    label_file_count: int = 0
    empty_label_file_count: int = 0
    missing_label_file_count: int = 0
    orphan_label_file_count: int = 0
    object_count: int = 0
    invalid_labels: list[InvalidLabel] = field(default_factory=list)
    class_distribution: Counter[int] = field(default_factory=Counter)

    @property
    def invalid_label_count(self) -> int:
        return len(self.invalid_labels)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check a YOLO-format detection dataset.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--dataset-dir", default=None, help="YOLO dataset root directory.")
    parser.add_argument("--images-dir", default=None, help="Override images directory.")
    parser.add_argument("--labels-dir", default=None, help="Override labels directory.")
    parser.add_argument(
        "--split",
        default="sample",
        choices=["train", "val", "sample"],
        help="Dataset split to check.",
    )
    parser.add_argument("--max-files", type=int, default=None, help="Limit number of images to inspect.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Report output directory. Defaults to outputs.dataset_check_dir or outputs/dataset_check.",
    )
    parser.add_argument(
        "--visualize-n",
        type=int,
        default=0,
        help="Number of label-check images to write.",
    )
    return parser


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {config_path}")
    return data


def get_target_classes(config: dict[str, Any]) -> list[str]:
    classes = config.get("classes", {}).get("target", [])
    if not isinstance(classes, list) or not classes:
        raise ValueError("Config must define classes.target as a non-empty list.")
    return [str(name) for name in classes]


def resolve_dataset_dir(config: dict[str, Any], dataset_dir: str | Path | None) -> Path:
    if dataset_dir:
        return Path(dataset_dir)
    processed_dir = config.get("data", {}).get("processed_dir")
    if processed_dir is None:
        raise ValueError("Config does not define data.processed_dir")
    return Path(processed_dir)


def resolve_output_dir(config: dict[str, Any], output_dir: str | Path | None) -> Path:
    if output_dir:
        return Path(output_dir)
    return Path(config.get("outputs", {}).get("dataset_check_dir", "outputs/dataset_check"))


def find_image_files(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    paths: list[Path] = []
    for suffix in IMAGE_EXTENSIONS:
        paths.extend(images_dir.glob(f"*{suffix}"))
        paths.extend(images_dir.glob(f"*{suffix.upper()}"))
    return sorted(set(paths))


def parse_label_line(
    label_path: Path,
    line_number: int,
    line: str,
    class_count: int,
) -> tuple[int, tuple[float, float, float, float]] | InvalidLabel:
    parts = line.split()
    if len(parts) != 5:
        return InvalidLabel(str(label_path), line_number, line, "expected 5 columns")

    try:
        class_id_float = float(parts[0])
        class_id = int(class_id_float)
        values = tuple(float(value) for value in parts[1:])
    except ValueError:
        return InvalidLabel(str(label_path), line_number, line, "non-numeric value")

    if class_id_float != class_id:
        return InvalidLabel(str(label_path), line_number, line, "class id must be an integer")
    if class_id < 0 or class_id >= class_count:
        return InvalidLabel(str(label_path), line_number, line, "class id out of range")

    x_center, y_center, width, height = values
    if not all(0.0 <= value <= 1.0 for value in values):
        return InvalidLabel(str(label_path), line_number, line, "bbox values must be in [0, 1]")
    if width <= 0.0 or height <= 0.0:
        return InvalidLabel(str(label_path), line_number, line, "bbox width/height must be positive")
    if x_center - width / 2.0 < -1e-9 or x_center + width / 2.0 > 1.0 + 1e-9:
        return InvalidLabel(str(label_path), line_number, line, "bbox x extent is outside [0, 1]")
    if y_center - height / 2.0 < -1e-9 or y_center + height / 2.0 > 1.0 + 1e-9:
        return InvalidLabel(str(label_path), line_number, line, "bbox y extent is outside [0, 1]")

    return class_id, (x_center, y_center, width, height)


def inspect_label_file(
    label_path: Path,
    class_count: int,
) -> tuple[int, Counter[int], list[InvalidLabel], bool]:
    if not label_path.exists():
        return 0, Counter(), [], False

    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return 0, Counter(), [], True

    object_count = 0
    class_distribution: Counter[int] = Counter()
    invalid_labels: list[InvalidLabel] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parsed = parse_label_line(label_path, line_number, line, class_count)
        if isinstance(parsed, InvalidLabel):
            invalid_labels.append(parsed)
            continue
        class_id, _ = parsed
        object_count += 1
        class_distribution[class_id] += 1

    return object_count, class_distribution, invalid_labels, False


def check_yolo_dataset(
    dataset_dir: str | Path,
    split: str,
    class_names: list[str],
    images_dir: str | Path | None = None,
    labels_dir: str | Path | None = None,
    max_files: int | None = None,
) -> DatasetCheckResult:
    dataset_dir = Path(dataset_dir)
    resolved_images_dir = Path(images_dir) if images_dir else dataset_dir / "images" / split
    resolved_labels_dir = Path(labels_dir) if labels_dir else dataset_dir / "labels" / split

    image_files = find_image_files(resolved_images_dir)
    if max_files is not None:
        image_files = image_files[:max_files]

    label_files = sorted(resolved_labels_dir.glob("*.txt")) if resolved_labels_dir.exists() else []
    image_stems = {path.stem for path in image_files}
    label_stems = {path.stem for path in label_files}

    result = DatasetCheckResult(
        split=split,
        images_dir=resolved_images_dir,
        labels_dir=resolved_labels_dir,
        image_count=len(image_files),
        label_file_count=len(label_files),
        missing_label_file_count=len(image_stems - label_stems),
        orphan_label_file_count=len(label_stems - image_stems),
    )

    for image_path in image_files:
        label_path = resolved_labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        object_count, class_distribution, invalid_labels, is_empty = inspect_label_file(
            label_path, len(class_names)
        )
        result.object_count += object_count
        result.class_distribution.update(class_distribution)
        result.invalid_labels.extend(invalid_labels)
        if is_empty:
            result.empty_label_file_count += 1

    return result


def write_markdown_report(
    result: DatasetCheckResult,
    class_names: list[str],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Dataset Check Report",
        "",
        "## Summary",
        "",
        "| Item | Value |",
        "| --- | ---: |",
        f"| split | {result.split} |",
        f"| images | {result.image_count} |",
        f"| label files | {result.label_file_count} |",
        f"| objects | {result.object_count} |",
        f"| empty label files | {result.empty_label_file_count} |",
        f"| missing label files | {result.missing_label_file_count} |",
        f"| orphan label files | {result.orphan_label_file_count} |",
        f"| invalid labels | {result.invalid_label_count} |",
        "",
        "## Class Distribution",
        "",
        "| class_id | class_name | count |",
        "| ---: | --- | ---: |",
    ]
    for class_id, class_name in enumerate(class_names):
        lines.append(f"| {class_id} | {class_name} | {result.class_distribution.get(class_id, 0)} |")

    lines.extend(["", "## Invalid Labels", ""])
    if not result.invalid_labels:
        lines.append("No invalid labels were found.")
    else:
        lines.extend(["| label_file | line_number | reason | line |", "| --- | ---: | --- | --- |"])
        for invalid in result.invalid_labels:
            escaped_line = invalid.line.replace("|", "\\|")
            lines.append(
                f"| {invalid.label_file} | {invalid.line_number} | {invalid.reason} | {escaped_line} |"
            )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_csv(result: DatasetCheckResult, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "split": result.split,
        "images": result.image_count,
        "label_files": result.label_file_count,
        "objects": result.object_count,
        "empty_label_files": result.empty_label_file_count,
        "missing_label_files": result.missing_label_file_count,
        "orphan_label_files": result.orphan_label_file_count,
        "invalid_labels": result.invalid_label_count,
    }
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def write_invalid_labels_csv(invalid_labels: list[InvalidLabel], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label_file", "line_number", "reason", "line"])
        writer.writeheader()
        for invalid in invalid_labels:
            writer.writerow(
                {
                    "label_file": invalid.label_file,
                    "line_number": invalid.line_number,
                    "reason": invalid.reason,
                    "line": invalid.line,
                }
            )


def write_class_distribution_csv(
    result: DatasetCheckResult,
    class_names: list[str],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class_id", "class_name", "count"])
        writer.writeheader()
        for class_id, class_name in enumerate(class_names):
            writer.writerow(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "count": result.class_distribution.get(class_id, 0),
                }
            )


def yolo_to_pixel_box(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    x1 = int(round((x_center - width / 2.0) * image_width))
    y1 = int(round((y_center - height / 2.0) * image_height))
    x2 = int(round((x_center + width / 2.0) * image_width))
    y2 = int(round((y_center + height / 2.0) * image_height))
    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))
    x2 = max(0, min(x2, image_width - 1))
    y2 = max(0, min(y2, image_height - 1))
    return x1, y1, x2, y2


def visualize_labeled_image(
    image_path: str | Path,
    label_path: str | Path,
    output_path: str | Path,
    class_names: list[str],
) -> None:
    image_path = Path(image_path)
    label_path = Path(label_path)
    output_path = Path(output_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    image_height, image_width = image.shape[:2]
    if label_path.exists() and label_path.read_text(encoding="utf-8").strip():
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            parsed = parse_label_line(label_path, line_number, line, len(class_names))
            if isinstance(parsed, InvalidLabel):
                continue
            class_id, (x_center, y_center, width, height) = parsed
            x1, y1, x2, y2 = yolo_to_pixel_box(
                x_center, y_center, width, height, image_width, image_height
            )
            class_name = class_names[class_id]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                image,
                class_name,
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
    else:
        cv2.putText(
            image,
            "no labels",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise ValueError(f"Failed to write visualization: {output_path}")


def visualize_dataset_samples(
    images_dir: str | Path,
    labels_dir: str | Path,
    output_dir: str | Path,
    class_names: list[str],
    limit: int,
) -> list[Path]:
    if limit <= 0:
        return []

    images = find_image_files(Path(images_dir))[:limit]
    output_dir = Path(output_dir)
    written: list[Path] = []
    for image_path in images:
        label_path = Path(labels_dir) / f"{image_path.stem}.txt"
        output_path = output_dir / f"{image_path.stem}.jpg"
        visualize_labeled_image(image_path, label_path, output_path, class_names)
        written.append(output_path)
    return written


def save_reports(
    result: DatasetCheckResult,
    class_names: list[str],
    output_dir: str | Path,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    paths = {
        "markdown": output_dir / "dataset_check_report.md",
        "summary_csv": output_dir / "dataset_check_summary.csv",
        "invalid_labels_csv": output_dir / "invalid_labels.csv",
        "class_distribution_csv": output_dir / "class_distribution.csv",
    }
    write_markdown_report(result, class_names, paths["markdown"])
    write_summary_csv(result, paths["summary_csv"])
    write_invalid_labels_csv(result.invalid_labels, paths["invalid_labels_csv"])
    write_class_distribution_csv(result, class_names, paths["class_distribution_csv"])
    return paths


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    class_names = get_target_classes(config)
    dataset_dir = resolve_dataset_dir(config, args.dataset_dir)
    output_dir = resolve_output_dir(config, args.output_dir)

    images_dir = Path(args.images_dir) if args.images_dir else dataset_dir / "images" / args.split
    labels_dir = Path(args.labels_dir) if args.labels_dir else dataset_dir / "labels" / args.split
    result = check_yolo_dataset(
        dataset_dir=dataset_dir,
        split=args.split,
        class_names=class_names,
        images_dir=images_dir,
        labels_dir=labels_dir,
        max_files=args.max_files,
    )
    report_paths = save_reports(result, class_names, output_dir)
    visualization_paths = visualize_dataset_samples(
        images_dir,
        labels_dir,
        output_dir / "visualizations",
        class_names,
        args.visualize_n,
    )

    print("dataset_check_summary:")
    print(f"  split: {result.split}")
    print(f"  images: {result.image_count}")
    print(f"  label_files: {result.label_file_count}")
    print(f"  objects: {result.object_count}")
    print(f"  empty_label_files: {result.empty_label_file_count}")
    print(f"  missing_label_files: {result.missing_label_file_count}")
    print(f"  orphan_label_files: {result.orphan_label_file_count}")
    print(f"  invalid_labels: {result.invalid_label_count}")
    print("reports:")
    for path in report_paths.values():
        print(f"  {path}")
    if visualization_paths:
        print("visualizations:")
        for path in visualization_paths:
            print(f"  {path}")
    return 1 if result.invalid_label_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
