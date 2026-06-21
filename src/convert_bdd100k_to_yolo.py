"""Convert BDD100K detection annotations to YOLO format.

The converter is intentionally limited to local files. It does not download
BDD100K, install packages, train models, or run inference.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import yaml


LOGGER = logging.getLogger(__name__)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class ConversionStats:
    images_seen: int = 0
    images_converted: int = 0
    labels_written: int = 0
    empty_label_files: int = 0
    skipped_missing_images: int = 0
    skipped_unknown_classes: int = 0
    skipped_invalid_boxes: int = 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert BDD100K detection annotation JSON to YOLO format."
    )
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "val", "sample"],
        help="Dataset split to convert.",
    )
    parser.add_argument("--annotation-json", default=None, help="BDD100K detection label JSON.")
    parser.add_argument("--image-dir", default=None, help="Directory containing source images.")
    parser.add_argument("--output-dir", default=None, help="Output YOLO dataset root.")
    parser.add_argument(
        "--link-mode",
        default="symlink",
        choices=["symlink", "copy", "none"],
        help="How to place images in the YOLO dataset.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of frames to convert.")
    parser.add_argument(
        "--visualize-n",
        type=int,
        default=0,
        help="Number of converted images to visualize for label checking.",
    )
    parser.add_argument("--metadata-file", default=None, help="Path to metadata JSONL output.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files.")
    parser.add_argument("--dry-run", action="store_true", help="Show resolved paths without converting.")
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


def get_class_aliases(config: dict[str, Any]) -> dict[str, str]:
    aliases = config.get("classes", {}).get("aliases", {}) or {}
    if not isinstance(aliases, dict):
        raise ValueError("classes.aliases must be a mapping when provided.")
    return {str(k).strip().lower(): str(v).strip() for k, v in aliases.items()}


def build_class_lookup(
    target_classes: list[str], aliases: dict[str, str] | None = None
) -> dict[str, int]:
    class_to_id = {name: index for index, name in enumerate(target_classes)}
    lookup = {name.strip().lower(): index for name, index in class_to_id.items()}
    for alias, canonical in (aliases or {}).items():
        if canonical not in class_to_id:
            LOGGER.warning("Ignoring alias %s -> %s because target class is missing.", alias, canonical)
            continue
        lookup[alias.strip().lower()] = class_to_id[canonical]
    return lookup


def load_bdd100k_annotations(annotation_path: str | Path) -> list[dict[str, Any]]:
    with Path(annotation_path).open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("frames", "images", "annotations", "items"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    raise ValueError(f"Unsupported BDD100K annotation structure: {annotation_path}")


def resolve_path_from_config(
    config: dict[str, Any],
    section: str,
    split: str,
    default: str | None = None,
) -> Path:
    value = config.get("data", {}).get(section, {}).get(split)
    if value is None:
        if default is None:
            raise ValueError(f"Config does not define data.{section}.{split}")
        value = default
    return Path(value)


def resolve_output_dir(config: dict[str, Any], output_dir: str | None) -> Path:
    if output_dir:
        return Path(output_dir)
    value = config.get("data", {}).get("processed_dir")
    if value is None:
        raise ValueError("Config does not define data.processed_dir")
    return Path(value)


def find_image(image_dir: str | Path, image_name: str) -> Path | None:
    image_dir = Path(image_dir)
    candidate = image_dir / image_name
    if candidate.exists():
        return candidate

    stem = Path(image_name).stem
    for suffix in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def read_image_size(image_path: str | Path) -> tuple[int, int]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")
    height, width = image.shape[:2]
    return width, height


def extract_box2d(label: dict[str, Any]) -> tuple[float, float, float, float] | None:
    box = label.get("box2d") or label.get("box") or label.get("bbox")
    if box is None:
        return None

    if isinstance(box, dict):
        try:
            return float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])
        except (KeyError, TypeError, ValueError):
            return None

    if isinstance(box, (list, tuple)) and len(box) == 4:
        try:
            return float(box[0]), float(box[1]), float(box[2]), float(box[3])
        except (TypeError, ValueError):
            return None

    return None


def clip_bbox(
    box: tuple[float, float, float, float], image_width: int, image_height: int
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return None

    clipped_x1 = min(max(x1, 0.0), float(image_width))
    clipped_y1 = min(max(y1, 0.0), float(image_height))
    clipped_x2 = min(max(x2, 0.0), float(image_width))
    clipped_y2 = min(max(y2, 0.0), float(image_height))

    if clipped_x2 <= clipped_x1 or clipped_y2 <= clipped_y1:
        return None
    return clipped_x1, clipped_y1, clipped_x2, clipped_y2


def bbox_to_yolo(
    box: tuple[float, float, float, float], image_width: int, image_height: int
) -> tuple[float, float, float, float] | None:
    clipped = clip_bbox(box, image_width, image_height)
    if clipped is None:
        return None

    x1, y1, x2, y2 = clipped
    x_center = ((x1 + x2) / 2.0) / image_width
    y_center = ((y1 + y2) / 2.0) / image_height
    width = (x2 - x1) / image_width
    height = (y2 - y1) / image_height
    return x_center, y_center, width, height


def iter_frame_labels(frame: dict[str, Any]) -> Iterable[dict[str, Any]]:
    labels = frame.get("labels", [])
    if labels is None:
        return []
    if not isinstance(labels, list):
        LOGGER.warning("Skipping malformed labels field for image %s.", frame.get("name"))
        return []
    return labels


def link_or_copy_image(
    source_path: Path,
    destination_path: Path,
    link_mode: str,
    overwrite: bool = False,
) -> None:
    if link_mode == "none":
        return

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    if destination_path.exists() or destination_path.is_symlink():
        if overwrite:
            destination_path.unlink()
        else:
            return

    if link_mode == "copy":
        shutil.copy2(source_path, destination_path)
    elif link_mode == "symlink":
        os.symlink(source_path.resolve(), destination_path)
    else:
        raise ValueError(f"Unsupported link_mode: {link_mode}")


def write_dataset_yaml(output_dir: Path, target_classes: list[str]) -> Path:
    dataset_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/sample",
        "names": target_classes,
    }
    output_path = output_dir / "dataset.yaml"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dataset_yaml, f, allow_unicode=True, sort_keys=False)
    return output_path


def make_metadata_record(
    frame: dict[str, Any],
    split: str,
    image_name: str,
    label_count: int,
) -> dict[str, Any]:
    attributes = frame.get("attributes", {}) or {}
    return {
        "split": split,
        "image": image_name,
        "label_count": label_count,
        "timeofday": attributes.get("timeofday"),
        "weather": attributes.get("weather"),
        "scene": attributes.get("scene"),
    }


def convert_frame_labels(
    frame: dict[str, Any],
    class_lookup: dict[str, int],
    image_width: int,
    image_height: int,
) -> tuple[list[str], int, int]:
    yolo_lines: list[str] = []
    skipped_unknown = 0
    skipped_invalid = 0

    for label in iter_frame_labels(frame):
        category = str(label.get("category", "")).strip().lower()
        if category not in class_lookup:
            skipped_unknown += 1
            LOGGER.warning("Skipping unsupported class %r in image %s.", category, frame.get("name"))
            continue

        box = extract_box2d(label)
        if box is None:
            skipped_invalid += 1
            LOGGER.warning("Skipping label without valid box2d in image %s.", frame.get("name"))
            continue

        yolo_box = bbox_to_yolo(box, image_width, image_height)
        if yolo_box is None:
            skipped_invalid += 1
            LOGGER.warning("Skipping invalid bbox %s in image %s.", box, frame.get("name"))
            continue

        class_id = class_lookup[category]
        x_center, y_center, width, height = yolo_box
        yolo_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
        )

    return yolo_lines, skipped_unknown, skipped_invalid


def visualize_converted_labels(
    image_paths: list[Path],
    labels_dir: Path,
    output_dir: Path,
    class_names: list[str],
) -> None:
    if not image_paths:
        return
    try:
        from .check_dataset import visualize_labeled_image
    except ImportError:
        from check_dataset import visualize_labeled_image

    output_dir.mkdir(parents=True, exist_ok=True)
    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        out_path = output_dir / f"{image_path.stem}.jpg"
        visualize_labeled_image(image_path, label_path, out_path, class_names)


def convert_dataset(
    config_path: str | Path = "configs/default.yaml",
    split: str = "train",
    annotation_json: str | Path | None = None,
    image_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    link_mode: str = "symlink",
    limit: int | None = None,
    visualize_n: int = 0,
    metadata_file: str | Path | None = None,
    overwrite: bool = False,
) -> ConversionStats:
    config = load_config(config_path)
    target_classes = get_target_classes(config)
    class_lookup = build_class_lookup(target_classes, get_class_aliases(config))

    annotation_path = Path(annotation_json) if annotation_json else resolve_path_from_config(
        config, "annotations", split
    )
    image_root = Path(image_dir) if image_dir else resolve_path_from_config(config, "images", split)
    output_root = Path(output_dir) if output_dir else resolve_output_dir(config, None)
    metadata_path = Path(metadata_file) if metadata_file else output_root / "metadata.jsonl"

    frames = load_bdd100k_annotations(annotation_path)
    if limit is not None:
        frames = frames[:limit]

    images_out = output_root / "images" / split
    labels_out = output_root / "labels" / split
    labels_out.mkdir(parents=True, exist_ok=True)
    images_out.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    stats = ConversionStats(images_seen=len(frames))
    visualize_sources: list[Path] = []

    with metadata_path.open("w", encoding="utf-8") as metadata_f:
        for frame in frames:
            image_name = str(frame.get("name") or frame.get("image") or "").strip()
            if not image_name:
                stats.skipped_missing_images += 1
                LOGGER.warning("Skipping frame without image name.")
                continue

            source_image = find_image(image_root, image_name)
            if source_image is None:
                stats.skipped_missing_images += 1
                LOGGER.warning("Skipping missing image %s under %s.", image_name, image_root)
                continue

            image_width, image_height = read_image_size(source_image)
            yolo_lines, skipped_unknown, skipped_invalid = convert_frame_labels(
                frame, class_lookup, image_width, image_height
            )
            stats.skipped_unknown_classes += skipped_unknown
            stats.skipped_invalid_boxes += skipped_invalid

            destination_image = images_out / source_image.name
            label_path = labels_out / f"{source_image.stem}.txt"
            link_or_copy_image(source_image, destination_image, link_mode, overwrite)
            with label_path.open("w", encoding="utf-8") as label_f:
                if yolo_lines:
                    label_f.write("\n".join(yolo_lines) + "\n")

            if not yolo_lines:
                stats.empty_label_files += 1
            stats.images_converted += 1
            stats.labels_written += len(yolo_lines)

            metadata = make_metadata_record(frame, split, source_image.name, len(yolo_lines))
            metadata_f.write(json.dumps(metadata, ensure_ascii=False) + "\n")

            if len(visualize_sources) < visualize_n:
                visualize_sources.append(destination_image if link_mode != "none" else source_image)

    write_dataset_yaml(output_root, target_classes)
    if visualize_n > 0:
        visualize_converted_labels(
            visualize_sources,
            labels_out,
            output_root / "visualizations" / split,
            target_classes,
        )

    return stats


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    config = load_config(args.config)
    annotation_path = Path(args.annotation_json) if args.annotation_json else resolve_path_from_config(
        config, "annotations", args.split
    )
    image_root = Path(args.image_dir) if args.image_dir else resolve_path_from_config(
        config, "images", args.split
    )
    output_root = resolve_output_dir(config, args.output_dir)

    print(f"annotation_json: {annotation_path}")
    print(f"image_dir: {image_root}")
    print(f"output_dir: {output_root}")
    print(f"split: {args.split}")
    print(f"link_mode: {args.link_mode}")
    print(f"limit: {args.limit}")

    if args.dry_run:
        print("dry-run: no files were converted.")
        return 0

    stats = convert_dataset(
        config_path=args.config,
        split=args.split,
        annotation_json=annotation_path,
        image_dir=image_root,
        output_dir=output_root,
        link_mode=args.link_mode,
        limit=args.limit,
        visualize_n=args.visualize_n,
        metadata_file=args.metadata_file,
        overwrite=args.overwrite,
    )
    print("conversion_summary:")
    for key, value in stats.__dict__.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
