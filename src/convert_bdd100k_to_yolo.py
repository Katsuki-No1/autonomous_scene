"""Convert BDD100K detection annotations to YOLO format.

目的:
    BDD100K detection の JSON annotation を YOLO 形式の label txt に変換する。

想定入力:
    - configs/default.yaml
    - BDD100K detection JSON
    - 対応する画像ディレクトリ

想定出力:
    - data/processed/bdd100k_yolo/images/
    - data/processed/bdd100k_yolo/labels/
    - data/processed/bdd100k_yolo/dataset.yaml

TODO:
    - config 読み込み
    - BDD100K JSON の parse
    - class id mapping の作成
    - bbox を YOLO の normalized xywh へ変換
    - train/val split ごとの label 書き出し
    - 小規模 sample での smoke test

現段階では重い処理、外部ダウンロード、実データ変換は行わない。
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BDD100K detection annotation を YOLO 形式へ変換する雛形。"
    )
    parser.add_argument("--config", default="configs/default.yaml", help="設定ファイルのパス")
    parser.add_argument("--split", default="train", choices=["train", "val", "sample"], help="変換対象 split")
    parser.add_argument("--limit", type=int, default=None, help="変換する画像数の上限")
    parser.add_argument("--dry-run", action="store_true", help="変換予定だけを表示する")
    return parser


def load_bdd100k_annotations() -> None:
    """TODO: BDD100K detection JSON を読み込む。"""
    pass


def convert_bbox_to_yolo() -> None:
    """TODO: BDD100K bbox を YOLO normalized xywh に変換する。"""
    pass


def write_yolo_labels() -> None:
    """TODO: YOLO label txt と dataset.yaml を書き出す。"""
    pass


def main() -> int:
    args = build_parser().parse_args()
    print("TODO: BDD100K to YOLO conversion is not implemented yet.")
    print(f"config: {args.config}")
    print(f"split: {args.split}")
    print(f"limit: {args.limit}")
    print(f"dry_run: {args.dry_run}")
    print("No files were converted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
