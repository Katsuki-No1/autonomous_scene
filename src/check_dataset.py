"""Check dataset structure and labels before training.

目的:
    学習前に画像、ラベル、class mapping、split 構成を確認する。

想定入力:
    - configs/default.yaml
    - YOLO 形式へ変換済みの小規模 sample dataset

想定出力:
    - dataset check の要約
    - 不足ファイル、空ラベル、不正 bbox の警告

TODO:
    - config 読み込み
    - 画像とラベルの対応確認
    - class id の範囲確認
    - bbox 座標の範囲確認
    - sample 数の集計
    - smoke test 前のチェック結果を表示

現段階ではファイル走査や重い検証は行わない。
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="データセット確認用スクリプトの雛形。")
    parser.add_argument("--config", default="configs/default.yaml", help="設定ファイルのパス")
    parser.add_argument("--split", default="sample", choices=["train", "val", "sample"], help="確認対象 split")
    parser.add_argument("--max-files", type=int, default=20, help="確認する最大ファイル数")
    return parser


def load_config() -> None:
    """TODO: YAML config を読み込む。"""
    pass


def check_image_label_pairs() -> None:
    """TODO: 画像とラベルの対応関係を確認する。"""
    pass


def summarize_labels() -> None:
    """TODO: クラス分布と bbox の基本統計を集計する。"""
    pass


def main() -> int:
    args = build_parser().parse_args()
    print("TODO: dataset check is not implemented yet.")
    print(f"config: {args.config}")
    print(f"split: {args.split}")
    print(f"max_files: {args.max_files}")
    print("No dataset files were scanned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
