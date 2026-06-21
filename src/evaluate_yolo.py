"""Evaluate a YOLO detector.

目的:
    学習済み YOLO モデルを検証データで評価し、mAP, Precision, Recall を出力する。

想定入力:
    - configs/default.yaml
    - 学習済み YOLO weight
    - YOLO 形式の検証データ

想定出力:
    - outputs/metrics.csv
    - 評価ログ
    - 後続の slice analysis で使う予測結果

TODO:
    - config 読み込み
    - 評価対象 weight の指定
    - ultralytics YOLO validation の実行
    - metrics.csv の保存
    - 評価条件を implementation note に転記できる形で出力

現段階では推論、評価、重み読み込みは行わない。
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO 評価スクリプトの雛形。")
    parser.add_argument("--config", default="configs/default.yaml", help="設定ファイルのパス")
    parser.add_argument("--weights", default=None, help="評価対象 weight のパス")
    parser.add_argument("--split", default="val", choices=["val", "sample"], help="評価対象 split")
    return parser


def load_eval_config() -> None:
    """TODO: 評価設定を読み込む。"""
    pass


def run_validation() -> None:
    """TODO: YOLO validation を実行する。"""
    pass


def write_metrics_csv() -> None:
    """TODO: 評価指標を CSV に保存する。"""
    pass


def main() -> int:
    args = build_parser().parse_args()
    print("TODO: YOLO evaluation is not implemented yet.")
    print(f"config: {args.config}")
    print(f"weights: {args.weights}")
    print(f"split: {args.split}")
    print("No evaluation was executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
