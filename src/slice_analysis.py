"""Analyze detection metrics by condition slices.

目的:
    全体指標だけでなく、クラス、昼夜、天候、小物体などの条件別性能を分析する。

想定入力:
    - outputs/metrics.csv
    - 予測結果
    - BDD100K の属性情報

想定出力:
    - outputs/slice_metrics.csv
    - 条件別の要約

TODO:
    - 予測結果と ground truth の読み込み
    - BDD100K attributes の読み込み
    - class 別評価
    - time_of_day 別評価
    - weather 別評価
    - small object 評価
    - slice_metrics.csv の保存

現段階では評価計算やファイル集計は行わない。
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="条件別評価スクリプトの雛形。")
    parser.add_argument("--config", default="configs/default.yaml", help="設定ファイルのパス")
    parser.add_argument(
        "--slice",
        default="all",
        choices=["all", "class", "time_of_day", "weather", "small_objects"],
        help="分析対象 slice",
    )
    return parser


def load_predictions() -> None:
    """TODO: 予測結果を読み込む。"""
    pass


def compute_slice_metrics() -> None:
    """TODO: slice 別の precision/recall/mAP を計算する。"""
    pass


def write_slice_metrics() -> None:
    """TODO: slice_metrics.csv を保存する。"""
    pass


def main() -> int:
    args = build_parser().parse_args()
    print("TODO: slice analysis is not implemented yet.")
    print(f"config: {args.config}")
    print(f"slice: {args.slice}")
    print("No slice metrics were computed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
