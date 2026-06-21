"""Visualize predictions and failure cases.

目的:
    推論結果と ground truth を画像上に描画し、失敗例分析に使う可視化を作成する。

想定入力:
    - 検証画像
    - ground truth labels
    - model predictions
    - slice analysis の結果

想定出力:
    - outputs/predictions/
    - outputs/failure_cases/

TODO:
    - 画像読み込み
    - ground truth bbox の描画
    - prediction bbox の描画
    - 見逃し、誤検出、クラス間違いの分類
    - 代表的な失敗例の保存

現段階では画像読み込み、推論、描画、保存は行わない。
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="予測可視化スクリプトの雛形。")
    parser.add_argument("--config", default="configs/default.yaml", help="設定ファイルのパス")
    parser.add_argument("--max-images", type=int, default=20, help="可視化する最大画像数")
    parser.add_argument(
        "--mode",
        default="failure_cases",
        choices=["predictions", "failure_cases"],
        help="可視化モード",
    )
    return parser


def load_visualization_inputs() -> None:
    """TODO: 画像、正解、予測結果を読み込む。"""
    pass


def draw_boxes() -> None:
    """TODO: bbox と label を画像へ描画する。"""
    pass


def save_visualizations() -> None:
    """TODO: 可視化画像を outputs に保存する。"""
    pass


def main() -> int:
    args = build_parser().parse_args()
    print("TODO: prediction visualization is not implemented yet.")
    print(f"config: {args.config}")
    print(f"max_images: {args.max_images}")
    print(f"mode: {args.mode}")
    print("No images were loaded or written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
