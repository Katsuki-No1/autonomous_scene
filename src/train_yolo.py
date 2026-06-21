"""Train a lightweight YOLO model for road object detection.

目的:
    BDD100K detection 由来の YOLO dataset を使い、軽量 YOLO 系モデルを学習する。

想定入力:
    - configs/default.yaml
    - data/processed/bdd100k_yolo/dataset.yaml
    - YOLO 事前学習重み

想定出力:
    - outputs/runs/ 以下の学習ログ
    - 学習済み重み
    - 学習時の設定記録

TODO:
    - config 読み込み
    - smoke test / quick train / main train の mode 切り替え
    - ultralytics YOLO API の呼び出し
    - 実行設定の保存
    - 学習済み重みを git 管理しない運用確認

現段階では学習、重みダウンロード、GPU 処理は行わない。
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO 学習スクリプトの雛形。")
    parser.add_argument("--config", default="configs/default.yaml", help="設定ファイルのパス")
    parser.add_argument(
        "--mode",
        default="smoke",
        choices=["smoke", "quick", "main"],
        help="学習モード",
    )
    parser.add_argument("--dry-run", action="store_true", help="学習予定だけを表示する")
    return parser


def load_training_config() -> None:
    """TODO: 学習設定を読み込む。"""
    pass


def build_yolo_model() -> None:
    """TODO: YOLO モデルを初期化する。"""
    pass


def run_training() -> None:
    """TODO: 指定 mode で学習を実行する。"""
    pass


def main() -> int:
    args = build_parser().parse_args()
    print("TODO: YOLO training is not implemented yet.")
    print(f"config: {args.config}")
    print(f"mode: {args.mode}")
    print(f"dry_run: {args.dry_run}")
    print("No training was executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
