# Project Plan

## 今後の作業順序

1. リポジトリ骨組みを整備する
2. BDD100K detection のデータ構成を確認する
3. annotation 変換処理を実装する
4. 小規模データで smoke test を実行する
5. quick train を実行する
6. main train を実行する
7. 評価と slice analysis を行う
8. 失敗例を可視化する
9. ノートを作成する
10. 提出前確認を行う

## Smoke Test

- 目的: データ変換、学習スクリプト、評価スクリプトが最小構成で動くことを確認する。
- データ規模: 数十枚程度。
- 学習 epoch: 1 epoch。
- 確認項目:
  - データパスが正しい
  - ラベル形式が YOLO 形式として読める
  - 学習コマンドが起動する
  - 評価出力の保存先が正しい

## Quick Train

- 目的: 小規模だが smoke test より実験らしい設定で挙動を見る。
- データ規模: サンプルまたは制限付き training subset。
- 学習 epoch: 5 epoch 程度。
- 確認項目:
  - loss の推移
  - 検証指標の出力
  - 予測画像の保存
  - 明らかなラベル不整合の有無

## Main Train

- 目的: 提出用の主結果を作成する。
- 前提: smoke test と quick train が完了していること。
- 確認項目:
  - 設定ファイルの保存
  - 実行コマンドの記録
  - 学習済み重みを git に追加しない
  - 実行時間と計算資源の記録

## 評価

- 全体指標:
  - mAP@0.5
  - mAP@0.5:0.95
  - Precision
  - Recall
- 条件別分析:
  - クラス別
  - 昼夜別
  - 天候別
  - 小物体別
- 出力予定:
  - `outputs/metrics.csv`
  - `outputs/slice_metrics.csv`
  - `outputs/failure_cases/`

## ノート作成

- `notes/implementation_note.md` に実装、実験、評価、失敗分析を記録する。
- `notes/literature_survey.md` に BEVFormer を中心とした関連調査を記録する。
- 実行していない結果は書かない。

## 提出前確認

- `git status` で不要なファイルが含まれていないことを確認する。
- `data/raw/`, `data/processed/`, `data/samples/`, `outputs/` が git 管理対象外であることを確認する。
- README の手順と実際のファイル構成が一致していることを確認する。
- 実験結果がある場合は、実行コマンドと設定をノートに記録する。
- 提出用 commit を作成する。
