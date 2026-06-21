# Project Rules

このプロジェクトは、Theme 3「深層学習を活用した自動運転向けシーン理解機能の検討」の事前課題用です。

## 目的
公道走行画像に対して道路物体検出モデルを試作し、性能評価と失敗分析を行う。

## 実装方針
- タスクは自動運転の「認識」に絞る。
- 最初は 2D object detection を対象にする。
- データセットは BDD100K detection を第一候補とする。
- モデルは軽量な YOLO 系を第一候補とする。
- 評価は mAP だけでなく、Precision, Recall, クラス別評価、昼夜・天候・小物体別評価を含める。
- 本学習の前に、必ず小規模データで smoke test を行う。

## 禁止事項
- data/raw 以下の巨大データを git に追加しない。
- outputs 以下の巨大な学習済み重みや動画を git に追加しない。
- いきなり本学習を走らせない。
- 動作確認なしで複雑な機能を追加しない。
- 提出ノートに、実行していない結果を捏造しない。

## 期待する成果物
- README.md
- requirements.txt
- src/ 以下の実装コード
- configs/ 以下の設定ファイル
- outputs/metrics.csv
- outputs/slice_metrics.csv
- outputs/failure_cases/
- notes/implementation_note.md
- notes/literature_survey.md
