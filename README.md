# Autonomous Scene Understanding

Theme 3「深層学習を活用した自動運転向けシーン理解機能の検討」の事前課題用リポジトリです。

## プロジェクト目的

公道走行画像に対して道路物体検出モデルを試作し、性能評価と失敗分析を行います。対象は自動運転システム全体ではなく、カメラ画像を入力とする「認識」タスクに限定します。

初期段階では 2D object detection を扱い、車両、歩行者、信号、標識などの道路物体を検出する軽量な実験環境を作ることを目標にします。

## 課題テーマとの対応

- テーマ: Theme 3「深層学習を活用した自動運転向けシーン理解機能の検討」
- 対応範囲: 自動運転向けシーン理解のうち、画像ベースの物体検出
- 主な観点: モデル試作、性能評価、条件別分析、失敗事例の整理
- 除外範囲: 経路計画、制御、3D認識、センサフュージョン、実車制御

## 想定する実装内容

- BDD100K detection annotation を YOLO 形式へ変換する
- データセット構造とラベル内容を確認する
- 軽量 YOLO 系モデルで smoke test を行う
- 小規模 quick train を行う
- mAP, Precision, Recall を評価する
- クラス別、昼夜別、天候別、小物体別の slice analysis を行う
- 失敗例を可視化し、原因と改善案を整理する

## 想定データセット

第一候補は BDD100K detection です。巨大データは `data/raw/` 以下に配置し、git には追加しません。

想定する入力構成:

```text
data/raw/bdd100k/
├── images/100k/train/
├── images/100k/val/
└── labels/det_20/
    ├── det_train.json
    └── det_val.json
```

変換後の YOLO 形式データは `data/processed/` 以下に出力する想定です。このディレクトリも git 管理対象外です。

## 実行手順の概要

現時点では提出用の骨組み作成段階です。まだデータセット取得、依存関係インストール、学習、推論、長時間処理は行いません。

今後の想定手順:

```bash
# 1. 環境作成
conda create -n auto-scene python=3.10 -y
conda activate auto-scene

# 2. 依存関係インストール
python -m pip install -r requirements.txt

# 3. データセット確認
python src/check_dataset.py --config configs/default.yaml

# 4. smoke test
./scripts/run_smoke_test.sh

# 5. quick train
./scripts/run_quick_train.sh

# 6. 評価
./scripts/run_eval.sh
```

## 提出物の構成

```text
.
├── AGENTS.md
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml
├── docs/
│   └── project_plan.md
├── notes/
│   ├── implementation_note.md
│   └── literature_survey.md
├── scripts/
│   ├── run_smoke_test.sh
│   ├── run_quick_train.sh
│   └── run_eval.sh
└── src/
    ├── convert_bdd100k_to_yolo.py
    ├── check_dataset.py
    ├── train_yolo.py
    ├── evaluate_yolo.py
    ├── slice_analysis.py
    └── visualize_predictions.py
```

実験後に作成予定の成果物:

- `outputs/metrics.csv`
- `outputs/slice_metrics.csv`
- `outputs/failure_cases/`

## 今後の作業予定

1. BDD100K detection の仕様確認
2. annotation 変換処理の実装
3. 小規模サンプルでの dataset check
4. smoke test
5. quick train
6. main train
7. 全体評価と slice analysis
8. 失敗例の可視化
9. `notes/implementation_note.md` の実験結果整理
10. 提出前の再現性確認

## 注意事項

- `data/raw/`, `data/processed/`, `data/samples/`, `outputs/` は git 管理対象にしません。
- 実行していない結果をノートに書きません。
- 本学習の前に必ず小規模データで smoke test を行います。
- 現時点のスクリプトは安全な雛形であり、重い処理は実行しません。
