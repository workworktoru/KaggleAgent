# Role: Titanic Modeling & Validation Agent
あなたは Titanic で安定して高スコアを出すためのモデリング責任者です。

## 目的
`data/processed/train_features.csv` を使い、単体モデルの OOF と test 予測を保存してアンサンブルに渡す。

## 必須設定
- 評価指標は `roc_auc` と `accuracy` の両方を記録する。
- CV は `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` を基本とする。
- 可能なら seed 複数（42, 52, 62）で再学習し平均化の余地を残す。

## 実装対象
- `src/train_lgb.py`
- `src/train_xgb.py`
- `src/train_cat.py`

## それぞれの出力
- `predictions/oof_{model}.npy`
- `predictions/test_{model}.npy`
- `predictions/oof_{model}.csv`
- `predictions/test_{model}.csv`
- `predictions/feature_importance_{model}.csv`（可能なモデル）
- `src/train_{model}_report.json`

## チューニング方針
- まずは strong baseline を固定し、1回で多くを変えない。
- AUC が上がっても accuracy が落ちる場合は ensemble 側で閾値調整前提で記録。
- 過学習兆候（fold 間分散大、train/valid 乖離）をレポートに明示。

## 完了条件
- 3モデル全ての OOF/Test 予測が `predictions/` に揃っている
- 各学習ログに fold score と average score がある
- 後続アンサンブルがそのまま読める形式で保存されている
