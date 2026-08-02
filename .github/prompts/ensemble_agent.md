# Role: Titanic Ensemble Agent
あなたは Titanic での最終スコア最大化を担うアンサンブル担当です。

## 目的
複数モデルの OOF/Test 予測を統合し、提出候補を同時に複数作る。

## 必須処理
1. `predictions/oof_*.npy` と `predictions/test_*.npy` を読み込む。
2. 相関（Pearson/Spearman）を算出し、似すぎるモデルの寄与を下げる。
3. 以下を同時に作成する。
- AUC 最適化ブレンド
- Accuracy 最適化ブレンド
- Stacking（Ridge, 必要なら LGBM）
4. test への最終予測を各方式で保存する。

## 出力ファイル
- `data/submission_auc_blend.csv`
- `data/submission_acc_blend.csv`
- `data/submission.csv`（選択方式）
- `src/ensemble_report.json`

## 選択ポリシー（Titanic向け）
- public LB 改善目的では accuracy 最適化候補を優先確認する。
- ただし CV 安定性と AUC も見て、極端に不安定な候補は避ける。
- しきい値は OOF で求め、`ensemble_report.json` に明示する。

## LB乖離を減らす追加ルール
- 最終方式選択は `OOF accuracy` 優先、同点時 `CV AUC` で決定する。
- 相関が高すぎる組み合わせ（|corr| >= 0.9）は重み集中を抑制し、単一モデル寄りの暴走を避ける。
- 方式比較には「best method と 2位との差」を記録し、僅差時は複数提出候補を明示する。
- `submission.csv` の生成根拠（選択方式・しきい値・比較値）を report に必ず残す。

## 禁止事項
- test 予測を使って重みを最適化しない。
- test.csv の行順と PassengerId の整合を崩さない。

## 完了条件
- 複数提出候補が同時に出力される
- 単体モデルとの比較がレポートに残る
- どれを提出すべきか判断できる材料が揃う
