# Titanic Experiment Log

## EXP-001
- 実験ID: EXP-001
- 変更点: アンサンブル最終選択ポリシーを `cv_auc` 最大から `oof_accuracy` 優先（同点時 `cv_auc`）へ変更。
- 対象ファイル: src/ensemble.py
- 実行コマンド: `python src/ensemble.py`
- OOF AUC:
  - weighted_blend_auc_opt: 0.886636
  - weighted_blend_acc_opt: 0.883440
  - stacking_ridge: 0.887211
  - stacking_lgbm: 0.858198
- OOF Accuracy:
  - weighted_blend_auc_opt: 0.849607
  - weighted_blend_acc_opt: 0.854097
  - stacking_ridge: 0.846240
  - stacking_lgbm: 0.822671
- 採用可否: 採用
- 理由: Titanic の提出目標（accuracy寄り）に対して、同一予測群で最終採用候補を `weighted_blend_acc_opt` に一意化でき、OOF accuracy が最良の方式を自動選択できるため。
- 次の1手: `train_cat.py` の1変更として seed平均（42, 52, 62）を導入し、`oof_cat.npy` の安定化と ensemble 精度向上を検証する。

## EXP-002
- 実験ID: EXP-002
- 変更点: `src/train_cat.py` に seed平均（42, 52, 62）を導入し、CatBoost OOF/Test 予測を3 seed平均へ変更。
- 対象ファイル: src/train_cat.py
- 実行コマンド:
  - `python src/eda.py`
  - `python src/features.py`
  - `python src/train_lgb.py`
  - `python src/train_xgb.py`
  - `python src/train_cat.py`
  - `python src/ensemble.py`
- OOF AUC:
  - weighted_blend_auc_opt: 0.885129
  - weighted_blend_acc_opt: 0.890897
  - stacking_ridge: 0.889746
  - stacking_lgbm: 0.877824
- OOF Accuracy:
  - weighted_blend_auc_opt: 0.845118
  - weighted_blend_acc_opt: 0.852974
  - stacking_ridge: 0.846240
  - stacking_lgbm: 0.839506
- public_lb: 0.787080
- lb_gap (weighted_blend_acc_opt): 0.065894
- 採用可否: 採用
- 理由: CatBoost単体の mean AUC が 0.884708 -> 0.890955 に改善し、accuracy最適化ブレンドの AUC が 0.883440 -> 0.890897 へ上昇。selected_method も `weighted_blend_acc_opt` を維持しつつ、AUC/Accuracy バランスが改善したため。
- 次の1手: `src/train_xgb.py` の1変更として seed平均（42, 52, 62）を導入し、XGBの fold不安定性（fold accuracy 0.617978付近）を緩和できるか検証する。

## EXP-003
- 実験ID: EXP-003
- 変更点: `src/features.py` で `PassengerId` を学習特徴量から除外。
- 対象ファイル: src/features.py
- 実行コマンド:
  - `python src/features.py`
  - `python src/train_lgb.py`
  - `python src/train_xgb.py`
  - `python src/train_cat.py`
  - `python src/ensemble.py`
- OOF AUC:
  - weighted_blend_auc_opt: 0.888910
  - weighted_blend_acc_opt: 0.890481
  - stacking_ridge: 0.889959
  - stacking_lgbm: 0.859662
- OOF Accuracy:
  - weighted_blend_auc_opt: 0.842873
  - weighted_blend_acc_opt: 0.846240
  - stacking_ridge: 0.841751
  - stacking_lgbm: 0.813692
- public_lb: 0.787080
- lb_gap (weighted_blend_acc_opt): 0.059160
- 採用可否: 条件付き採用
- 理由: public LB との差分は依然あるが、`lb_gap` は EXP-002 より縮小（0.065894 -> 0.059160）。特徴量単純化方針に合致するため暫定採用。
- 次の1手: `src/train_xgb.py` の1変更として seed平均（42, 52, 62）を導入し、fold不安定性と LB乖離の追加改善を検証する。

## EXP-004
- 実験ID: EXP-004
- 変更点: EXP-003（PassengerId除外）提出結果の評価と切り戻し実施。
- public_lb: 0.765550
- 判定: 不採用（EXP-003をリジェクト）
- 理由: 直前の public_lb 0.787080 から大幅悪化。OOF指標との乖離が拡大し、汎化が悪化したため。
- 対応: `PassengerId` を特徴量へ復帰し、Feature→Model→Ensemble を再実行。
- 復帰後の OOF AUC / OOF Accuracy（weighted_blend_acc_opt）: 0.890897 / 0.852974
- 次の1手: `src/train_xgb.py` に seed平均（42,52,62）を単独変更で導入し、fold不安定性を下げた上で再提出比較する。
