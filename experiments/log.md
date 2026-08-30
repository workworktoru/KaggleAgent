# 実験ログ

すべての試行をここに 1 行ずつ残す。**スコアが上がらなかった実験も必ず記録する。**

| 日時 | 実験名 | 変更点 | CV | 基準との差 | 備考 |
|---|---|---|---|---|---|
| 2026-08-22 | (旧構成の記録) | 下記「v1 参考記録」を参照 | — | — | コードは削除済み |
| 2026-08-23 | baseline_lgb | 新パイプライン最初の基準値。数値列のみ(Pclass, Age, SibSp, Parch, Fare)、欠損は fold内train の中央値で補完、LightGBM デフォルト設定 1 本、StratifiedKFold 5分割(shuffle=True, random_state=42)。`src/cv.py` 経由で算出 | 0.7550 | ―(この行が基準) | Fold別 AUC: 0.8086 / 0.8017 / 0.7144 / 0.7265 / 0.7347。Sex・Embarked 等の強い特徴量を意図的に未使用。v1(0.8653)とは特徴量・リーク有無が違うため単純比較不可 |
| 2026-08-23 | exp_sex_cabin | baseline_lgb の数値列(Pclass, Age, SibSp, Parch, Fare)に `src/features.py` の `add_sex_numeric`・`add_cabin_missing_flag` を追加した特徴量セットを、2 つまとめて 1 本のモデルとして評価。モデル設定・fold分割は baseline_lgb と同一(LightGBM デフォルト、random_state=42) | 0.8750 | +0.1200 (0.7550 → 0.8750) | Fold別 AUC: 0.9064 / 0.8936 / 0.8398 / 0.8567 / 0.8831(baseline比 +0.0978 / +0.0919 / +0.1254 / +0.1302 / +0.1484、5/5 Fold で上回った)。差分はbaselineのFold間ばらつき(0.7144〜0.8086)より明確に大きく、有意な改善とみてよい。importance 上位は Fare, Age, sex_numeric の順で、sex_numeric(119.6)は cabin_missing(47.6)より寄与が大きい。個別寄与の切り分けは未実施(指示により2特徴量まとめて評価) |
| 2026-08-24 | exp_v2 | exp_sex_cabin の特徴量セット(Pclass, Age, SibSp, Parch, Fare, sex_numeric, cabin_missing)に `src/features.py` の `add_embarked_numeric`・`add_age_missing`・`add_title_category` を追加した特徴量セットを、3 つまとめて 1 本のモデルとして評価。モデル設定・fold分割は exp_sex_cabin と同一(LightGBM デフォルト、random_state=42)。EXPERIMENT_FEATURE_COLUMNS は features.py の FEATURE_FUNCTIONS を参照する構造で実装 | 0.8789 | +0.0039 (0.8750 → 0.8789) | Fold別 AUC: 0.9153 / 0.8919 / 0.8359 / 0.8697 / 0.8905(exp_sex_cabin比 +0.0089 / -0.0017 / -0.0039 / +0.0130 / +0.0074、3/5 Fold で上回った)。差分の最大値(+0.0130)は exp_sex_cabin の Fold間ばらつき(0.8398〜0.9064、幅0.0666)よりかなり小さく、有意な改善とは言い切れない水準。importance 上位は Fare, Age(既存2特徴量)で、新規3特徴量は title_category(116.8) > embarked_numeric(106.4) > age_missing(61.4)の順。cabin_missing(56.0)より title_category・embarked_numeric は寄与が大きいが、既存の Fare(1116.0)・Age(906.2)には遠く及ばない。個別寄与の切り分けは未実施(指示により3特徴量まとめて評価) |
| 2026-08-24 | exp_embarked_only | exp_v2 の切り分け実験(1)。exp_sex_cabin の特徴量セット(Pclass, Age, SibSp, Parch, Fare, sex_numeric, cabin_missing)に `add_embarked_numeric` だけを追加。モデル設定・fold分割は exp_sex_cabin と同一(LightGBM デフォルト、random_state=42) | 0.8763 | +0.0013 (0.8750 → 0.8763) | Fold別 AUC: 0.9035 / 0.9026 / 0.8428 / 0.8599 / 0.8772(exp_sex_cabin比 -0.0029 / +0.0090 / +0.0030 / +0.0032 / -0.0059、3/5 Fold で上回った)。3実験中もっとも改善方向だが、diff の最大値(+0.0090)は exp_sex_cabin の Fold間ばらつき(幅0.0666)よりかなり小さく、有意とは言い切れない。importance は embarked_numeric=133.0 で新規列としては cabin_missing(50.2)より大きい |
| 2026-08-24 | exp_age_missing_only | exp_v2 の切り分け実験(2)。exp_sex_cabin の特徴量セットに `add_age_missing` だけを追加。モデル設定・fold分割は exp_sex_cabin と同一(LightGBM デフォルト、random_state=42) | 0.8727 | -0.0023 (0.8750 → 0.8727) | Fold別 AUC: 0.9093 / 0.8870 / 0.8406 / 0.8600 / 0.8695(exp_sex_cabin比 +0.0029 / -0.0066 / +0.0008 / +0.0033 / -0.0136、3/5 Fold で上回ったが CV 全体は悪化)。fold4 の -0.0136 が全体を押し下げている。ばらつき(幅0.0666)の範囲内で有意な悪化とは言えないが、3実験中もっとも足を引っ張っている。importance は age_missing=61.8 で cabin_missing(48.2)よりは大きいが embarked_numeric(133.0)・title_category(123.2)より小さい |
| 2026-08-24 | exp_title_only | exp_v2 の切り分け実験(3)。exp_sex_cabin の特徴量セットに `add_title_category` だけを追加。sex_numeric を既に持つ状態では title_category の追加情報(主に Master=男の子)は限定的という仮説を検証。モデル設定・fold分割は exp_sex_cabin と同一(LightGBM デフォルト、random_state=42) | 0.8734 | -0.0016 (0.8750 → 0.8734) | Fold別 AUC: 0.9020 / 0.8939 / 0.8332 / 0.8545 / 0.8877(exp_sex_cabin比 -0.0044 / +0.0003 / -0.0066 / -0.0022 / +0.0046、2/5 Fold しか上回らず3実験中最も勝率が低い)。diff はいずれも Fold間ばらつき(幅0.0666)の範囲内で有意ではないが、CV低下・勝率2/5という結果は仮説(sex_numeric と重複が大きく単体効果は薄い)と整合する。importance は title_category=123.2 と単体では embarked_numeric(133.0)に次ぐ値を持つが、それでも CV は悪化しており「importance が高い=単体で効く」わけではないことを示している |
| 2026-08-24 | ensemble_exp_sex_cabin | オーケストレーターが単体採用モデル exp_sex_cabin(CV AUC 0.8750)のみで提出物を作成。他候補(exp_v2, exp_embarked_only, exp_age_missing_only, exp_title_only)は不採用のため統合対象外。v1由来の oof_cat/lgb/xgb.npy も fold分割不一致のため未使用。モデルが1本のみのため重み最適化・スタッキングは実施せず、`src/ensemble.py` で OOF Accuracy 最大化の閾値(0.01刻みグリッドサーチ)のみ探索 | 0.8750(CV AUC、変更なし) | ―(単体ベストそのまま採用) | 最適閾値 = 0.56、OOF Accuracy = 0.8361(閾値0.5時点の 0.8294 から +0.0067)。`data/submission.csv` を再生成(418行、PassengerId が test.csv と完全一致することをアサート済み)。サマリは `src/ensemble_report.json` に保存。提出前に leak-audit-agent の監査を推奨 |

---

## v1 参考記録(エージェント自走版・コード削除済み)

Titanic / 評価指標 ROC-AUC / StratifiedKFold 5 分割 / 特徴量 38 個。
コードは commit `c74fb17` に残っている。**新パイプラインの比較対象としてのみ使う。**

### 単体モデル CV (AUC)

| モデル | CV | Fold スコア |
|---|---|---|
| LightGBM | 0.8653 | 0.9120 / 0.8611 / 0.8219 / 0.8553 / 0.8837 |
| XGBoost | 0.8730 | 0.9213 / 0.8702 / 0.8245 / 0.8623 / 0.8928 |
| CatBoost | 0.8609 | 0.9220 / 0.8993 / 0.8561 / 0.8769 / 0.8960 |

### アンサンブル

| 手法 | CV AUC | OOF Accuracy |
|---|---|---|
| Weighted Blend (AUC最適) | 0.8766 | 0.8384 |
| Weighted Blend (Acc最適) | 0.8740 | 0.8462 |
| Stacking (Ridge) | 0.8754 | 0.8361 |
| Stacking (LightGBM) | 0.8496 | 0.8193 |

採用: Weighted Blend (AUC最適), 閾値 0.583。

### この数値を鵜呑みにしない理由(重要)

1. **CatBoost の CV が Fold 平均と矛盾している。**
   Fold 平均は 0.8900 だが `cv_score` は 0.8609(差 0.029)。LGB/XGB の差は 0.0015 程度なので、
   CatBoost だけ OOF の格納がずれている疑いが強い。アンサンブルの重みもこの値に引きずられている。
2. **特徴量が train 全体で fit されていた。**
   `features.py` が train 全体から中央値・頻度マップを作って `data/processed/*.csv` に書き出し、
   その後で CV していたため、Fold 外の情報が漏れている。CV は楽観側にずれている可能性がある。
3. **ものさしが 3 つあった。** 学習スクリプト 3 本がそれぞれ独自に StratifiedKFold を持っていた。

→ 新パイプラインでは `src/cv.py` に CV を一本化し、fit を Fold 内に閉じ込める。
**v1 の数値との直接比較はできない**(リークが取れる分、新しい CV は下がるのが正常)。
新しい基準値は baseline-agent が作り直す。
