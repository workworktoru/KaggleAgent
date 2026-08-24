# predictions/

各モデル・各実験の OOF(検証)予測値と Test 予測値、Feature Importance を置く場所。

- `oof_*.npy` : train データに対する予測(Fold ごとに、その Fold を学習に使わなかったモデルで予測したもの)
- `test_*.npy` : test データに対する予測(Fold ごとのモデルの予測を平均したもの)
- `feature_importance_*.csv` : そのモデルがどの列をよく使ったか

現在採用しているのは `*_baseline`(基準値)と `*_exp_sex_cabin`(現在のベスト、CV AUC 0.8750)の2つ。
`experiments/log.md` に記録した不採用の実験や、v1(旧構成)の予測値は `old/predictions/` に退避してある。
古いファイルを新しいアンサンブルに混ぜないこと(fold 分割が異なるものはリークの原因になる)。
