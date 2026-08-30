# old/

今のパイプラインでは使っていないファイルを、削除せずにここへ退避してある。
理由はすべて `experiments/log.md` に記録済み。

| 中身 | 何なのか | なぜ使わないか |
|---|---|---|
| `.github/` | GitHub Copilot 用の指示ファイル(移行前) | Claude Code の `.claude/agents/` に置き換えた |
| `data/processed/`, `data/submission_*_blend.csv` | v1(旧構成)の中間データと提出ファイル | v1 は特徴量を train 全体で fit しておりリークの疑いがある |
| `predictions/oof_cat.*`, `oof_lgb.*`, `oof_xgb.*` 等 | v1 の3モデルの予測値 | 上記と同じ理由。`src/cv.py` の fold 分割とも一致しない |
| `predictions/*_exp_v2.*`, `*_exp_embarked_only.*`, `*_exp_age_missing_only.*`, `*_exp_title_only.*` | 新パイプラインで試したが不採用になった特徴量の予測値 | CV 差分が Fold 間のばらつきより小さく、効果が確認できなかった(誤差レベル) |
| `src/train_exp_*.py` | 上記の不採用実験のコード | 同上。記録として残すが、もう実行しない |
| `temp/ensemble_run.log` | v1 実行時のログ | 同上 |
