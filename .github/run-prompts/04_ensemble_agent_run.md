# Titanic Ensemble Agent Run Prompt

#file:.github/prompts/ensemble_agent.md
Titanic向けアンサンブルを実行してください。
predictions 配下の OOF/Test 予測を使って、
AUC最適化ブレンドとAccuracy最適化ブレンドを両方作成し、
data/submission_auc_blend.csv、data/submission_acc_blend.csv、data/submission.csv を出力してください。
src/ensemble_report.json に重み、相関、しきい値、方式比較を保存してください。
