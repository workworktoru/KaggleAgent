# Titanic Model Agent Run Prompt

#file:.github/prompts/model_agent.md
Titanic向けモデリングを実行してください。
src/train_lgb.py、src/train_xgb.py、src/train_cat.py を必要なら更新して実行し、
predictions/oof_*.npy と predictions/test_*.npy を保存してください。
各モデルで foldごとのAUCと平均AUC、OOF accuracy も report に残してください。
