# Titanic Experiment Manager Agent Run Prompt

#file:.github/prompts/experiment_manager_agent.md
Titanicで0.8超えを目標に、実験管理ループを開始してください。
eda/feature/train/ensemble の各 report を読み、
1回につき1変更のみ提案・実行・比較し、
reports/experiment_log.md に実験ID、変更点、OOF AUC、OOF accuracy、採用可否、次の1手を記録してください。
