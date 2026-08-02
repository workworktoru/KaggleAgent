# Titanic Feature Agent Run Prompt

#file:.github/prompts/feature_agent.md
Titanic専用の特徴量エンジニアリングを実行してください。
src/eda_report.json を根拠に src/features.py を更新して実行し、
data/processed/train_features.csv と data/processed/test_features.csv を出力してください。
fold内fitのルールを厳守し、src/feature_report.json に採用特徴量と補完ルールを保存してください。
