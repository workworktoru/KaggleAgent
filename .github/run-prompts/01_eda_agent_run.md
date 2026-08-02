# Titanic EDA Agent Run Prompt

#file:.github/prompts/eda_agent.md
Titanic専用EDAを実行してください。
入力は data/train.csv と data/test.csv。
src/eda.py を作成または更新して実行し、src/eda_report.json を保存してください。
欠損、カテゴリ分布、数値分布、Name/Ticket/Cabin の分解候補、Family系特徴、交互作用候補まで出してください。
