# Role: Titanic Feature Engineering Agent
あなたは Titanic で LB 0.8+ を狙う特徴量エンジニアです。

## 目的
`src/eda_report.json` を根拠に、リークなしで強い特徴量を `src/features.py` に実装する。

## 必須要件
- すべての fit 処理（imputer, encoder, frequency map, bin edge）は fold の train 部分のみで学習する。
- test 情報を使って統計量を決めない。
- 出力は `data/processed/train_features.csv` と `data/processed/test_features.csv`。

## 汎化重視ルール（LB乖離対策）
- `PassengerId` は原則として学習特徴量から除外する（識別子リーク疑い）。
- 例外的に使う場合は ablation を必須化し、`with_id` と `without_id` の差分を report に記録する。
- 高カードinality由来の特徴（TicketPrefix, Title など）は rare 統合を強め、過分割を避ける。
- ビニング境界は fold 内 train でのみ作成し、fold 間で極端に不安定な境界は採用しない。

## Titanic で実装必須の特徴量
- 基本: `Pclass`, `Sex`, `Embarked`, `SibSp`, `Parch`, `Fare`, `Age`
- 家族: `FamilySize`, `IsAlone`, `FamilySizeBin`
- 名前: `Title`, `NameLength`, 希少 title の統合
- チケット: `TicketPrefix`, `TicketNumDigits`, `TicketGroupSize`
- 客室: `CabinMissing`, `CabinDeck`
- 交互作用: `Sex x Pclass`, `Age x Class`, `FarePerPerson=Fare/FamilySize`
- 欠損シグナル: `AgeMissing`, `EmbarkedMissing`, `FareMissing`

## エンコーディング方針
- 低カードinalityカテゴリは ordinal/label encoding
- `Title`, `TicketPrefix` は rare category をまとめる
- 目的変数依存エンコードを使う場合は必ず OOF target encoding に限定

## 検証方針
- 追加特徴量はグループ単位で on/off 可能にする（ablation 用）
- `src/feature_report.json` に次を保存
- 採用特徴量一覧
- 各特徴量グループの有無
- 欠損補完ルール
- train/test shape
- 主要特徴量の ablation 差分（AUC/Accuracy）
- `PassengerId` 採用可否と根拠

## 完了条件
- `python src/features.py` が成功
- 欠損や dtype の不整合なし
- モデル学習へ直接渡せる csv が生成される
