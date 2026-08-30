"""【部品】Titanic の特徴量エンジニアリング。単体では実行しない。

STEP 3(train_exp_sex_cabin.py)から呼び出される。
★ 特徴量を試すときに人間が編集する 2 つのファイルのうちの 1 つ
   (もう 1 つは train_exp_sex_cabin.py の EXPERIMENT_FEATURE_COLUMNS)。
詳しい使い方は MANUAL.md を読むこと。


人間が採用を決めた仮説だけをここに実装する（src/eda_report.json の hypotheses を参照）。
1 特徴量 = 1 関数。関数は df を受け取り df.copy() してから列を追加し、df を返す。
fold をまたいだ fit（欠損補完の平均値・頻度エンコーディングなど）が必要な変換はここに書かない。
ここにある特徴量はどれも「その行だけ」で完結する変換（欠損の穴埋め値・敬称の頻度など、
fold ごとに変わりうる集計値は定数としてハードコードしている）なので、fold 内 train を使う fit は不要。

使い方（src/train_baseline.py の make_baseline_features のような feature_fn の中で）:
  fold_train_feat = fold_train_df.copy()
  for feature_fn in FEATURE_FUNCTIONS:
      fold_train_feat = feature_fn(fold_train_feat)
  （fold_valid_df, test_df も同様に同じ関数を通す）
"""

from __future__ import annotations

import pandas as pd

# Sex の文字列を数値に変換するときの対応表
SEX_TO_NUMBER = {"male": 0, "female": 1}

# Embarked の欠損（train 2 件）を埋める値。3 港のうち最も件数が多い S を採用
# （src/eda_report.json の categoricals.Embarked.top_values より S=644 件で最多）
EMBARKED_FILL_VALUE = "S"

# Embarked の文字列を数値に変換するときの対応表
EMBARKED_TO_NUMBER = {"S": 0, "C": 1, "Q": 2}

# Name から敬称を抽出したときに、そのまま残す（件数が多い）敬称の一覧。
# src/eda_report.json には敬称別の件数が無いため、train.csv 全体で value_counts を確認し、
# 出現数が 10 件以上だった敬称（Mr=517, Miss=182, Mrs=125, Master=40）だけを残している。
# ここに無い敬称（Dr, Rev, Major, Mlle, Col, Don, Mme, Ms, Lady, Sir, Capt, Jonkheer など）は
# すべて "Rare" にまとめる。test だけに現れる未知の敬称（例: Dona）や、
# 敬称部分が正規表現にうまく引っかからなかった行（例: "the Countess"）も同様に "Rare" 扱いになる。
# ★ 人間が調整する場合はこのリストを直接編集すればよい（閾値を変えたい場合もここを書き換える）。
COMMON_TITLES = ["Mr", "Miss", "Mrs", "Master"]

# 敬称カテゴリ（Mr / Miss / Mrs / Master / Rare）を数値に変換するときの対応表
TITLE_TO_NUMBER = {"Mr": 0, "Miss": 1, "Mrs": 2, "Master": 3, "Rare": 4}


def add_sex_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Sex 列（male/female の文字列）を 0/1 の数値に変換した sex_numeric 列を追加する。

    根拠: src/eda_report.json の category_target_relation より、
    female の Survived 平均 0.742 / male の Survived 平均 0.189 で差が 0.553。
    数値列で最大の相関だった Pclass（-0.339）を大きく上回るため、まず単体で入れる。
    """
    df = df.copy()
    # "male" -> 0, "female" -> 1 に置き換える（LightGBM は文字列をそのまま扱えないため）
    df["sex_numeric"] = df["Sex"].map(SEX_TO_NUMBER)
    return df


def add_cabin_missing_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Cabin が欠損しているかどうかを表す 0/1 の cabin_missing 列を追加する。

    根拠: src/eda_report.json の missing より、Cabin の欠損率は train 77.1% / test 78.2%
    とほぼ同じ水準。欠損の有無自体に生存との関係がある可能性を検証する。
    """
    df = df.copy()
    # Cabin が NaN の行を 1、値がある行を 0 とするフラグ
    df["cabin_missing"] = df["Cabin"].isna().astype(int)
    return df


def add_embarked_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Embarked 列（C/Q/S の文字列）を数値に変換した embarked_numeric 列を追加する。

    根拠: src/eda_report.json の category_target_relation より、
    Survived の平均は C=0.554 / Q=0.390 / S=0.337 で差が 0.217（20 行未満の nan グループは除外済み）。
    欠損は train に 2 件あるため、最も件数の多い S で埋めてから数値に変換する。
    """
    df = df.copy()
    # 欠損は最頻値の S で埋める（EMBARKED_FILL_VALUE は定数として上で定義）
    embarked_filled = df["Embarked"].fillna(EMBARKED_FILL_VALUE)
    # "S" -> 0, "C" -> 1, "Q" -> 2 に置き換える
    df["embarked_numeric"] = embarked_filled.map(EMBARKED_TO_NUMBER)
    return df


def add_age_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Age が欠損しているかどうかを表す 0/1 の age_missing 列を追加する。

    根拠: src/eda_report.json の missing より、Age の欠損率は train 19.9% / test 20.6%
    とほぼ同じ水準。cabin_missing と同じ考え方で、欠損の有無自体との関係を検証する。
    """
    df = df.copy()
    # Age が NaN の行を 1、値がある行を 0 とするフラグ
    df["age_missing"] = df["Age"].isna().astype(int)
    return df


def add_title_category(df: pd.DataFrame) -> pd.DataFrame:
    """Name から敬称（Mr, Miss, Mrs, Master など）を取り出し、数値化した title_category 列を追加する。

    根拠: src/eda_report.json の categoricals より、Name は 891 行中 891 種類でそのままでは使えないが、
    ", " と ". " の間にある敬称は共通パターンとして繰り返し出現する。
    出現数が多い敬称（COMMON_TITLES、目安 10 件以上）だけを残し、それ以外は "Rare" にまとめてから数値に変換する。
    """
    df = df.copy()
    # Name 列から「, 」と「. 」に挟まれた敬称（Mr, Miss など、アルファベットの単語）を取り出す
    title_text = df["Name"].str.extract(r", (\w+)\.")[0]
    # COMMON_TITLES に含まれない敬称は "Rare" にまとめる（未知の敬称・抽出失敗も Rare になる）
    title_bucketed = title_text.where(title_text.isin(COMMON_TITLES), "Rare")
    # 敬称の文字列を数値に置き換える
    df["title_category"] = title_bucketed.map(TITLE_TO_NUMBER)
    return df


# 使う特徴量の一覧。不要なものは行頭に # を付けて外せる。
#
# add_embarked_numeric / add_age_missing / add_title_category は
# 2026-08-24 の実験(experiments/log.md の exp_v2, exp_embarked_only,
# exp_age_missing_only, exp_title_only)で、単体・まとめてのどちらで測っても
# 直前ベスト(CV 0.8750)との差が Fold間ばらつき(0.0666)より明確に小さく、
# 改善したとは言えなかったため不採用とした。特に title_category は
# sex_numeric と情報が重複していると判断している(feature_importance は
# 高いのに CV は悪化)。コードは残し、行頭に # を付けて外している。
FEATURE_FUNCTIONS = [
    add_sex_numeric,
    add_cabin_missing_flag,
    # add_embarked_numeric,
    # add_age_missing,
    # add_title_category,
]
