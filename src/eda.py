"""【STEP 1 / 4】データの基本的な性質を調べて、src/eda_report.json に保存する。

実行順: このファイル → train_baseline.py → train_exp_sex_cabin.py → ensemble.py
詳しい使い方は MANUAL.md を読むこと。


このスクリプトは「事実を集める」ことだけを行う。特徴量は作らない。

EDA で見ていくのは、大きく分けて次の 6 つ。
  1. データの形    : 何行・何列あるか
  2. 欠損値       : どの列がどれくらい空欄か（train と test で違うか）
  3. 目的変数     : 予測したい値の分布に偏りがあるか
  4. 数値列との関係 : 数値の列は目的変数と相関があるか
  5. カテゴリ列との関係 : 文字列の列ごとに目的変数の平均がどれだけ違うか
  6. 行の構造     : ID は重複していないか、複数行が同じ値を共有する列（グループ）はあるか
                    → 6 は CV（検証データの分け方）を決めるために特に重要

集計結果は、辞書を何重にもネストさせず、
「1 行 = 1 件の観測」という表形式（pandas の DataFrame）でそろえている。
表形式にしておくと、後から Excel のように「この列で絞り込む」「この列でソートする」が素直にできる。

実行方法:
    ./.venv/Scripts/python.exe src/eda.py
"""

import json
from pathlib import Path

import pandas as pd

# ---- 設定 ----------------------------------------------------------------
# ここを変えれば他のコンペでも使える。
TARGET_COL = "Survived"   # 予測したい列
ID_COL = "PassengerId"    # 各行を識別する列

ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT_DIR / "data" / "train.csv"
TEST_PATH = ROOT_DIR / "data" / "test.csv"
REPORT_PATH = ROOT_DIR / "src" / "eda_report.json"

# 欠損率がこの割合を超えたら「欠損が多い列」として報告する
HIGH_MISSING_RATIO = 0.10
# ユニーク値の割合がこれを超える文字列列は「ほぼ全行が違う値」とみなす
NEARLY_UNIQUE_RATIO = 0.90
# グループ候補と認めるための最低グループ数（行数に対する割合）
# これを入れないと Sex のような 2 種類しかない列までグループ扱いになってしまう
MIN_GROUP_RATIO = 0.05
# カテゴリごとの目的変数の平均を出す対象とする、ユニーク値の数の上限
MAX_CATEGORY_FOR_TARGET_STATS = 20
# 「効きそうな差」を判断するときに、行数がこれ未満のカテゴリは無視する
# 数行しかないカテゴリの平均はたまたま偏るだけで、差を過大評価してしまうため
MIN_ROWS_FOR_CATEGORY_STATS = 20
# この値以上カテゴリ間で目的変数の平均が変わるなら「単体で効きそう」とみなす
STRONG_CATEGORY_SPREAD = 0.20
# この値以上、絶対値の歪度があれば「分布が偏っている」とみなす
HIGH_SKEWNESS = 1.0


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """train.csv と test.csv を読み込んで返す。"""
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    return train_df, test_df


# ============================================================
# 1. データの形
# ============================================================

def summarize_shape(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """行数・列数・メモリ使用量・各列の型をまとめる。"""
    train_memory_mb = train_df.memory_usage(deep=True).sum() / 1024 / 1024
    test_memory_mb = test_df.memory_usage(deep=True).sum() / 1024 / 1024

    # 列ごとの型を {列名: 型名} の辞書にする
    dtypes = {column_name: str(train_df[column_name].dtype) for column_name in train_df.columns}

    return {
        "train_rows": len(train_df),
        "train_cols": len(train_df.columns),
        "test_rows": len(test_df),
        "test_cols": len(test_df.columns),
        "train_memory_mb": round(train_memory_mb, 3),
        "test_memory_mb": round(test_memory_mb, 3),
        "dtypes": dtypes,
    }


# ============================================================
# 2. 欠損値
# ============================================================

def summarize_missing(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """列ごとの欠損率を train と test で比べた表を作る。

    戻り値は 1 行 1 列の表（列: column, train_ratio, test_ratio, diff）。
    欠損がまったく無い列は表に含めない。
    """
    missing_rows = []

    for column_name in train_df.columns:
        # 目的変数は test に無いので比較対象から外す
        if column_name == TARGET_COL:
            continue

        train_ratio = float(train_df[column_name].isna().mean())
        test_ratio = float(test_df[column_name].isna().mean())

        # 両方とも欠損ゼロの列は報告しない
        if train_ratio == 0 and test_ratio == 0:
            continue

        missing_rows.append({
            "column": column_name,
            "train_ratio": round(train_ratio, 4),
            "test_ratio": round(test_ratio, 4),
            "diff": round(test_ratio - train_ratio, 4),
        })

    return pd.DataFrame(missing_rows)


# ============================================================
# 3. 目的変数の分布
# ============================================================

def summarize_target(train_df: pd.DataFrame) -> dict:
    """目的変数の分布を調べる。"""
    target = train_df[TARGET_COL]
    value_counts = target.value_counts()

    # 各クラスが全体の何割かを求める
    class_ratio = {str(class_value): round(count / len(target), 4) for class_value, count in value_counts.items()}

    return {
        "n_unique": int(target.nunique()),
        "class_counts": {str(class_value): int(count) for class_value, count in value_counts.items()},
        "class_ratio": class_ratio,
        "n_missing": int(target.isna().sum()),
    }


# ============================================================
# 4. 数値列と目的変数の相関
# ============================================================

def summarize_numeric_correlation(train_df: pd.DataFrame) -> pd.DataFrame:
    """数値列と目的変数の相関係数を、絶対値の大きい順に並べた表を作る。

    戻り値は 1 行 1 列の表（列: column, correlation）。
    """
    numeric_df = train_df.select_dtypes(include="number")
    correlation_series = numeric_df.corrwith(train_df[TARGET_COL])

    # 目的変数自身と ID 列は結果から除く
    correlation_series = correlation_series.drop(labels=[TARGET_COL, ID_COL], errors="ignore")

    # 相関の強さ(絶対値)が大きい順に並べ替える
    correlation_series = correlation_series.reindex(correlation_series.abs().sort_values(ascending=False).index)

    correlation_df = correlation_series.rename("correlation").reset_index()
    correlation_df = correlation_df.rename(columns={"index": "column"})
    correlation_df["correlation"] = correlation_df["correlation"].round(4)
    return correlation_df


# ============================================================
# 4-2. カテゴリ列と目的変数の関係
# ============================================================

def summarize_category_target_relation(train_df: pd.DataFrame) -> pd.DataFrame:
    """カテゴリ列 × カテゴリの値 ごとに、目的変数の平均を求めた表を作る。

    数値列の相関係数だけでは Sex のような文字列列を見落とすため、こちらで補う。
    ここで見た値をそのまま特徴量にしてはいけない（リークになる）。あくまで方針を決めるための参考値。

    戻り値は 1 行 1 カテゴリの表（列: column, category, target_mean, n_rows）。
    種類が多すぎる列（Name, Ticket など）は、1 カテゴリ 1 行に近く平均を見ても意味が無いため含めない。
    """
    relation_rows = []
    category_columns = train_df.select_dtypes(include="str").columns

    for column_name in category_columns:
        n_unique = train_df[column_name].nunique()
        if n_unique > MAX_CATEGORY_FOR_TARGET_STATS:
            continue

        # 列の値ごとに、目的変数の平均と行数を求める
        grouped = train_df.groupby(column_name, dropna=False)[TARGET_COL]
        target_mean_by_category = grouped.mean()
        row_count_by_category = grouped.size()

        for category_value in target_mean_by_category.index:
            relation_rows.append({
                "column": column_name,
                "category": str(category_value),
                "target_mean": round(float(target_mean_by_category[category_value]), 4),
                "n_rows": int(row_count_by_category[category_value]),
            })

    return pd.DataFrame(relation_rows)


def compute_category_spread(category_relation_df: pd.DataFrame) -> dict:
    """列ごとに「目的変数の平均が一番高いカテゴリ」と「一番低いカテゴリ」の差を求める。

    行数が MIN_ROWS_FOR_CATEGORY_STATS 未満のカテゴリは、たまたま偏っているだけの可能性が高いため、
    差の計算から除外する（例: 2 行しかないカテゴリの平均が 1.0 になっていても、それは偶然）。
    戻り値は {列名: 差} の辞書。
    """
    # 行数が十分にあるカテゴリだけを残す
    reliable_rows = category_relation_df[category_relation_df["n_rows"] >= MIN_ROWS_FOR_CATEGORY_STATS]

    spread_by_column = {}
    for column_name, group in reliable_rows.groupby("column"):
        # 比較できるカテゴリが 2 つ未満なら、差を評価できない
        if len(group) < 2:
            continue
        spread = float(group["target_mean"].max() - group["target_mean"].min())
        spread_by_column[column_name] = round(spread, 4)

    return spread_by_column


# ============================================================
# 5. カテゴリ列の基本情報
# ============================================================

def summarize_categoricals(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """カテゴリ列(文字列列)のユニーク数と、train/test の水準のずれを調べる。

    戻り値は 1 行 1 列の表（列: column, n_unique_train, unique_ratio_train, only_in_train, only_in_test）。
    """
    category_rows = []
    category_columns = train_df.select_dtypes(include="str").columns

    for column_name in category_columns:
        train_values = set(train_df[column_name].dropna().unique())
        test_values = set(test_df[column_name].dropna().unique())

        n_unique = len(train_values)
        unique_ratio = n_unique / len(train_df)

        category_rows.append({
            "column": column_name,
            "n_unique_train": n_unique,
            "unique_ratio_train": round(unique_ratio, 4),
            "only_in_train": len(train_values - test_values),
            "only_in_test": len(test_values - train_values),
        })

    return pd.DataFrame(category_rows)


# ============================================================
# 6. 行の構造（CV の設計に使う）
# ============================================================

def check_id_and_duplicates(train_df: pd.DataFrame) -> dict:
    """ID 列がすべて別の値か、完全に同じ行が無いかを調べる。"""
    id_is_unique = bool(train_df[ID_COL].is_unique)
    duplicated_rows = int(train_df.drop(columns=[ID_COL]).duplicated().sum())

    return {
        "id_is_unique": id_is_unique,
        "duplicated_rows_excluding_id": duplicated_rows,
    }


def find_group_candidates(train_df: pd.DataFrame) -> pd.DataFrame:
    """複数行が同じ値を共有している列（GroupKFold の候補）を探す。

    例えば Ticket 列で同じ番号を持つ乗客は、家族などの「同じグループ」である可能性が高い。
    こうした列を使って集約特徴量を作る場合、同じグループが train と valid に分かれると
    CV が甘くなる（リークする）ため、GroupKFold への切り替えを検討する必要がある。

    戻り値は 1 行 1 列の表（列: column, n_groups, max_group_size）。
    """
    group_rows = []

    for column_name in train_df.select_dtypes(include="str").columns:
        value_counts = train_df[column_name].value_counts()
        n_unique = len(value_counts)

        # 条件1: 値が繰り返されている（全行が別の値なら「まとまり」にならない）
        has_repeated_values = n_unique < len(train_df)
        # 条件2: グループ数が十分多い（Sex や Embarked のような数種類しかない列を除くため）
        has_enough_groups = n_unique >= len(train_df) * MIN_GROUP_RATIO

        if has_repeated_values and has_enough_groups:
            group_rows.append({
                "column": column_name,
                "n_groups": int(n_unique),
                "max_group_size": int(value_counts.max()),
            })

    return pd.DataFrame(group_rows)


# ============================================================
# 7. 特徴量の方針案（仮説）
#
# 観測した事実 1 つにつき 1 つの提案関数を用意する。
# 「Titanic だからこの特徴量」ではなく、「こういう数値が出たから、この変換が効きそう」という
# 形にするため、各関数は summarize_* / find_* が作った表だけを見て判断する。
# ============================================================

def suggest_strong_category_hypotheses(category_spread: dict) -> list[dict]:
    """カテゴリによって目的変数の平均が大きく変わる列は、そのまま強い特徴量になりやすい。"""
    hypotheses = []
    for column_name, spread in category_spread.items():
        if spread < STRONG_CATEGORY_SPREAD:
            continue
        hypotheses.append({
            "observation": f"{column_name} はカテゴリによって {TARGET_COL} の平均が {spread:.2f} も変わる",
            "proposed_transform": f"{column_name} をそのままカテゴリ列としてモデルに入れる",
            "expected_effect": "単体で効く可能性が高い。まずこれを入れてから他を足す",
            "cost": "低",
            "risk": "ほぼ無い。ただし種類が少ないので、これ単体では上限がある",
        })
    return hypotheses


def suggest_missing_flag_hypotheses(missing_df: pd.DataFrame) -> list[dict]:
    """欠損が多い列は、欠損そのものが情報を持っている可能性がある。"""
    hypotheses = []
    high_missing_df = missing_df[missing_df["train_ratio"] >= HIGH_MISSING_RATIO]

    for _, row in high_missing_df.iterrows():
        hypotheses.append({
            "observation": f"{row['column']} の欠損率は train {row['train_ratio']:.1%} / test {row['test_ratio']:.1%}",
            "proposed_transform": f"{row['column']} が欠損かどうかの 0/1 フラグ列を作る",
            "expected_effect": "欠損の有無自体が結果と関係していれば効く",
            "cost": "低",
            "risk": "欠損がランダムに発生しているだけなら効かない",
        })
    return hypotheses


def suggest_string_split_hypotheses(categoricals_df: pd.DataFrame, train_rows: int) -> list[dict]:
    """ほぼ全行が違う値の文字列列は、そのままでは使えないので分解する。"""
    hypotheses = []
    nearly_unique_df = categoricals_df[categoricals_df["unique_ratio_train"] >= NEARLY_UNIQUE_RATIO]

    for _, row in nearly_unique_df.iterrows():
        hypotheses.append({
            "observation": f"{row['column']} は {train_rows} 行中 {row['n_unique_train']} 種類（ほぼ全行が別の値）",
            "proposed_transform": f"{row['column']} を文字列として分解する（記号区切り、接頭辞、文字数など）",
            "expected_effect": "そのままでは使えないが、共通部分を取り出せば意味のあるカテゴリになる",
            "cost": "中",
            "risk": "分解ルールが恣意的になりやすく、過学習しやすい",
        })
    return hypotheses


def suggest_unseen_category_hypotheses(categoricals_df: pd.DataFrame) -> list[dict]:
    """test にしか無い値がある列は、未知カテゴリの扱いを決めておく必要がある。"""
    hypotheses = []

    # ほぼ全行が違う値の列（Name など）は「test だけの値」があって当たり前なので対象外にする
    normal_df = categoricals_df[categoricals_df["unique_ratio_train"] < NEARLY_UNIQUE_RATIO]
    has_unseen_df = normal_df[normal_df["only_in_test"] > 0]

    for _, row in has_unseen_df.iterrows():
        hypotheses.append({
            "observation": f"{row['column']} に test だけに現れる値が {row['only_in_test']} 種類ある",
            "proposed_transform": "珍しい値を「その他」にまとめてから、頻度に置き換える",
            "expected_effect": "未知の値でも壊れず、学習時と同じ扱いができる",
            "cost": "低",
            "risk": "まとめすぎると元の情報が消える",
        })
    return hypotheses


def suggest_group_size_hypotheses(group_candidates_df: pd.DataFrame) -> list[dict]:
    """複数行が値を共有する列は、グループの大きさ自体が特徴量になる。"""
    hypotheses = []

    for _, row in group_candidates_df.iterrows():
        hypotheses.append({
            "observation": f"{row['column']} は {row['n_groups']} 種類で、最大 {row['max_group_size']} 行が同じ値を共有",
            "proposed_transform": f"{row['column']} ごとの行数（グループの大きさ）を列にする",
            "expected_effect": "同じグループの行はまとまって同じ結果になりやすい可能性がある",
            "cost": "低",
            "risk": "グループが train と valid にまたがると CV が甘くなる（GroupKFold の検討が必要）",
        })
    return hypotheses


def suggest_skew_transform_hypotheses(train_df: pd.DataFrame) -> list[dict]:
    """分布が大きく偏っている数値列は、対数変換などで分布をならすと効くことがある。"""
    hypotheses = []
    numeric_columns = train_df.select_dtypes(include="number").columns

    for column_name in numeric_columns:
        if column_name in (TARGET_COL, ID_COL):
            continue

        skewness = train_df[column_name].skew()
        if abs(skewness) < HIGH_SKEWNESS:
            continue

        hypotheses.append({
            "observation": f"{column_name} の歪度は {skewness:.2f}（左右に大きく偏っている）",
            "proposed_transform": f"{column_name} を対数変換するか、順位・ビンに置き換える",
            "expected_effect": "極端な値の影響が小さくなる",
            "cost": "低",
            "risk": "決定木モデルは大小関係しか見ないため、効果が出ないことも多い",
        })
    return hypotheses


def build_hypotheses(
    train_df: pd.DataFrame,
    missing_df: pd.DataFrame,
    categoricals_df: pd.DataFrame,
    category_spread: dict,
    group_candidates_df: pd.DataFrame,
) -> list[dict]:
    """上の suggest_* 関数をすべて呼び出し、1 つのリストにまとめる。"""
    hypotheses = []
    hypotheses += suggest_strong_category_hypotheses(category_spread)
    hypotheses += suggest_missing_flag_hypotheses(missing_df)
    hypotheses += suggest_string_split_hypotheses(categoricals_df, train_rows=len(train_df))
    hypotheses += suggest_unseen_category_hypotheses(categoricals_df)
    hypotheses += suggest_group_size_hypotheses(group_candidates_df)
    hypotheses += suggest_skew_transform_hypotheses(train_df)
    return hypotheses


# ============================================================
# 8. CV の設計方針
# ============================================================

def build_cv_design_notes(train_df: pd.DataFrame, target: dict, group_candidates_df: pd.DataFrame) -> dict:
    """CV をどう切るべきかの判断材料をまとめる。"""
    # クラスの偏りを見る（一番少ないクラスの割合）
    minority_ratio = min(target["class_ratio"].values())
    is_classification = target["n_unique"] <= 20
    group_column_candidates = group_candidates_df["column"].tolist()

    # 判断: 分類でクラスに偏りがあるなら層化する
    if is_classification:
        recommendation = (
            f"分類タスクで少数クラスが {minority_ratio:.1%} を占める。"
            f"StratifiedKFold で {TARGET_COL} を層化するのが妥当。"
        )
    else:
        recommendation = "回帰タスクとみられるため KFold を基本とする。"

    # グループ候補があれば注意を追記する
    if group_column_candidates:
        candidates_text = ", ".join(group_column_candidates)
        recommendation += (
            f" ただし {candidates_text} は複数行で値を共有しているため、"
            "これらを使った集約特徴量を作る場合は GroupKFold も検討すること。"
        )

    return {
        "n_rows": len(train_df),
        "target_minority_ratio": minority_ratio,
        "is_classification": is_classification,
        "stratify_column": TARGET_COL,
        "group_column_candidates": group_column_candidates,
        "time_column_candidates": [],
        "recommendation": recommendation,
    }


def main() -> None:
    """EDA を実行してレポートを保存する。"""
    train_df, test_df = load_data()

    print("=" * 60)
    print("1. データの大きさ")
    print("=" * 60)
    overview = summarize_shape(train_df, test_df)
    print(f"train: {overview['train_rows']} 行 x {overview['train_cols']} 列")
    print(f"test : {overview['test_rows']} 行 x {overview['test_cols']} 列")

    print()
    print("=" * 60)
    print("2. 欠損値（train と test の比較）")
    print("=" * 60)
    missing_df = summarize_missing(train_df, test_df)
    for _, row in missing_df.iterrows():
        print(f"{row['column']:15s} train {row['train_ratio']:6.1%} / test {row['test_ratio']:6.1%}")

    print()
    print("=" * 60)
    print("3. 目的変数の分布")
    print("=" * 60)
    target = summarize_target(train_df)
    for class_value, ratio in target["class_ratio"].items():
        count = target["class_counts"][class_value]
        print(f"{TARGET_COL} = {class_value}: {count} 件 ({ratio:.1%})")

    print()
    print("=" * 60)
    print("4. 数値列と目的変数の相関")
    print("=" * 60)
    correlation_df = summarize_numeric_correlation(train_df)
    for _, row in correlation_df.iterrows():
        print(f"{row['column']:15s} {row['correlation']:+.4f}")

    print()
    print("=" * 60)
    print("4-2. カテゴリ列ごとの目的変数の平均（数値の相関では見えない列を補う）")
    print("=" * 60)
    category_relation_df = summarize_category_target_relation(train_df)
    category_spread = compute_category_spread(category_relation_df)
    for column_name, group in category_relation_df.groupby("column"):
        print(f"{column_name}（差 {category_spread.get(column_name, 0.0):.3f}）")
        for _, row in group.iterrows():
            print(f"    {row['category']:10s} 平均 {row['target_mean']:.3f}  ({row['n_rows']} 行)")

    print()
    print("=" * 60)
    print("5. カテゴリ列")
    print("=" * 60)
    categoricals_df = summarize_categoricals(train_df, test_df)
    for _, row in categoricals_df.iterrows():
        print(
            f"{row['column']:15s} {row['n_unique_train']:4d} 種類 "
            f"(train のみ {row['only_in_train']} / test のみ {row['only_in_test']})"
        )

    print()
    print("=" * 60)
    print("6. 行の構造（CV の設計に使う）")
    print("=" * 60)
    id_and_duplicates = check_id_and_duplicates(train_df)
    group_candidates_df = find_group_candidates(train_df)
    print(f"{ID_COL} はすべて別の値か: {id_and_duplicates['id_is_unique']}")
    print(f"完全に重複した行の数: {id_and_duplicates['duplicated_rows_excluding_id']}")
    for _, row in group_candidates_df.iterrows():
        print(f"グループ候補 {row['column']}: {row['n_groups']} 種類 / 最大 {row['max_group_size']} 行")

    print()
    print("=" * 60)
    print("7. 特徴量の方針案")
    print("=" * 60)
    hypotheses = build_hypotheses(train_df, missing_df, categoricals_df, category_spread, group_candidates_df)
    for number, hypothesis in enumerate(hypotheses, start=1):
        print(f"[{number}] {hypothesis['observation']}")
        print(f"    -> {hypothesis['proposed_transform']}")

    cv_design_notes = build_cv_design_notes(train_df, target, group_candidates_df)
    print()
    print("=" * 60)
    print("8. CV の設計方針")
    print("=" * 60)
    print(cv_design_notes["recommendation"])

    # 表(DataFrame)は to_dict(orient="records") で「1 行 1 辞書」のリストに変換してから JSON に保存する
    report = {
        "target_col": TARGET_COL,
        "id_col": ID_COL,
        "data_overview": overview,
        "missing": missing_df.to_dict(orient="records"),
        "target": target,
        "correlations": correlation_df.to_dict(orient="records"),
        "category_target_relation": category_relation_df.to_dict(orient="records"),
        "category_spread": category_spread,
        "categoricals": categoricals_df.to_dict(orient="records"),
        "row_structure": {
            **id_and_duplicates,
            "group_column_candidates": group_candidates_df.to_dict(orient="records"),
        },
        "cv_design_notes": cv_design_notes,
        "hypotheses": hypotheses,
    }

    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"レポートを保存しました: {REPORT_PATH}")


if __name__ == "__main__":
    main()
