from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT_DIR / "data" / "train.csv"
TEST_PATH = ROOT_DIR / "data" / "test.csv"
OUTPUT_PATH = Path(__file__).resolve().parent / "eda_report.json"
TARGET_COL = "Survived"


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path)


def dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024**2))
    dtype_counts = {str(k): int(v) for k, v in df.dtypes.astype(str).value_counts().items()}
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": round(memory_mb, 6),
        "dtype_counts": dtype_counts,
    }


def missing_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    total_rows = max(len(df), 1)
    result: dict[str, dict[str, float]] = {}
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        result[col] = {
            "missing_count": missing_count,
            "missing_ratio": round(float(missing_count / total_rows), 6),
        }
    return result


def compare_missing(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    train_missing = missing_stats(train_df)
    test_missing = missing_stats(test_df)
    all_columns = sorted(set(train_df.columns) | set(test_df.columns))

    comparison: dict[str, dict[str, float | int | None]] = {}
    for col in all_columns:
        train_info = train_missing.get(col)
        test_info = test_missing.get(col)
        comparison[col] = {
            "train_missing_count": train_info["missing_count"] if train_info else None,
            "train_missing_ratio": train_info["missing_ratio"] if train_info else None,
            "test_missing_count": test_info["missing_count"] if test_info else None,
            "test_missing_ratio": test_info["missing_ratio"] if test_info else None,
            "ratio_diff_train_minus_test": (
                round(float((train_info["missing_ratio"] if train_info else 0.0) - (test_info["missing_ratio"] if test_info else 0.0)), 6)
                if train_info or test_info
                else None
            ),
        }
    return comparison


def target_distribution(train_df: pd.DataFrame, target_col: str) -> dict[str, Any]:
    if target_col not in train_df.columns:
        raise KeyError(f"Target column '{target_col}' not found in train data")

    target_series = train_df[target_col]
    value_counts = target_series.value_counts(dropna=False).sort_index()
    normalized = target_series.value_counts(normalize=True, dropna=False).sort_index()

    counts = {str(k): int(v) for k, v in value_counts.items()}
    ratios = {str(k): round(float(v), 6) for k, v in normalized.items()}

    imbalance_ratio = None
    if len(value_counts) >= 2 and value_counts.min() > 0:
        imbalance_ratio = round(float(value_counts.max() / value_counts.min()), 6)

    iqr_outlier_info: dict[str, Any] | None = None
    if pd.api.types.is_numeric_dtype(target_series):
        q1 = float(target_series.quantile(0.25))
        q3 = float(target_series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (target_series < lower) | (target_series > upper)
        iqr_outlier_info = {
            "q1": round(q1, 6),
            "q3": round(q3, 6),
            "iqr": round(iqr, 6),
            "lower_bound": round(float(lower), 6),
            "upper_bound": round(float(upper), 6),
            "outlier_count": int(outlier_mask.sum()),
            "outlier_ratio": round(float(outlier_mask.mean()), 6),
        }

    return {
        "target_column": target_col,
        "counts": counts,
        "ratios": ratios,
        "class_imbalance_ratio_max_to_min": imbalance_ratio,
        "iqr_outlier_check": iqr_outlier_info,
    }


def numeric_summary(df: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    summary: dict[str, dict[str, float | int | None]] = {}

    for col in numeric_cols:
        series = df[col]
        desc = {
            "count": int(series.count()),
            "mean": _safe_round(series.mean()),
            "std": _safe_round(series.std()),
            "min": _safe_round(series.min()),
            "q25": _safe_round(series.quantile(0.25)),
            "median": _safe_round(series.median()),
            "q75": _safe_round(series.quantile(0.75)),
            "max": _safe_round(series.max()),
        }
        summary[col] = desc

    return summary


def numeric_target_correlation_top5(train_df: pd.DataFrame, target_col: str) -> list[dict[str, float | str]]:
    if target_col not in train_df.columns:
        return []

    numeric_df = train_df.select_dtypes(include=[np.number]).copy()
    if target_col not in numeric_df.columns:
        return []

    corr_series = numeric_df.corr(numeric_only=True)[target_col].drop(labels=[target_col], errors="ignore")
    corr_series = corr_series.dropna()

    top5 = corr_series.reindex(corr_series.abs().sort_values(ascending=False).index).head(5)
    return [
        {
            "feature": str(feature),
            "correlation": round(float(value), 6),
            "abs_correlation": round(float(abs(value)), 6),
        }
        for feature, value in top5.items()
    ]


def categorical_stats(df: pd.DataFrame, top_n: int = 10) -> dict[str, Any]:
    cat_cols = df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    stats: dict[str, Any] = {}

    for col in cat_cols:
        series = df[col]
        value_counts = series.value_counts(dropna=False).head(top_n)
        total_rows = max(len(series), 1)
        top_values = [
            {
                "value": _serialize_key(k),
                "count": int(v),
                "ratio": round(float(v / total_rows), 6),
            }
            for k, v in value_counts.items()
        ]

        stats[col] = {
            "unique_count": int(series.nunique(dropna=True)),
            "missing_count": int(series.isna().sum()),
            "top_values": top_values,
        }

    return stats


def high_missing_columns(missing_comparison: dict[str, dict[str, float | int | None]], threshold: float = 0.3) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for col, info in missing_comparison.items():
        train_ratio = info.get("train_missing_ratio")
        test_ratio = info.get("test_missing_ratio")
        if (isinstance(train_ratio, float) and train_ratio >= threshold) or (
            isinstance(test_ratio, float) and test_ratio >= threshold
        ):
            result.append(
                {
                    "column": col,
                    "train_missing_ratio": train_ratio,
                    "test_missing_ratio": test_ratio,
                }
            )
    return sorted(
        result,
        key=lambda x: max(
            x["train_missing_ratio"] if isinstance(x["train_missing_ratio"], float) else 0.0,
            x["test_missing_ratio"] if isinstance(x["test_missing_ratio"], float) else 0.0,
        ),
        reverse=True,
    )


def feature_engineering_hypotheses(train_df: pd.DataFrame, test_df: pd.DataFrame) -> list[str]:
    hypotheses: list[str] = []

    if "Cabin" in train_df.columns:
        hypotheses.append("Cabin の先頭文字（Deck）を抽出すると生存率差を説明できる可能性がある。")

    if "Name" in train_df.columns:
        hypotheses.append("Name から敬称（Mr, Mrs, Miss, Master など）を抽出すると年齢・社会属性の代理変数になる。")

    if {"SibSp", "Parch"}.issubset(train_df.columns):
        hypotheses.append("SibSp + Parch で FamilySize を作ると単身/大家族の生存傾向を捉えられる。")

    if "Ticket" in train_df.columns:
        hypotheses.append("Ticket のプレフィックスと同一チケット人数を特徴量化するとグループ行動の影響を取り込める。")

    if "Fare" in train_df.columns:
        hypotheses.append("Fare は歪みが強い可能性があるため log1p 変換で線形モデルの安定性が向上する。")

    if "Embarked" in train_df.columns:
        hypotheses.append("Embarked の欠損補完と one-hot 化で乗船港ごとの差異を利用できる。")

    if "Pclass" in train_df.columns and "Sex" in train_df.columns:
        hypotheses.append("Pclass と Sex の交互作用特徴量で社会階級×性別の非線形効果を捉えられる。")

    if not hypotheses:
        hypotheses.append("カテゴリ列の欠損フラグ付与と頻度エンコーディングを検討する。")

    return hypotheses


def feature_acquisition_strategies(train_df: pd.DataFrame, test_df: pd.DataFrame) -> list[dict[str, Any]]:
    strategies: list[dict[str, Any]] = []
    combined_columns = sorted(set(train_df.columns) | set(test_df.columns))
    missing_comparison = compare_missing(train_df, test_df)

    string_columns = [
        col for col in combined_columns if col in train_df.columns and pd.api.types.is_object_dtype(train_df[col])
    ]
    if string_columns:
        strategies.append(
            {
                "strategy_type": "string_decomposition",
                "applicable_columns": string_columns,
                "rule": "区切り記号、接頭辞、先頭文字、文字列長から部分情報を抽出する。",
                "evidence": "Name, Ticket, Cabin のような文字列列が存在し、高カーディナリティかつ意味的分解余地がある。",
                "validation_view": "抽出後のカテゴリ頻度、欠損率、OOF CV 指標の差分を確認する。",
            }
        )

    high_missing = [item["column"] for item in high_missing_columns(missing_comparison, threshold=0.15)]
    if high_missing:
        strategies.append(
            {
                "strategy_type": "missingness_signal",
                "applicable_columns": high_missing,
                "rule": "欠損フラグと欠損込みカテゴリを特徴量化し、欠損自体の情報量を検証する。",
                "evidence": "欠損率が高い列、または train/test で欠損率差がある列が確認された。",
                "validation_view": "欠損フラグ追加前後で CV 指標と重要度を比較する。",
            }
        )

    numeric_columns = [
        col for col in train_df.select_dtypes(include=[np.number]).columns.tolist() if col != TARGET_COL
    ]
    if numeric_columns:
        skew_candidates = []
        for col in numeric_columns:
            skew_value = train_df[col].dropna().skew()
            if pd.notna(skew_value) and abs(float(skew_value)) >= 1.0:
                skew_candidates.append({"column": col, "skew": round(float(skew_value), 6)})

        strategies.append(
            {
                "strategy_type": "numeric_transformation",
                "applicable_columns": numeric_columns,
                "rule": "歪みの強い数値列に対して log1p、ビニング、比率化、順位化を検討する。",
                "evidence": {
                    "skew_candidates": skew_candidates,
                },
                "validation_view": "変換前後で単体相関・重要度・OOF CV 指標の差分を比較する。",
            }
        )

    interaction_candidates = []
    if "Pclass" in combined_columns and "Sex" in combined_columns:
        interaction_candidates.append(["Pclass", "Sex"])
    if {"SibSp", "Parch"}.issubset(combined_columns):
        interaction_candidates.append(["SibSp", "Parch"])
    if {"Age", "Fare"}.issubset(combined_columns):
        interaction_candidates.append(["Age", "Fare"])

    if interaction_candidates:
        strategies.append(
            {
                "strategy_type": "feature_interaction",
                "applicable_columns": interaction_candidates,
                "rule": "列間の積、和、差、比率、同時出現パターンを特徴量化する。",
                "evidence": "数値列とカテゴリ列が混在しており、単独列では表現しにくい非線形関係の可能性がある。",
                "validation_view": "ベース特徴量のみの場合と相互作用追加後の CV 指標を比較する。",
            }
        )

    group_unit_candidates = []
    for col in ["Ticket", "Cabin", "Name", "PassengerId"]:
        if col in combined_columns:
            group_unit_candidates.append(col)

    if group_unit_candidates:
        strategies.append(
            {
                "strategy_type": "group_aggregation",
                "applicable_columns": group_unit_candidates,
                "rule": "同一キー単位の件数、頻度、グループサイズ、代表カテゴリを集約する。",
                "evidence": "識別子または準識別子になりうる列があり、個票を越えた単位の情報を持つ可能性がある。",
                "validation_view": "グループ集約特徴量が CV の安定性と重要度に寄与するかを確認する。",
            }
        )

    return strategies


def column_role_candidates(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, list[str]]:
    combined_columns = sorted(set(train_df.columns) | set(test_df.columns))
    roles = {
        "identifier_like": [],
        "string_parse_candidates": [],
        "group_key_candidates": [],
        "high_missing_candidates": [],
        "numeric_transform_candidates": [],
    }

    missing_comparison = compare_missing(train_df, test_df)
    for col in combined_columns:
        if col.lower().endswith("id"):
            roles["identifier_like"].append(col)
        if col in train_df.columns and pd.api.types.is_object_dtype(train_df[col]):
            roles["string_parse_candidates"].append(col)
            if train_df[col].nunique(dropna=True) < len(train_df):
                roles["group_key_candidates"].append(col)
        info = missing_comparison.get(col, {})
        train_ratio = info.get("train_missing_ratio")
        test_ratio = info.get("test_missing_ratio")
        if (isinstance(train_ratio, float) and train_ratio >= 0.15) or (isinstance(test_ratio, float) and test_ratio >= 0.15):
            roles["high_missing_candidates"].append(col)
        if col in train_df.columns and pd.api.types.is_numeric_dtype(train_df[col]) and col != TARGET_COL:
            roles["numeric_transform_candidates"].append(col)

    return roles


def _safe_round(value: Any, ndigits: int = 6) -> float | None:
    if pd.isna(value):
        return None
    return round(float(value), ndigits)


def _serialize_key(value: Any) -> str:
    if pd.isna(value):
        return "<MISSING>"
    return str(value)


def build_report(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    missing_comparison = compare_missing(train_df, test_df)

    report = {
        "dataset_summary": {
            "train": dataset_summary(train_df),
            "test": dataset_summary(test_df),
        },
        "missing": {
            "comparison": missing_comparison,
            "high_missing_columns": high_missing_columns(missing_comparison, threshold=0.3),
        },
        "target_distribution": target_distribution(train_df, TARGET_COL),
        "numeric_summary": {
            "train": numeric_summary(train_df),
            "test": numeric_summary(test_df),
        },
        "numeric_target_correlation_top5": numeric_target_correlation_top5(train_df, TARGET_COL),
        "categorical_stats": {
            "train": categorical_stats(train_df),
            "test": categorical_stats(test_df),
        },
        "feature_engineering_hypotheses": feature_engineering_hypotheses(train_df, test_df),
        "feature_acquisition_strategies": feature_acquisition_strategies(train_df, test_df),
        "column_role_candidates": column_role_candidates(train_df, test_df),
        "notes": {
            "leakage_prevention": "Train/Test を混在させた統計量は計算していません。比較はデータセット別に実施。",
            "target_in_test": "test.csv にはターゲット列 Survived が存在しないため、ターゲット関連分析は train のみ。",
        },
    }
    return report


def save_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def main() -> None:
    train_df = load_csv(TRAIN_PATH)
    test_df = load_csv(TEST_PATH)

    report = build_report(train_df, test_df)
    save_report(report, OUTPUT_PATH)

    print(f"EDA report saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
