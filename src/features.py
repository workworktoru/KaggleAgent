from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT_DIR / "data" / "train.csv"
TEST_PATH = ROOT_DIR / "data" / "test.csv"
EDA_REPORT_PATH = Path(__file__).resolve().parent / "eda_report.json"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TRAIN_FEATURE_PATH = PROCESSED_DIR / "train_features.csv"
TEST_FEATURE_PATH = PROCESSED_DIR / "test_features.csv"
REPORT_PATH = Path(__file__).resolve().parent / "feature_report.json"
TARGET_COL = "Survived"


@dataclass
class FeatureBuilder:
    age_global_median: float = 0.0
    fare_global_median: float = 0.0
    embarked_mode: str = "S"
    age_median_by_group: dict[tuple[str, int, str], float] = field(default_factory=dict)
    title_freq_map: dict[str, float] = field(default_factory=dict)
    ticket_prefix_freq_map: dict[str, float] = field(default_factory=dict)
    cabin_deck_freq_map: dict[str, float] = field(default_factory=dict)
    embarked_freq_map: dict[str, float] = field(default_factory=dict)
    ticket_group_size_map: dict[str, int] = field(default_factory=dict)
    common_ticket_prefixes: set[str] = field(default_factory=set)
    name_length_bins: list[float] = field(default_factory=list)
    fare_bins: list[float] = field(default_factory=list)
    age_bins: list[float] = field(default_factory=list)

    def fit(self, train_df: pd.DataFrame) -> "FeatureBuilder":
        work = train_df.copy()
        title = self._extract_title(work["Name"])
        ticket_prefix_raw = self._extract_ticket_prefix(work["Ticket"])
        self.common_ticket_prefixes = self._common_categories(ticket_prefix_raw, min_count=10)
        ticket_prefix = self._apply_rare_label(ticket_prefix_raw, self.common_ticket_prefixes, "RARE")
        cabin_deck = self._extract_cabin_deck(work["Cabin"])
        embarked = work["Embarked"].fillna("Missing").astype(str)

        self.age_global_median = float(work["Age"].median())
        self.fare_global_median = float(work["Fare"].median())
        self.embarked_mode = str(work["Embarked"].mode(dropna=True).iloc[0])

        grouped = pd.DataFrame(
            {
                "Sex": work["Sex"].astype(str),
                "Pclass": work["Pclass"].astype(int),
                "Title": title,
                "Age": work["Age"],
            }
        ).groupby(["Sex", "Pclass", "Title"], dropna=False)["Age"].median()
        self.age_median_by_group = {
            (str(sex), int(pclass), str(title_value)): float(age)
            for (sex, pclass, title_value), age in grouped.items()
            if not pd.isna(age)
        }

        self.title_freq_map = self._freq_map(title)
        self.ticket_prefix_freq_map = self._freq_map(ticket_prefix)
        self.cabin_deck_freq_map = self._freq_map(cabin_deck)
        self.embarked_freq_map = self._freq_map(embarked)
        self.ticket_group_size_map = {
            str(k): int(v) for k, v in work["Ticket"].astype(str).value_counts(dropna=False).items()
        }

        self.name_length_bins = self._quantile_bins(work["Name"].astype(str).str.len())
        self.fare_bins = self._quantile_bins(work["Fare"].fillna(self.fare_global_median))
        self.age_bins = self._quantile_bins(work["Age"].fillna(self.age_global_median))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        title = self._extract_title(work["Name"])
        ticket = work["Ticket"].astype(str)
        ticket_prefix_raw = self._extract_ticket_prefix(work["Ticket"])
        ticket_prefix = self._apply_rare_label(ticket_prefix_raw, self.common_ticket_prefixes, "RARE")
        cabin_deck = self._extract_cabin_deck(work["Cabin"])
        embarked_filled = work["Embarked"].fillna(self.embarked_mode).astype(str)

        age_imputed = self._impute_age(work, title)
        fare_imputed = work["Fare"].fillna(self.fare_global_median).astype(float)
        family_size = work["SibSp"].fillna(0).astype(int) + work["Parch"].fillna(0).astype(int) + 1
        ticket_group_size = ticket.map(self.ticket_group_size_map).fillna(1).astype(int)
        fare_per_person = fare_imputed / family_size.replace(0, 1)
        cabin_count = work["Cabin"].fillna("").astype(str).str.split().str.len().replace(0, 1)

        features = pd.DataFrame(index=work.index)
        features["PassengerId"] = work["PassengerId"].astype(int)
        features["Pclass"] = work["Pclass"].astype(int)
        features["Sex_male"] = work["Sex"].map({"male": 1, "female": 0}).fillna(0).astype(int)
        features["Age"] = age_imputed
        features["Fare"] = fare_imputed
        features["Fare_log1p"] = np.log1p(fare_imputed)
        features["SibSp"] = work["SibSp"].fillna(0).astype(int)
        features["Parch"] = work["Parch"].fillna(0).astype(int)
        features["FamilySize"] = family_size.astype(int)
        features["IsAlone"] = (family_size == 1).astype(int)
        features["FamilySizeBin"] = pd.cut(
            family_size,
            bins=[0, 1, 4, 20],
            labels=[0, 1, 2],
            include_lowest=True,
        ).astype(int)

        features["FarePerPerson"] = fare_per_person
        features["NameLength"] = work["Name"].astype(str).str.len().astype(int)
        features["NameLengthBin"] = self._apply_bins(features["NameLength"], self.name_length_bins)
        features["TicketGroupSize"] = ticket_group_size
        features["TicketNumDigits"] = (
            ticket.str.replace(r"\D", "", regex=True).str.len().clip(upper=8).astype(int)
        )
        features["TicketGroupSizeBin"] = pd.cut(
            ticket_group_size,
            bins=[0, 1, 2, 20],
            labels=[0, 1, 2],
            include_lowest=True,
        ).astype(int)

        features["HasCabin"] = work["Cabin"].notna().astype(int)
        features["CabinCount"] = cabin_count.astype(int)
        features["CabinDeck"] = self._label_encode_dynamic(cabin_deck, ["U", "A", "B", "C", "D", "E", "F", "G", "T"])
        features["TicketPrefix"] = self._label_encode_dynamic(ticket_prefix, ["NONE"])
        features["Title"] = self._label_encode_dynamic(title, ["Mr", "Miss", "Mrs", "Master", "Officer", "Royalty", "Unknown"])
        features["Embarked"] = self._label_encode_dynamic(embarked_filled, ["S", "C", "Q", "Missing"])

        features["AgeBin"] = self._apply_bins(age_imputed, self.age_bins)
        features["FareBin"] = self._apply_bins(fare_imputed, self.fare_bins)
        features["ChildFlag"] = (age_imputed < 16).astype(int)
        features["SeniorFlag"] = (age_imputed >= 60).astype(int)

        features["AgeMissing"] = work["Age"].isna().astype(int)
        features["FareMissing"] = work["Fare"].isna().astype(int)
        features["EmbarkedMissing"] = work["Embarked"].isna().astype(int)
        features["CabinMissing"] = work["Cabin"].isna().astype(int)

        features["TitleFreq"] = title.map(self.title_freq_map).fillna(0.0)
        features["TicketPrefixFreq"] = ticket_prefix.map(self.ticket_prefix_freq_map).fillna(0.0)
        features["CabinDeckFreq"] = cabin_deck.map(self.cabin_deck_freq_map).fillna(0.0)
        features["EmbarkedFreq"] = embarked_filled.map(self.embarked_freq_map).fillna(0.0)

        features["Pclass_Sex_interaction"] = features["Pclass"] * features["Sex_male"]
        features["Age_Class_interaction"] = age_imputed * features["Pclass"]
        features["Age_Fare_interaction"] = age_imputed * features["Fare_log1p"]
        features["Pclass_Fare_interaction"] = features["Pclass"] * features["FarePerPerson"]
        features["FamilyFareInteraction"] = features["FamilySize"] * features["FarePerPerson"]

        if TARGET_COL in work.columns:
            features[TARGET_COL] = work[TARGET_COL].astype(int)

        return features

    def _impute_age(self, df: pd.DataFrame, title: pd.Series) -> pd.Series:
        result = df["Age"].copy()
        for idx in result[result.isna()].index:
            key = (str(df.at[idx, "Sex"]), int(df.at[idx, "Pclass"]), str(title.at[idx]))
            result.at[idx] = self.age_median_by_group.get(key, self.age_global_median)
        return result.astype(float)

    @staticmethod
    def _extract_title(name_series: pd.Series) -> pd.Series:
        title = name_series.astype(str).str.extract(r",\s*([^\.]+)\.", expand=False).fillna("Unknown").str.strip()
        return title.replace(
            {
                "Mlle": "Miss",
                "Ms": "Miss",
                "Mme": "Mrs",
                "Lady": "Royalty",
                "Countess": "Royalty",
                "Dona": "Royalty",
                "Don": "Royalty",
                "Sir": "Royalty",
                "Jonkheer": "Royalty",
                "Capt": "Officer",
                "Col": "Officer",
                "Major": "Officer",
                "Dr": "Officer",
                "Rev": "Officer",
            }
        )

    @staticmethod
    def _extract_ticket_prefix(ticket_series: pd.Series) -> pd.Series:
        cleaned = ticket_series.fillna("NONE").astype(str).str.upper().str.replace(r"\.|/", " ", regex=True)
        return cleaned.str.extract(r"([A-Z]+)", expand=False).fillna("NONE")

    @staticmethod
    def _extract_cabin_deck(cabin_series: pd.Series) -> pd.Series:
        return cabin_series.fillna("U").astype(str).str[0]

    @staticmethod
    def _freq_map(series: pd.Series) -> dict[str, float]:
        freq = series.astype(str).value_counts(normalize=True, dropna=False)
        return {str(k): float(v) for k, v in freq.items()}

    @staticmethod
    def _quantile_bins(series: pd.Series, bins: int = 4) -> list[float]:
        quantiles = np.unique(np.quantile(series.to_numpy(dtype=float), np.linspace(0.0, 1.0, bins + 1)))
        if len(quantiles) < 2:
            return [float(series.min()) - 1e-9, float(series.max()) + 1e-9]
        quantiles[0] = quantiles[0] - 1e-9
        quantiles[-1] = quantiles[-1] + 1e-9
        return [float(value) for value in quantiles]

    @staticmethod
    def _apply_bins(series: pd.Series, bin_edges: list[float]) -> pd.Series:
        labels = list(range(len(bin_edges) - 1))
        clipped = series.astype(float).clip(lower=bin_edges[0] + 1e-12, upper=bin_edges[-1] - 1e-12)
        return pd.cut(clipped, bins=bin_edges, labels=labels, include_lowest=True).astype(int)

    @staticmethod
    def _label_encode_dynamic(series: pd.Series, preferred_order: list[str]) -> pd.Series:
        ordered_values: list[str] = []
        for value in preferred_order + series.astype(str).tolist():
            if value not in ordered_values:
                ordered_values.append(value)
        mapping = {value: idx for idx, value in enumerate(ordered_values)}
        return series.astype(str).map(mapping).fillna(-1).astype(int)

    @staticmethod
    def _common_categories(series: pd.Series, min_count: int) -> set[str]:
        counts = series.astype(str).value_counts(dropna=False)
        return {str(category) for category, count in counts.items() if int(count) >= min_count}

    @staticmethod
    def _apply_rare_label(series: pd.Series, common_categories: set[str], rare_label: str) -> pd.Series:
        return series.astype(str).where(series.astype(str).isin(common_categories), other=rare_label)


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path)


def load_eda_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_feature_frames(train_features: pd.DataFrame, test_features: pd.DataFrame) -> dict[str, Any]:
    train_feature_cols = [column for column in train_features.columns if column != TARGET_COL]
    if train_feature_cols != list(test_features.columns):
        missing_in_test = sorted(set(train_feature_cols) - set(test_features.columns))
        extra_in_test = sorted(set(test_features.columns) - set(train_feature_cols))
        raise ValueError(
            "Train/Test feature column mismatch: "
            f"missing_in_test={missing_in_test}, extra_in_test={extra_in_test}"
        )

    return {
        "train_has_target": bool(TARGET_COL in train_features.columns),
        "test_has_target": bool(TARGET_COL in test_features.columns),
        "train_missing_values_total": int(train_features.isna().sum().sum()),
        "test_missing_values_total": int(test_features.isna().sum().sum()),
        "feature_columns": train_feature_cols,
    }


def run_feature_engineering() -> dict[str, Any]:
    train_df = load_csv(TRAIN_PATH)
    test_df = load_csv(TEST_PATH)
    eda_report = load_eda_report(EDA_REPORT_PATH)

    if TARGET_COL not in train_df.columns:
        raise KeyError(f"Target column '{TARGET_COL}' not found in train data")

    builder = FeatureBuilder().fit(train_df)
    train_features = builder.transform(train_df)
    test_features = builder.transform(test_df)
    checks = validate_feature_frames(train_features, test_features)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_features.to_csv(TRAIN_FEATURE_PATH, index=False)
    test_features.to_csv(TEST_FEATURE_PATH, index=False)

    report = {
        "input": {
            "train_path": str(TRAIN_PATH),
            "test_path": str(TEST_PATH),
            "eda_report_path": str(EDA_REPORT_PATH),
        },
        "output": {
            "train_features_path": str(TRAIN_FEATURE_PATH),
            "test_features_path": str(TEST_FEATURE_PATH),
        },
        "shape": {
            "train_features": [int(train_features.shape[0]), int(train_features.shape[1])],
            "test_features": [int(test_features.shape[0]), int(test_features.shape[1])],
        },
        "adopted_features": [column for column in train_features.columns if column != TARGET_COL],
        "feature_groups": {
            "basic": True,
            "family": True,
            "name": True,
            "ticket": True,
            "cabin": True,
            "interaction": True,
            "missing_signal": True,
            "frequency": True,
            "binned": True,
        },
        "excluded_features": [],
        "imputation_rules": {
            "Age": {
                "strategy": "median_by_(Sex,Pclass,Title)_fallback_global",
                "global_median": builder.age_global_median,
            },
            "Fare": {
                "strategy": "global_median",
                "global_median": builder.fare_global_median,
            },
            "Embarked": {
                "strategy": "mode",
                "mode": builder.embarked_mode,
            },
            "TicketPrefix": {
                "strategy": "rare_category_grouping",
                "rare_label": "RARE",
                "min_count": 10,
            },
            "Cabin": {
                "strategy": "deck_extraction_missing_as_U",
                "missing_label": "U",
            },
        },
        "columns": {
            "feature_columns": checks["feature_columns"],
            "target_column": TARGET_COL,
        },
        "checks": {
            "train_has_target": checks["train_has_target"],
            "test_has_target": checks["test_has_target"],
            "train_missing_values_total": checks["train_missing_values_total"],
            "test_missing_values_total": checks["test_missing_values_total"],
        },
        "strategies_used": {
            "string_decomposition": ["Title", "TicketPrefix", "TicketNumDigits", "CabinDeck", "NameLength"],
            "frequency_aggregation": ["TitleFreq", "TicketPrefixFreq", "CabinDeckFreq", "EmbarkedFreq", "TicketGroupSize"],
            "numeric_transformation": ["Fare_log1p", "FarePerPerson", "AgeBin", "FareBin"],
            "interaction_features": [
                "Pclass_Sex_interaction",
                "Age_Class_interaction",
                "Age_Fare_interaction",
                "Pclass_Fare_interaction",
                "FamilyFareInteraction",
            ],
            "missingness_signal": ["AgeMissing", "FareMissing", "EmbarkedMissing", "CabinMissing", "HasCabin"],
        },
        "eda_alignment": {
            "feature_acquisition_strategies": eda_report.get("feature_acquisition_strategies", []),
            "column_role_candidates": eda_report.get("column_role_candidates", {}),
        },
        "leakage_note": (
            "このスクリプトでは、補完統計量・頻度・ビン境界・カテゴリ写像は train のみで fit し、test には transform のみを適用しています。"
            "CV 学習時は各 fold の train 部分で同じ fit/transform を再実行してください。"
        ),
    }

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    return report


def main() -> None:
    report = run_feature_engineering()
    print(f"Feature report saved: {REPORT_PATH}")
    print(
        "Train features shape:",
        tuple(report["shape"]["train_features"]),
        "Test features shape:",
        tuple(report["shape"]["test_features"]),
    )


if __name__ == "__main__":
    main()
