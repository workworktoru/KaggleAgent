from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_FEATURE_PATH = ROOT_DIR / "data" / "processed" / "train_features.csv"
TEST_FEATURE_PATH = ROOT_DIR / "data" / "processed" / "test_features.csv"
PRED_DIR = ROOT_DIR / "predictions"
REPORT_PATH = Path(__file__).resolve().parent / "train_cat_report.json"
TARGET_COL = "Survived"
MODEL_NAME = "cat"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CatBoost model with OOF prediction output.")
    parser.add_argument("--train", type=str, default=str(TRAIN_FEATURE_PATH), help="Path to train feature CSV.")
    parser.add_argument("--test", type=str, default=str(TEST_FEATURE_PATH), help="Path to test feature CSV.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of StratifiedKFold splits.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def load_data(train_path: Path, test_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not train_path.exists():
        raise FileNotFoundError(f"Train feature file not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test feature file not found: {test_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if TARGET_COL not in train_df.columns:
        raise KeyError(f"Target column '{TARGET_COL}' is missing in train features.")
    if TARGET_COL in test_df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' must not be present in test features.")

    return train_df, test_df


def create_model(seed: int):
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise ImportError(
            "catboost is not installed. Install it with: pip install catboost"
        ) from exc

    model = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.03,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=seed,
        l2_leaf_reg=3.0,
        subsample=0.9,
        min_data_in_leaf=10,
        verbose=False,
        allow_writing_files=False,
    )
    return model


def train_and_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_splits: int,
    seed: int,
) -> dict[str, Any]:
    feature_cols = [c for c in train_df.columns if c != TARGET_COL]

    x = train_df[feature_cols].copy()
    y = train_df[TARGET_COL].astype(int).copy()
    x_test = test_df[feature_cols].copy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_pred = np.zeros(len(train_df), dtype=float)
    test_pred_folds: list[np.ndarray] = []
    fold_scores: list[float] = []
    feature_importance = np.zeros(len(feature_cols), dtype=float)

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(x, y), start=1):
        x_tr, x_va = x.iloc[tr_idx], x.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        model = create_model(seed + fold_idx)
        model.fit(
            x_tr,
            y_tr,
            eval_set=(x_va, y_va),
            use_best_model=True,
            early_stopping_rounds=100,
        )

        va_pred = model.predict_proba(x_va)[:, 1]
        te_pred = model.predict_proba(x_test)[:, 1]

        oof_pred[va_idx] = va_pred
        test_pred_folds.append(te_pred)

        fold_auc = roc_auc_score(y_va, va_pred)
        fold_scores.append(float(fold_auc))
        print(f"Fold {fold_idx} AUC: {fold_auc:.6f}")

        feature_importance += model.get_feature_importance() / n_splits

    cv_auc = float(roc_auc_score(y, oof_pred))
    print(f"Average CV AUC (OOF): {cv_auc:.6f}")

    test_pred = np.mean(np.vstack(test_pred_folds), axis=0)

    fi_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": feature_importance,
        }
    ).sort_values("importance", ascending=False)

    return {
        "feature_cols": feature_cols,
        "oof_pred": oof_pred,
        "test_pred": test_pred,
        "fold_scores": fold_scores,
        "cv_auc": cv_auc,
        "feature_importance_df": fi_df,
    }


def save_outputs(result: dict[str, Any]) -> dict[str, str]:
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    oof_npy = PRED_DIR / f"oof_{MODEL_NAME}.npy"
    test_npy = PRED_DIR / f"test_{MODEL_NAME}.npy"
    oof_csv = PRED_DIR / f"oof_{MODEL_NAME}.csv"
    test_csv = PRED_DIR / f"test_{MODEL_NAME}.csv"
    fi_csv = PRED_DIR / f"feature_importance_{MODEL_NAME}.csv"

    np.save(oof_npy, result["oof_pred"])
    np.save(test_npy, result["test_pred"])
    pd.DataFrame({"oof_pred": result["oof_pred"]}).to_csv(oof_csv, index=False)
    pd.DataFrame({"test_pred": result["test_pred"]}).to_csv(test_csv, index=False)
    result["feature_importance_df"].to_csv(fi_csv, index=False)

    report = {
        "model": MODEL_NAME,
        "metric": "roc_auc",
        "fold_scores": [round(float(s), 6) for s in result["fold_scores"]],
        "cv_score": round(float(result["cv_auc"]), 6),
        "n_features": len(result["feature_cols"]),
        "outputs": {
            "oof_npy": str(oof_npy),
            "test_npy": str(test_npy),
            "oof_csv": str(oof_csv),
            "test_csv": str(test_csv),
            "feature_importance_csv": str(fi_csv),
        },
    }

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report["outputs"]


def main() -> None:
    args = parse_args()

    train_df, test_df = load_data(Path(args.train), Path(args.test))
    result = train_and_predict(
        train_df=train_df,
        test_df=test_df,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    outputs = save_outputs(result)

    print("Saved prediction files:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")
    print(f"Training report saved: {REPORT_PATH}")


if __name__ == "__main__":
    main()