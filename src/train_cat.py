from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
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
        iterations=600,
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
    seeds = [seed, seed + 10, seed + 20]

    oof_pred = np.zeros(len(train_df), dtype=float)
    test_pred_folds: list[np.ndarray] = []
    fold_scores: list[float] = []
    fold_accuracies: list[float] = []
    feature_importance = np.zeros(len(feature_cols), dtype=float)

    seed_summaries: list[dict[str, Any]] = []

    for seed_idx, current_seed in enumerate(seeds, start=1):
        seed_oof = np.zeros(len(train_df), dtype=float)
        seed_test_pred_folds: list[np.ndarray] = []
        seed_fold_aucs: list[float] = []
        seed_fold_accs: list[float] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(x, y), start=1):
            x_tr, x_va = x.iloc[tr_idx], x.iloc[va_idx]
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

            model = create_model(current_seed + fold_idx)
            model.fit(
                x_tr,
                y_tr,
                eval_set=(x_va, y_va),
                use_best_model=True,
                early_stopping_rounds=100,
            )

            va_pred = model.predict_proba(x_va)[:, 1]
            te_pred = model.predict_proba(x_test)[:, 1]

            seed_oof[va_idx] = va_pred
            seed_test_pred_folds.append(te_pred)

            fold_auc = roc_auc_score(y_va, va_pred)
            fold_acc = accuracy_score(y_va, (va_pred >= 0.5).astype(int))
            seed_fold_aucs.append(float(fold_auc))
            seed_fold_accs.append(float(fold_acc))
            print(f"Seed {current_seed} Fold {fold_idx} AUC: {fold_auc:.6f}")
            print(f"Seed {current_seed} Fold {fold_idx} Accuracy: {fold_acc:.6f}")

            feature_importance += model.get_feature_importance() / (n_splits * len(seeds))

        seed_cv_auc = float(roc_auc_score(y, seed_oof))
        seed_oof_accuracy = float(accuracy_score(y, (seed_oof >= 0.5).astype(int)))
        print(f"Seed {current_seed} OOF AUC: {seed_cv_auc:.6f}")
        print(f"Seed {current_seed} OOF Accuracy: {seed_oof_accuracy:.6f}")

        oof_pred += seed_oof
        test_pred_folds.extend(seed_test_pred_folds)
        fold_scores.extend(seed_fold_aucs)
        fold_accuracies.extend(seed_fold_accs)
        seed_summaries.append(
            {
                "seed": int(current_seed),
                "fold_auc": seed_fold_aucs,
                "fold_accuracy": seed_fold_accs,
                "oof_auc": seed_cv_auc,
                "oof_accuracy": seed_oof_accuracy,
            }
        )

    oof_pred /= len(seeds)

    cv_auc = float(roc_auc_score(y, oof_pred))
    oof_accuracy = float(accuracy_score(y, (oof_pred >= 0.5).astype(int)))
    print(f"Average CV AUC (OOF): {cv_auc:.6f}")
    print(f"OOF Accuracy: {oof_accuracy:.6f}")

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
        "fold_accuracies": fold_accuracies,
        "cv_auc": cv_auc,
        "oof_accuracy": oof_accuracy,
        "feature_importance_df": fi_df,
        "seed_summaries": seed_summaries,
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
        "metrics": {
            "fold_auc": [round(float(s), 6) for s in result["fold_scores"]],
            "mean_auc": round(float(result["cv_auc"]), 6),
            "fold_accuracy": [round(float(s), 6) for s in result["fold_accuracies"]],
            "oof_accuracy": round(float(result["oof_accuracy"]), 6),
        },
        "seeds": [42, 52, 62],
        "seed_summaries": [
            {
                "seed": int(item["seed"]),
                "fold_auc": [round(float(s), 6) for s in item["fold_auc"]],
                "fold_accuracy": [round(float(s), 6) for s in item["fold_accuracy"]],
                "oof_auc": round(float(item["oof_auc"]), 6),
                "oof_accuracy": round(float(item["oof_accuracy"]), 6),
            }
            for item in result["seed_summaries"]
        ],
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