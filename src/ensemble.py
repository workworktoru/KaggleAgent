from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


ROOT_DIR = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT_DIR / "predictions"
TRAIN_FEATURE_PATH = ROOT_DIR / "data" / "processed" / "train_features.csv"
TEST_CSV_PATH = ROOT_DIR / "data" / "test.csv"
SUBMISSION_PATH = ROOT_DIR / "data" / "submission.csv"
SUBMISSION_AUC_PATH = ROOT_DIR / "data" / "submission_auc_blend.csv"
SUBMISSION_ACC_PATH = ROOT_DIR / "data" / "submission_acc_blend.csv"
REPORT_PATH = Path(__file__).resolve().parent / "ensemble_report.json"
TARGET_COL = "Survived"
ID_COL = "PassengerId"


def discover_prediction_pairs(pred_dir: Path) -> list[tuple[str, Path, Path]]:
    oof_files = {path.stem.removeprefix("oof_"): path for path in pred_dir.glob("oof_*.npy")}
    test_files = {path.stem.removeprefix("test_"): path for path in pred_dir.glob("test_*.npy")}
    model_names = sorted(set(oof_files) & set(test_files))
    return [(name, oof_files[name], test_files[name]) for name in model_names]


def load_targets(train_feature_path: Path) -> np.ndarray:
    train_df = pd.read_csv(train_feature_path)
    if TARGET_COL not in train_df.columns:
        raise KeyError(f"Target column '{TARGET_COL}' not found in {train_feature_path}")
    return train_df[TARGET_COL].to_numpy(dtype=int)


def load_test_ids(test_csv_path: Path) -> pd.Series:
    test_df = pd.read_csv(test_csv_path)
    if ID_COL not in test_df.columns:
        raise KeyError(f"ID column '{ID_COL}' not found in {test_csv_path}")
    return test_df[ID_COL]


def load_prediction_frames(prediction_pairs: list[tuple[str, Path, Path]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    oof_data: dict[str, np.ndarray] = {}
    test_data: dict[str, np.ndarray] = {}

    for model_name, oof_path, test_path in prediction_pairs:
        oof_pred = np.load(oof_path)
        test_pred = np.load(test_path)
        oof_data[model_name] = oof_pred
        test_data[model_name] = test_pred

    return pd.DataFrame(oof_data), pd.DataFrame(test_data)


def validate_shapes(oof_df: pd.DataFrame, test_df: pd.DataFrame, y: np.ndarray, test_ids: pd.Series) -> None:
    if oof_df.empty or test_df.empty:
        raise ValueError("No prediction files found for ensemble.")
    if len(oof_df) != len(y):
        raise ValueError(f"OOF prediction length mismatch: {len(oof_df)} != {len(y)}")
    if len(test_df) != len(test_ids):
        raise ValueError(f"Test prediction length mismatch: {len(test_df)} != {len(test_ids)}")


def build_correlation_report(pred_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    pearson = pred_df.corr(method="pearson")
    columns = pred_df.columns.tolist()
    spearman_matrix = pd.DataFrame(index=columns, columns=columns, dtype=float)

    for left in columns:
        for right in columns:
            correlation = spearmanr(pred_df[left], pred_df[right]).correlation
            spearman_matrix.loc[left, right] = float(correlation)

    return {
        "pearson": _matrix_to_dict(pearson),
        "spearman": _matrix_to_dict(spearman_matrix),
    }


def optimize_weights_auc(oof_df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    values = oof_df.to_numpy(dtype=float)
    n_models = values.shape[1]

    def objective(weights: np.ndarray) -> float:
        blended = values @ weights
        return -roc_auc_score(y, blended)

    initial_weights = np.full(n_models, 1.0 / n_models, dtype=float)
    bounds = [(0.0, 1.0)] * n_models
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10},
    )

    if not result.success:
        return initial_weights

    weights = np.clip(result.x, 0.0, 1.0)
    total = float(weights.sum())
    if total <= 0:
        return initial_weights
    return weights / total


def optimize_weights_accuracy(oof_df: pd.DataFrame, y: np.ndarray, n_trials: int = 3000, seed: int = 42) -> np.ndarray:
    """Optimize non-negative weights (sum=1) for OOF accuracy with AUC tie-break.

    Accuracy is piecewise-constant with respect to weights, so we use a robust
    random search over simplex points instead of gradient-based optimization.
    """
    values = oof_df.to_numpy(dtype=float)
    n_models = values.shape[1]
    rng = np.random.default_rng(seed)

    candidate_weights: list[np.ndarray] = [np.full(n_models, 1.0 / n_models, dtype=float)]
    candidate_weights.extend(np.eye(n_models, dtype=float))
    candidate_weights.extend(rng.dirichlet(np.ones(n_models), size=n_trials))

    best_weights = candidate_weights[0]
    best_pred = values @ best_weights
    best_threshold, best_acc = find_best_threshold(y, best_pred)
    best_auc = float(roc_auc_score(y, best_pred))

    for weights in candidate_weights[1:]:
        pred = values @ weights
        threshold, acc = find_best_threshold(y, pred)
        auc = float(roc_auc_score(y, pred))

        if (acc > best_acc) or (acc == best_acc and auc > best_auc):
            best_weights = weights
            best_acc = acc
            best_auc = auc
            best_threshold = threshold

    _ = best_threshold
    return best_weights


def _binary_accuracy(y_true: np.ndarray, y_pred_label: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred_label))


def find_best_threshold(y: np.ndarray, blended_oof: np.ndarray) -> tuple[float, float]:
    candidate_thresholds = np.linspace(0.2, 0.8, 601)
    best_threshold = 0.5
    best_accuracy = -1.0

    for threshold in candidate_thresholds:
        pred_label = (blended_oof >= threshold).astype(np.int8)
        accuracy = _binary_accuracy(y, pred_label)
        if accuracy > best_accuracy:
            best_accuracy = float(accuracy)
            best_threshold = float(threshold)

    return best_threshold, best_accuracy


def create_lgbm_meta_model(seed: int):
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise ImportError("lightgbm is not installed. Install it with: pip install lightgbm") from exc

    return LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=10,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary",
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def run_stacking(
    oof_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    meta_model_name: str,
    seed: int = 42,
    n_splits: int = 5,
) -> dict[str, Any]:
    x_meta = oof_df.to_numpy(dtype=float)
    x_test_meta = test_df.to_numpy(dtype=float)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    stacked_oof = np.zeros(len(y), dtype=float)
    test_preds: list[np.ndarray] = []
    fold_aucs: list[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(x_meta, y), start=1):
        x_tr, x_va = x_meta[tr_idx], x_meta[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        if meta_model_name == "ridge":
            meta_model = Ridge(alpha=1.0)
            meta_model.fit(x_tr, y_tr)
            va_pred = expit(meta_model.predict(x_va))
            te_pred = expit(meta_model.predict(x_test_meta))
        elif meta_model_name == "lgbm":
            meta_model = create_lgbm_meta_model(seed + fold_idx)
            meta_model.fit(x_tr, y_tr)
            va_pred = meta_model.predict_proba(x_va)[:, 1]
            te_pred = meta_model.predict_proba(x_test_meta)[:, 1]
        else:
            raise ValueError(f"Unsupported meta model name: {meta_model_name}")

        stacked_oof[va_idx] = va_pred
        test_preds.append(te_pred)

        fold_auc = float(roc_auc_score(y_va, va_pred))
        fold_aucs.append(fold_auc)

    stacked_test = np.mean(np.vstack(test_preds), axis=0)
    stacked_auc = float(roc_auc_score(y, stacked_oof))
    threshold, stacked_accuracy = find_best_threshold(y, stacked_oof)

    return {
        "meta_model": meta_model_name,
        "stacked_oof": stacked_oof,
        "stacked_test": stacked_test,
        "fold_aucs": fold_aucs,
        "cv_auc": stacked_auc,
        "best_threshold": threshold,
        "oof_accuracy": stacked_accuracy,
    }


def create_submission(test_ids: pd.Series, blended_test: np.ndarray, threshold: float) -> pd.DataFrame:
    predicted = (blended_test >= threshold).astype(int)
    submission = pd.DataFrame({ID_COL: test_ids.to_numpy(), TARGET_COL: predicted})

    if len(submission) != len(test_ids):
        raise AssertionError("Submission row count does not match test.csv")
    if not submission[ID_COL].equals(test_ids.reset_index(drop=True)):
        raise AssertionError("Submission ID order does not match test.csv")

    return submission


def _matrix_to_dict(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        row: {col: round(float(frame.loc[row, col]), 6) for col in frame.columns}
        for row in frame.index
    }


def evaluate_binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    auc = float(roc_auc_score(y, pred))
    threshold, accuracy = find_best_threshold(y, pred)
    return {
        "cv_auc": auc,
        "best_threshold": float(threshold),
        "oof_accuracy": float(accuracy),
    }


def main() -> None:
    prediction_pairs = discover_prediction_pairs(PRED_DIR)
    if len(prediction_pairs) < 2:
        raise ValueError("At least two OOF/test prediction pairs are required for blending.")

    y = load_targets(TRAIN_FEATURE_PATH)
    test_ids = load_test_ids(TEST_CSV_PATH)
    oof_df, test_df = load_prediction_frames(prediction_pairs)
    validate_shapes(oof_df, test_df, y, test_ids)

    model_names = oof_df.columns.tolist()
    correlation_report = build_correlation_report(oof_df)

    weights_auc = optimize_weights_auc(oof_df, y)
    weights_acc = optimize_weights_accuracy(oof_df, y, n_trials=3000, seed=42)

    blended_oof_auc = oof_df.to_numpy(dtype=float) @ weights_auc
    blended_test_auc = test_df.to_numpy(dtype=float) @ weights_auc
    blended_oof_acc = oof_df.to_numpy(dtype=float) @ weights_acc
    blended_test_acc = test_df.to_numpy(dtype=float) @ weights_acc

    blended_metrics_auc = evaluate_binary_metrics(y, blended_oof_auc)
    blended_metrics_acc = evaluate_binary_metrics(y, blended_oof_acc)

    stacking_ridge = run_stacking(
        oof_df=oof_df,
        test_df=test_df,
        y=y,
        meta_model_name="ridge",
        seed=42,
        n_splits=5,
    )
    stacking_lgbm = run_stacking(
        oof_df=oof_df,
        test_df=test_df,
        y=y,
        meta_model_name="lgbm",
        seed=42,
        n_splits=5,
    )

    method_candidates = {
        "weighted_blend_auc_opt": {
            "cv_auc": blended_metrics_auc["cv_auc"],
            "test_pred": blended_test_auc,
            "threshold": blended_metrics_auc["best_threshold"],
            "oof_accuracy": blended_metrics_auc["oof_accuracy"],
        },
        "weighted_blend_acc_opt": {
            "cv_auc": blended_metrics_acc["cv_auc"],
            "test_pred": blended_test_acc,
            "threshold": blended_metrics_acc["best_threshold"],
            "oof_accuracy": blended_metrics_acc["oof_accuracy"],
        },
        "stacking_ridge": {
            "cv_auc": float(stacking_ridge["cv_auc"]),
            "test_pred": stacking_ridge["stacked_test"],
            "threshold": float(stacking_ridge["best_threshold"]),
            "oof_accuracy": float(stacking_ridge["oof_accuracy"]),
        },
        "stacking_lgbm": {
            "cv_auc": float(stacking_lgbm["cv_auc"]),
            "test_pred": stacking_lgbm["stacked_test"],
            "threshold": float(stacking_lgbm["best_threshold"]),
            "oof_accuracy": float(stacking_lgbm["oof_accuracy"]),
        },
    }

    selected_method = max(
        method_candidates,
        key=lambda name: (method_candidates[name]["oof_accuracy"], method_candidates[name]["cv_auc"]),
    )
    selected_test_pred = method_candidates[selected_method]["test_pred"]
    selected_threshold = float(method_candidates[selected_method]["threshold"])

    submission_auc = create_submission(
        test_ids,
        blended_test_auc,
        float(blended_metrics_auc["best_threshold"]),
    )
    submission_acc = create_submission(
        test_ids,
        blended_test_acc,
        float(blended_metrics_acc["best_threshold"]),
    )
    selected_submission = create_submission(test_ids, selected_test_pred, selected_threshold)

    submission_auc.to_csv(SUBMISSION_AUC_PATH, index=False)
    submission_acc.to_csv(SUBMISSION_ACC_PATH, index=False)
    selected_submission.to_csv(SUBMISSION_PATH, index=False)

    model_cv_auc: dict[str, float] = {}
    for model_name in model_names:
        model_cv_auc[model_name] = round(float(roc_auc_score(y, oof_df[model_name].to_numpy(dtype=float))), 6)

    report = {
        "models": model_names,
        "weights": {
            "auc_opt": {name: round(float(weight), 6) for name, weight in zip(model_names, weights_auc)},
            "accuracy_opt": {name: round(float(weight), 6) for name, weight in zip(model_names, weights_acc)},
        },
        "oof_correlation": correlation_report,
        "individual_cv_auc": model_cv_auc,
        "blending": {
            "auc_optimized": {
                "cv_auc": round(float(blended_metrics_auc["cv_auc"]), 6),
                "best_threshold_by_oof_accuracy": round(float(blended_metrics_auc["best_threshold"]), 6),
                "oof_accuracy": round(float(blended_metrics_auc["oof_accuracy"]), 6),
            },
            "accuracy_optimized": {
                "cv_auc": round(float(blended_metrics_acc["cv_auc"]), 6),
                "best_threshold_by_oof_accuracy": round(float(blended_metrics_acc["best_threshold"]), 6),
                "oof_accuracy": round(float(blended_metrics_acc["oof_accuracy"]), 6),
            },
        },
        "stacking": {
            "ridge": {
                "fold_aucs": [round(float(score), 6) for score in stacking_ridge["fold_aucs"]],
                "cv_auc": round(float(stacking_ridge["cv_auc"]), 6),
                "best_threshold_by_oof_accuracy": round(float(stacking_ridge["best_threshold"]), 6),
                "oof_accuracy": round(float(stacking_ridge["oof_accuracy"]), 6),
            },
            "lgbm": {
                "fold_aucs": [round(float(score), 6) for score in stacking_lgbm["fold_aucs"]],
                "cv_auc": round(float(stacking_lgbm["cv_auc"]), 6),
                "best_threshold_by_oof_accuracy": round(float(stacking_lgbm["best_threshold"]), 6),
                "oof_accuracy": round(float(stacking_lgbm["oof_accuracy"]), 6),
            },
        },
        "selected_method": selected_method,
        "selection_policy": "prioritize_oof_accuracy_then_cv_auc",
        "selected_threshold": round(float(selected_threshold), 6),
        "submission_candidates": {
            "auc_blend": str(SUBMISSION_AUC_PATH),
            "accuracy_blend": str(SUBMISSION_ACC_PATH),
            "selected_method_submission": str(SUBMISSION_PATH),
        },
        "submission_path": str(SUBMISSION_PATH),
        "submission_rows": int(len(selected_submission)),
    }

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("Blending models:", ", ".join(model_names))
    print("Optimized weights (AUC):")
    for name, weight in zip(model_names, weights_auc):
        print(f"  {name}: {weight:.6f}")
    print("Optimized weights (Accuracy):")
    for name, weight in zip(model_names, weights_acc):
        print(f"  {name}: {weight:.6f}")
    print(f"AUC-optimized blend CV AUC: {blended_metrics_auc['cv_auc']:.6f}")
    print(f"AUC-optimized blend best threshold by OOF accuracy: {blended_metrics_auc['best_threshold']:.6f}")
    print(f"AUC-optimized blend OOF accuracy: {blended_metrics_auc['oof_accuracy']:.6f}")
    print(f"Accuracy-optimized blend CV AUC: {blended_metrics_acc['cv_auc']:.6f}")
    print(f"Accuracy-optimized blend best threshold by OOF accuracy: {blended_metrics_acc['best_threshold']:.6f}")
    print(f"Accuracy-optimized blend OOF accuracy: {blended_metrics_acc['oof_accuracy']:.6f}")
    print(f"Stacking (Ridge) CV AUC: {stacking_ridge['cv_auc']:.6f}")
    print(f"Stacking (Ridge) best threshold by OOF accuracy: {stacking_ridge['best_threshold']:.6f}")
    print(f"Stacking (Ridge) OOF accuracy: {stacking_ridge['oof_accuracy']:.6f}")
    print(f"Stacking (LGBM) CV AUC: {stacking_lgbm['cv_auc']:.6f}")
    print(f"Stacking (LGBM) best threshold by OOF accuracy: {stacking_lgbm['best_threshold']:.6f}")
    print(f"Stacking (LGBM) OOF accuracy: {stacking_lgbm['oof_accuracy']:.6f}")
    print(f"Selected method for submission: {selected_method}")
    print(f"AUC blend submission saved: {SUBMISSION_AUC_PATH}")
    print(f"Accuracy blend submission saved: {SUBMISSION_ACC_PATH}")
    print(f"Submission saved: {SUBMISSION_PATH}")
    print(f"Ensemble report saved: {REPORT_PATH}")


if __name__ == "__main__":
    main()