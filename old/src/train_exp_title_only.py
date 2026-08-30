"""実験: 直前ベスト(exp_sex_cabin)に title_category だけを追加して評価するスクリプト。

exp_v2 で 3 特徴量をまとめて追加した結果が誤差レベル(+0.0039)だったため、
CLAUDE.md の原則(差分は一度に 1 つ)に立ち返り、title_category 単体の効果を切り分けて測る。
title_category(Mr/Miss/Mrs/Master/Rare)は sex_numeric とほぼ同じ情報を重複して持っている
可能性が高い(Master だけが「男の子」という sex_numeric に無い追加情報を持つ)という仮説を検証する。
モデル設定はベースラインと同じ LightGBM デフォルト（random_state=42 のみ指定）にし、
特徴量の差だけが CV スコアの差として現れるようにする。

実行方法:
  ./.venv/Scripts/python.exe src/train_exp_title_only.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from cv import RANDOM_STATE, get_folds, run_cv
from features import add_sex_numeric, add_cabin_missing_flag, add_title_category
from train_baseline import BASELINE_FEATURE_COLUMNS

# 入出力パス
TRAIN_CSV_PATH = Path("data/train.csv")
TEST_CSV_PATH = Path("data/test.csv")
OOF_OUTPUT_PATH = Path("predictions/oof_exp_title_only.npy")
TEST_OUTPUT_PATH = Path("predictions/test_exp_title_only.npy")
IMPORTANCE_OUTPUT_PATH = Path("predictions/feature_importance_exp_title_only.csv")

# 目的変数の列名
TARGET_COL = "Survived"

# 直前ベスト(exp_sex_cabin)の列に title_category だけを追加する
EXPERIMENT_FEATURE_COLUMNS = BASELINE_FEATURE_COLUMNS + ["sex_numeric", "cabin_missing", "title_category"]

# 今回の実験で使う特徴量関数。add_title_category だけを新規追加する
FEATURE_FUNCTIONS_TO_USE = [add_sex_numeric, add_cabin_missing_flag, add_title_category]


def make_experiment_features(
    fold_train_df: pd.DataFrame,
    fold_valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """直前ベストの特徴量に title_category を追加した特徴量を作る。

    引数は (fold内train, fold内valid, test) の 3 つの DataFrame。
    Age・Fare の中央値は fold内train だけから計算し、fold内valid と test に当てはめる。
    ここで使う特徴量関数はどれも行単位で完結する変換なので fold をまたいだ fit は不要。
    戻り値は特徴量に変換した後の 3 つの DataFrame。
    """
    # まず src/features.py の関数を通して sex_numeric・cabin_missing・title_category 列を追加する
    fold_train_added = fold_train_df.copy()
    fold_valid_added = fold_valid_df.copy()
    test_added = test_df.copy()

    for feature_fn in FEATURE_FUNCTIONS_TO_USE:
        fold_train_added = feature_fn(fold_train_added)
        fold_valid_added = feature_fn(fold_valid_added)
        test_added = feature_fn(test_added)

    # 今回使う列だけ取り出す
    fold_train_feat = fold_train_added[EXPERIMENT_FEATURE_COLUMNS].copy()
    fold_valid_feat = fold_valid_added[EXPERIMENT_FEATURE_COLUMNS].copy()
    test_feat = test_added[EXPERIMENT_FEATURE_COLUMNS].copy()

    # ============ ここから下が「fold 内 train だけを使う」範囲 ============
    # 中央値は fold_train_feat だけから計算する（valid・test は一切使わない）
    age_median = fold_train_feat["Age"].median()
    fare_median = fold_train_feat["Fare"].median()
    # ============ ここまでが「fold 内 train だけを使う」範囲 ============

    # 計算した中央値を、train・valid・test の全てに同じ値で当てはめる
    fold_train_feat["Age"] = fold_train_feat["Age"].fillna(age_median)
    fold_valid_feat["Age"] = fold_valid_feat["Age"].fillna(age_median)
    test_feat["Age"] = test_feat["Age"].fillna(age_median)

    fold_train_feat["Fare"] = fold_train_feat["Fare"].fillna(fare_median)
    fold_valid_feat["Fare"] = fold_valid_feat["Fare"].fillna(fare_median)
    test_feat["Fare"] = test_feat["Fare"].fillna(fare_median)

    return fold_train_feat, fold_valid_feat, test_feat


def make_experiment_model() -> LGBMClassifier:
    """ベースラインと同じ LightGBM デフォルト設定で、学習前の新しいモデルを 1 つ返す。"""
    # verbose=-1 で学習中のログを抑制する。パラメータはベースラインから一切変えない
    return LGBMClassifier(random_state=RANDOM_STATE, verbose=-1)


def compute_feature_importance(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """run_cv と同じ fold 分割で改めてモデルを学習し、fold 平均の feature importance を求める。

    run_cv は評価用の OOF/CV スコアだけを返し学習済みモデルを返さないため、
    ものさし（AUC 算出ロジック）は変えずに importance 集計だけをここで別途行う。
    戻り値は列名と平均 importance を持つ DataFrame（importance 降順）。
    """
    folds = get_folds(train_df, target_col=TARGET_COL)

    importance_per_fold = []

    for train_position, valid_position in folds:
        fold_train_df = train_df.iloc[train_position].copy()
        fold_valid_df = train_df.iloc[valid_position].copy()

        fold_train_feat, _, _ = make_experiment_features(fold_train_df, fold_valid_df, test_df)
        fold_train_target = train_df[TARGET_COL].to_numpy()[train_position]

        model = make_experiment_model()
        model.fit(fold_train_feat, fold_train_target)

        importance_per_fold.append(model.feature_importances_)

    # fold ごとの importance を平均する
    mean_importance = np.mean(importance_per_fold, axis=0)

    importance_df = pd.DataFrame({
        "feature": EXPERIMENT_FEATURE_COLUMNS,
        "importance": mean_importance,
    })
    importance_df = importance_df.sort_values("importance", ascending=False).reset_index(drop=True)

    return importance_df


def main() -> None:
    """train / test を読み込み、CV を回して実験スコアを表示・保存する。"""
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    test_df = pd.read_csv(TEST_CSV_PATH)

    print(f"train shape = {train_df.shape}, test shape = {test_df.shape}")
    print(f"使う特徴量: {EXPERIMENT_FEATURE_COLUMNS}")

    cv_result = run_cv(
        train_df=train_df,
        test_df=test_df,
        feature_fn=make_experiment_features,
        model_fn=make_experiment_model,
        target_col=TARGET_COL,
    )

    print(f"実験 CV スコア (AUC) = {cv_result['cv_score']:.4f}")

    # 出力先フォルダが無ければ作る
    OOF_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.save(OOF_OUTPUT_PATH, cv_result["oof_pred"])
    np.save(TEST_OUTPUT_PATH, cv_result["test_pred"])

    print(f"OOF 予測を保存しました: {OOF_OUTPUT_PATH}")
    print(f"test 予測を保存しました: {TEST_OUTPUT_PATH}")

    # feature importance を計算して保存する
    importance_df = compute_feature_importance(train_df, test_df)
    importance_df.to_csv(IMPORTANCE_OUTPUT_PATH, index=False)
    print(f"feature importance を保存しました: {IMPORTANCE_OUTPUT_PATH}")
    print(importance_df)


if __name__ == "__main__":
    main()
