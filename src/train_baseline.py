"""【STEP 2 / 4】Titanic の最小ベースラインを学習するスクリプト。

実行順: eda.py → このファイル → train_exp_sex_cabin.py → ensemble.py
詳しい使い方は MANUAL.md を読むこと。


わざと弱く作る。使う特徴量は生の数値列だけ、欠損補完は中央値のみ、
モデルは LightGBM のデフォルトに近いパラメータ 1 本だけ。
特徴量エンジニアリングやチューニングは行わない（それは人間の仕事）。

実行方法:
  ./.venv/Scripts/python.exe src/train_baseline.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from cv import RANDOM_STATE, run_cv

# 入出力パス
TRAIN_CSV_PATH = Path("data/train.csv")
TEST_CSV_PATH = Path("data/test.csv")
OOF_OUTPUT_PATH = Path("predictions/oof_baseline.npy")
TEST_OUTPUT_PATH = Path("predictions/test_baseline.npy")

# 目的変数の列名
TARGET_COL = "Survived"

# ベースラインで使う列。生の数値列のみで、加工した特徴量は含めない
BASELINE_FEATURE_COLUMNS = ["Pclass", "Age", "SibSp", "Parch", "Fare"]


def make_baseline_features(
    fold_train_df: pd.DataFrame,
    fold_valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """生の数値列だけを取り出し、Age と Fare の欠損を中央値で埋める。

    引数は (fold内train, fold内valid, test) の 3 つの DataFrame。
    中央値は fold内train だけから計算し、fold内valid と test にはその値を当てはめる。
    戻り値は特徴量に変換した後の 3 つの DataFrame。
    """
    # 使う列だけ取り出す（他の列には触れない）
    fold_train_feat = fold_train_df[BASELINE_FEATURE_COLUMNS].copy()
    fold_valid_feat = fold_valid_df[BASELINE_FEATURE_COLUMNS].copy()
    test_feat = test_df[BASELINE_FEATURE_COLUMNS].copy()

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


def make_baseline_model() -> LGBMClassifier:
    """LightGBM のデフォルトに近い設定で、学習前の新しいモデルを 1 つ返す。"""
    # verbose=-1 で学習中のログを抑制する。パラメータはほぼチューニングしない
    return LGBMClassifier(random_state=RANDOM_STATE, verbose=-1)


def main() -> None:
    """train / test を読み込み、CV を回してベースラインスコアを表示・保存する。"""
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    test_df = pd.read_csv(TEST_CSV_PATH)

    print(f"train shape = {train_df.shape}, test shape = {test_df.shape}")
    print(f"使う特徴量: {BASELINE_FEATURE_COLUMNS}")

    cv_result = run_cv(
        train_df=train_df,
        test_df=test_df,
        feature_fn=make_baseline_features,
        model_fn=make_baseline_model,
        target_col=TARGET_COL,
    )

    print(f"基準 CV スコア (AUC) = {cv_result['cv_score']:.4f}")

    # 出力先フォルダが無ければ作る
    OOF_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.save(OOF_OUTPUT_PATH, cv_result["oof_pred"])
    np.save(TEST_OUTPUT_PATH, cv_result["test_pred"])

    print(f"OOF 予測を保存しました: {OOF_OUTPUT_PATH}")
    print(f"test 予測を保存しました: {TEST_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
