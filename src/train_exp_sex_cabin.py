"""【STEP 3 / 4】実験: ベースラインの数値列 + sex_numeric + cabin_missing を LightGBM で評価するスクリプト。

実行順: eda.py → train_baseline.py → このファイル → ensemble.py
★ 特徴量を試すときに人間が編集する 2 つのファイルのうちの 1 つ(もう 1 つは features.py)。
詳しい使い方は MANUAL.md を読むこと。


feature-agent が実装した src/features.py の 2 つの特徴量関数
(add_sex_numeric, add_cabin_missing_flag) をベースラインに追加した効果を測る。
この 2 つは常に一緒に 1 本のモデルとして評価する（個別には測らない）。
モデル設定はベースラインと同じ LightGBM デフォルト（random_state=42 のみ指定）にし、
特徴量の差だけが CV スコアの差として現れるようにする。

実行方法:
  ./.venv/Scripts/python.exe src/train_exp_sex_cabin.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from cv import RANDOM_STATE, get_folds, run_cv
from features import FEATURE_FUNCTIONS
from train_baseline import BASELINE_FEATURE_COLUMNS

# 入出力パス
TRAIN_CSV_PATH = Path("data/train.csv")
TEST_CSV_PATH = Path("data/test.csv")
OOF_OUTPUT_PATH = Path("predictions/oof_exp_sex_cabin.npy")
TEST_OUTPUT_PATH = Path("predictions/test_exp_sex_cabin.npy")
IMPORTANCE_OUTPUT_PATH = Path("predictions/feature_importance_exp_sex_cabin.csv")

# 目的変数の列名
TARGET_COL = "Survived"

# 今回の実験で使う特徴量列。ベースラインの数値列 + features.py の FEATURE_FUNCTIONS が追加する列。
# FEATURE_FUNCTIONS の中身を変えたら、この列名リストも忘れずに合わせて変更すること。
EXPERIMENT_FEATURE_COLUMNS = BASELINE_FEATURE_COLUMNS + ["sex_numeric", "cabin_missing"]


def make_experiment_features(
    fold_train_df: pd.DataFrame,
    fold_valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """ベースラインの数値列に sex_numeric・cabin_missing を追加した特徴量を作る。

    引数は (fold内train, fold内valid, test) の 3 つの DataFrame。
    Age・Fare の中央値は fold内train だけから計算し、fold内valid と test に当てはめる。
    sex_numeric・cabin_missing は行単位で完結する変換なので fold をまたいだ fit は不要。
    戻り値は特徴量に変換した後の 3 つの DataFrame。
    """
    # まず src/features.py の関数を通して sex_numeric・cabin_missing 列を追加する
    fold_train_added = fold_train_df.copy()
    fold_valid_added = fold_valid_df.copy()
    test_added = test_df.copy()

    for feature_fn in FEATURE_FUNCTIONS:
        fold_train_added = feature_fn(fold_train_added)
        fold_valid_added = feature_fn(fold_valid_added)
        test_added = feature_fn(test_added)

    # 安全装置: features.py で作った列が EXPERIMENT_FEATURE_COLUMNS に書かれていないと、
    # 下の行でその列が黙って捨てられ「特徴量を足したのにスコアが変わらない」という
    # 分かりにくい失敗になる。そうなる前にここで気づけるようにする。
    added_column_names = set(fold_train_added.columns) - set(fold_train_df.columns)
    forgotten_column_names = added_column_names - set(EXPERIMENT_FEATURE_COLUMNS)
    assert not forgotten_column_names, (
        f"features.py が作った列 {sorted(forgotten_column_names)} が "
        f"EXPERIMENT_FEATURE_COLUMNS に入っていません。"
        f"このスクリプトの上部にある EXPERIMENT_FEATURE_COLUMNS にも列名を追加してください。"
    )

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
