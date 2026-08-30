"""【STEP 4 / 4】アンサンブル(統合)スクリプト。

実行順: eda.py → train_baseline.py → train_exp_sex_cabin.py → このファイル
詳しい使い方は MANUAL.md を読むこと。


今回は人間(オーケストレーター)が採用を決めたモデルが exp_sex_cabin の 1 本のみのため、
重み最適化やスタッキングは行わない。
OOF 予測から Accuracy を最大化する閾値だけを探索し、その閾値を test 予測に適用して
data/submission.csv を作る。

対象外(統合しない)ファイル:
  - predictions/oof_exp_v2.npy, oof_exp_embarked_only.npy,
    oof_exp_age_missing_only.npy, oof_exp_title_only.npy
    （experiments/log.md で不採用と判断済み）
  - predictions/oof_cat.npy, oof_lgb.npy, oof_xgb.npy 等
    （v1 由来。src/cv.py と異なる fold 分割で作られておりリーク疑いがあるため使用禁止）

実行方法:
  ./.venv/Scripts/python.exe src/ensemble.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

# 入出力パス
TRAIN_CSV_PATH = Path("data/train.csv")
TEST_CSV_PATH = Path("data/test.csv")
OOF_PRED_PATH = Path("predictions/oof_exp_sex_cabin.npy")
TEST_PRED_PATH = Path("predictions/test_exp_sex_cabin.npy")
SUBMISSION_OUTPUT_PATH = Path("data/submission.csv")
REPORT_OUTPUT_PATH = Path("src/ensemble_report.json")

# 採用モデルの名前と、experiments/log.md に記録済みの CV AUC（参照用の定数。ここでは再計算しない）
ADOPTED_MODEL_NAME = "exp_sex_cabin"
ADOPTED_MODEL_CV_AUC = 0.8750
ADOPTED_MODEL_FOLD_AUC = [0.9064, 0.8936, 0.8398, 0.8567, 0.8831]

# 目的変数の列名
TARGET_COL = "Survived"

# 閾値探索の刻み幅
THRESHOLD_STEP = 0.01


def find_best_threshold(oof_pred: np.ndarray, target: np.ndarray, step: float = THRESHOLD_STEP) -> tuple[float, float]:
    """OOF 予測確率に対して Accuracy を最大化する閾値をグリッドサーチで探す。

    引数:
      oof_pred : OOF 予測確率(1 次元 array)
      target   : 正解ラベル 0/1(1 次元 array)
      step     : 閾値を動かす刻み幅
    戻り値:
      (最良閾値, その閾値での Accuracy) のタプル
    """
    # 0.00 から 1.00 まで step 刻みの候補を作る
    candidate_thresholds = np.arange(0.0, 1.0 + step, step)

    best_threshold = 0.5
    best_accuracy = -1.0

    for threshold in candidate_thresholds:
        # 予測確率が閾値以上なら 1(生存)、未満なら 0 と判定する
        predicted_label = (oof_pred >= threshold).astype(int)
        accuracy = accuracy_score(target, predicted_label)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = float(threshold)

    return best_threshold, best_accuracy


def main() -> None:
    """OOF 予測から最適閾値を求め、test 予測に適用して submission.csv を作る。"""
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    test_df = pd.read_csv(TEST_CSV_PATH)

    oof_pred = np.load(OOF_PRED_PATH)
    test_pred = np.load(TEST_PRED_PATH)

    target = train_df[TARGET_COL].to_numpy()

    print(f"採用モデル: {ADOPTED_MODEL_NAME}")
    print(f"OOF 予測件数 = {len(oof_pred)}, train 行数 = {len(train_df)}")
    print(f"test 予測件数 = {len(test_pred)}, test 行数 = {len(test_df)}")
    assert len(oof_pred) == len(train_df), "OOF 予測の件数が train 行数と一致しない"
    assert len(test_pred) == len(test_df), "test 予測の件数が test 行数と一致しない"

    # 参考: OOF 予測全体で AUC を再計算し、experiments/log.md の記録値と一致するか確認する
    recomputed_cv_auc = roc_auc_score(target, oof_pred)
    print(f"OOF から再計算した CV AUC = {recomputed_cv_auc:.4f}(記録値 {ADOPTED_MODEL_CV_AUC:.4f}）")

    # ============ Accuracy を最大化する閾値をグリッドサーチする ============
    # ★ ここは OOF 予測のみを使う。test 予測は一切使わない(リーク防止)
    best_threshold, best_oof_accuracy = find_best_threshold(oof_pred, target, step=THRESHOLD_STEP)
    print(f"OOF Accuracy を最大化する閾値 = {best_threshold:.2f}, OOF Accuracy = {best_oof_accuracy:.4f}")

    # 参考として閾値 0.5 の場合の Accuracy も表示する
    default_threshold_accuracy = accuracy_score(target, (oof_pred >= 0.5).astype(int))
    print(f"(参考)閾値 0.5 の場合の OOF Accuracy = {default_threshold_accuracy:.4f}")

    # ============ 求めた閾値を test 予測に適用してラベル化する ============
    test_label = (test_pred >= best_threshold).astype(int)
    print(f"test 予測のうち生存(1)と判定した件数 = {int(test_label.sum())} / {len(test_label)}")

    # ============ submission.csv を作る ============
    submission_df = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": test_label,
    })

    # id 列・行数・順序が data/test.csv と完全に一致することを検証する
    assert len(submission_df) == len(test_df), "submission の行数が test.csv と一致しない"
    assert list(submission_df["PassengerId"]) == list(test_df["PassengerId"]), \
        "submission の PassengerId の並びが test.csv と一致しない"

    SUBMISSION_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(SUBMISSION_OUTPUT_PATH, index=False)
    print(f"submission を保存しました: {SUBMISSION_OUTPUT_PATH}(行数 = {len(submission_df)}）")

    # ============ レポートを保存する ============
    report = {
        "adopted_model": ADOPTED_MODEL_NAME,
        "note": "統合対象は exp_sex_cabin の 1 本のみ。他モデルは人間の判断で不採用のため未使用",
        "cv_auc": ADOPTED_MODEL_CV_AUC,
        "fold_auc": ADOPTED_MODEL_FOLD_AUC,
        "recomputed_cv_auc_from_oof": float(recomputed_cv_auc),
        "best_threshold": best_threshold,
        "oof_accuracy_at_best_threshold": float(best_oof_accuracy),
        "oof_accuracy_at_threshold_0.5": float(default_threshold_accuracy),
        "submission_path": str(SUBMISSION_OUTPUT_PATH),
        "submission_rows": len(submission_df),
    }

    REPORT_OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"レポートを保存しました: {REPORT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
