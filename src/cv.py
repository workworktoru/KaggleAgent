"""【部品】Titanic コンペ用の CV harness。単体では実行しない。

STEP 2(train_baseline.py)と STEP 3(train_exp_sex_cabin.py)から呼び出される。
★ このファイルは書き換えないこと(理由は下の説明と MANUAL.md を参照)。


このファイルが**全ての評価で共通して使うものさし**。
個別の実験スクリプトはここを経由して CV スコアを出すこと。
ここを書き換えると、過去の実験と比較ができなくなるので勝手に変えない。

設計根拠（src/eda_report.json の cv_design_notes より）:
  - 目的変数 Survived は 2 値分類で、少数クラス（1 = 生存）の割合は 38.4%。
    偏りがあるため、単純な KFold ではなく StratifiedKFold で層化する。
  - Ticket / Cabin は複数行で同じ値を共有するグループ列の候補だが、
    今回のベースラインではこれらを特徴量として使わないため GroupKFold は使わない。
    Ticket / Cabin を使った集約特徴量を作る場合は、人間が GroupKFold への切り替えを検討すること。
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# 誰が何度実行しても同じ fold 分割になるように固定する乱数シード
RANDOM_STATE = 42

# 分割数。Kaggle の分類コンペで最も一般的な設定
N_SPLITS = 5


def get_folds(
    df: pd.DataFrame,
    target_col: str,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """StratifiedKFold で df を分割し、fold ごとの (train行番号, valid行番号) の一覧を返す。

    Survived (0/1) の比率が fold ごとに偏らないよう層化して分割する。
    df.index の値そのものではなく「先頭から何番目の行か」という位置番号で返すので、
    呼び出し側は df.iloc[] で対応する行を取り出すこと。
    """
    target = df[target_col].to_numpy()

    # 行番号（0, 1, 2, ...）を層化分割の対象にする
    row_numbers = np.arange(len(df))

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for train_position, valid_position in splitter.split(row_numbers, target):
        folds.append((train_position, valid_position))

    return folds


def run_cv(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_fn: Callable[
        [pd.DataFrame, pd.DataFrame, pd.DataFrame],
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    ],
    model_fn: Callable[[], object],
    target_col: str = "Survived",
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    verbose: bool = True,
) -> dict:
    """fold ごとに特徴量生成とモデル学習を行い、OOF 予測・test 予測・CV スコアを返す。

    引数の役割:
      feature_fn : (fold内train, fold内valid, test) の 3 つの DataFrame を受け取り、
                   特徴量に変換した後の 3 つの DataFrame を返す関数。
                   人間が特徴量を差し替えるときは、この関数を新しいものに入れ替えるだけでよい。
                   ★ 中央値・頻度・Target Encoding などの「fit が必要な処理」は、
                     必ず引数の「fold内train」だけを使って fit すること。
                     fold内valid や test を fit に使うと、Fold 外の情報が漏れる（リーク）。
      model_fn   : 引数なしで呼び出すと「学習前の新しいモデル」を返す関数。
                   fold ごとに毎回新しいモデルを作ることで、fold 間でモデルが混ざらないようにする。

    戻り値（辞書）:
      oof_pred    : train と同じ行数の OOF 予測確率（1 次元 array）
      test_pred   : test の予測確率。fold ごとに学習したモデルで test を予測し、その平均をとったもの
      fold_scores : fold ごとの AUC のリスト
      cv_score    : OOF 予測全体をまとめて 1 回で計算した AUC（fold_scores の単純平均ではない）
    """
    folds = get_folds(train_df, target_col=target_col, n_splits=n_splits, random_state=random_state)

    target = train_df[target_col].to_numpy()

    # OOF 予測を入れる箱。最初は NaN で埋めておき、全 fold 終了後に埋まりきっているか確認する
    oof_pred = np.full(len(train_df), np.nan)

    # test 予測は fold ごとに一旦貯めておき、最後に平均する
    test_pred_per_fold = np.zeros((n_splits, len(test_df)))

    fold_scores: list[float] = []

    for fold_index, (train_position, valid_position) in enumerate(folds):

        # 位置番号から、この fold の train 部分・valid 部分の DataFrame を取り出す
        fold_train_df = train_df.iloc[train_position].copy()
        fold_valid_df = train_df.iloc[valid_position].copy()

        # ============ ここから下が「fold 内 train だけを使う」範囲 ============
        # feature_fn の内部で fold_train_df だけを使って中央値などを fit し、
        # その fit 結果を fold_valid_df と test_df に適用する。
        # これにより valid や test の情報が特徴量作成に混ざることを防ぐ。
        fold_train_feat, fold_valid_feat, fold_test_feat = feature_fn(fold_train_df, fold_valid_df, test_df)
        # ============ ここまでが「fold 内 train だけを使う」範囲 ============

        fold_train_target = target[train_position]
        fold_valid_target = target[valid_position]

        # fold ごとに新しいモデルを作ってから学習する
        model = model_fn()
        model.fit(fold_train_feat, fold_train_target)

        # predict_proba は [Survived=0の確率, Survived=1の確率] の順で返るので、1 列目を使う
        valid_pred = model.predict_proba(fold_valid_feat)[:, 1]
        test_pred_per_fold[fold_index] = model.predict_proba(fold_test_feat)[:, 1]

        oof_pred[valid_position] = valid_pred

        fold_auc = roc_auc_score(fold_valid_target, valid_pred)
        fold_scores.append(fold_auc)

        if verbose:
            print(
                f"[fold {fold_index}] AUC = {fold_auc:.4f} "
                f"(train行数={len(train_position)}, valid行数={len(valid_position)})"
            )

    # 全 fold の valid を埋め終えているか確認する。NaN が残っていれば分割漏れがある
    n_missing_oof = int(np.isnan(oof_pred).sum())
    assert n_missing_oof == 0, f"OOF 予測に埋まっていない行が {n_missing_oof} 件ある"

    # OOF 予測全体をまとめて 1 回で評価する（fold ごとのスコアの平均とは別物）
    cv_score = roc_auc_score(target, oof_pred)

    # test 予測は fold モデルの予測確率の単純平均
    test_pred = test_pred_per_fold.mean(axis=0)

    if verbose:
        fold_score_text = " / ".join(f"{score:.4f}" for score in fold_scores)
        print(f"CV AUC (OOF全体) = {cv_score:.4f}  |  Fold別 = {fold_score_text}")

    return {
        "oof_pred": oof_pred,
        "test_pred": test_pred,
        "fold_scores": fold_scores,
        "cv_score": cv_score,
    }
