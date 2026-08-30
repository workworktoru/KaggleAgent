# マニュアル

Python とデータ分析の初学者向け。このプロジェクトの各ファイルが何をしていて、
自分で改造するときにどこを触ればいいかを説明する。

---

## 0. 最初に知っておくこと

### 実行環境

このプロジェクト専用の Python がフォルダの中(`.venv`)に入っている。
**パソコンにもともと入っている `python` を使うと必要な部品が無くて動かない。**

必ずこの書き方で実行する。

```bash
./.venv/Scripts/python.exe src/eda.py
```

日本語が文字化けする場合は、先頭に `PYTHONIOENCODING=utf-8` を付ける。

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe src/eda.py
```

### ファイルの種類は 2 つある

| 種類 | 意味 | ファイル |
|---|---|---|
| **スクリプト** | 直接実行する。STEP 1〜4 の番号が付いている | `eda.py`, `train_baseline.py`, `train_exp_sex_cabin.py`, `ensemble.py` |
| **部品** | 直接実行しない。スクリプトから呼び出されて使われる | `cv.py`, `features.py` |

「部品」は、CS でいうライブラリ/モジュール。`from features import FEATURE_FUNCTIONS`
のような行で読み込まれて使われる。

---

## 1. 実行順

```
STEP 1  src/eda.py                  データを調べる
   ↓
STEP 2  src/train_baseline.py       最低ライン(基準スコア)を作る
   ↓
STEP 3  src/train_exp_sex_cabin.py  特徴量を足して試す  ← ここを何度も繰り返す
   ↓
STEP 4  src/ensemble.py             提出ファイルを作る
```

STEP 1・2 は最初に 1 回やれば済む。
**普段の作業は STEP 3 の繰り返し**で、良い結果が出たら STEP 4 で提出物を作る。

部品の `cv.py` は STEP 2・3 から、`features.py` は STEP 3 から呼ばれる。

---

## 2. 各ファイルのマニュアル

### STEP 1 — `src/eda.py`

**何をするか**

データを読んで、どんな性質を持っているかを調べて画面に出す。
機械学習は一切しない。「まず現状を知る」だけのファイル。

**いつ実行するか**

一番最初に 1 回。データが変わらない限り、何度も実行する必要はない。

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe src/eda.py
```

**何が出てくるか**

画面に 8 個のセクションが順番に表示され、同じ内容が `src/eda_report.json` にも保存される。

| セクション | 何を見ているか | なぜ大事か |
|---|---|---|
| 1. データの大きさ | 行数・列数 | データ量の把握。891 行は機械学習としてはかなり小さい |
| 2. 欠損値 | どの列が何%空欄か | 空欄をどう埋めるか決める必要がある |
| 3. 目的変数の分布 | 予測したい列の偏り | 極端に偏っていると特別な対策が要る |
| 4. 数値列との相関 | 数値の列と結果の関係の強さ | -1〜+1 の値。絶対値が大きいほど関係が強い |
| 4-2. カテゴリ列との関係 | 文字列の列ごとの生存率 | **相関係数は数値列にしか使えない**ので、文字列列はこちらで見る |
| 5. カテゴリ列 | 文字列の列に何種類の値があるか | 種類が多すぎる列(Name など)はそのまま使えない |
| 6. 行の構造 | ID の重複、グループの有無 | **CV の分け方に直結する。一番見落としやすく実害が大きい** |
| 7. 特徴量の方針案 | 上の観測から出した仮説 | 次に何を作るかの候補リスト |
| 8. CV の設計方針 | どう分けて採点すべきか | STEP 2 の設計根拠になる |

**触ってよい場所**

ファイル上部の定数。他のコンペで使い回すときはここを変える。

```python
TARGET_COL = "Survived"    # 予測したい列の名前
ID_COL = "PassengerId"     # 各行を識別する列の名前
```

判定の基準値もここにある。例えば「歪度がいくつ以上なら偏っているとみなすか」など。

```python
HIGH_MISSING_RATIO = 0.10          # 欠損率がこれ以上なら「欠損が多い」
MIN_ROWS_FOR_CATEGORY_STATS = 20   # 行数がこれ未満のカテゴリは無視する
```

**中身の構造**

関数が「調べる係」と「仮説を出す係」に分かれている。

- `summarize_*` / `find_*` — データを調べて表(DataFrame)を返す
- `compute_category_spread` — 調べた表から差を計算する
- `suggest_*` — 調べた結果を見て仮説を 1 種類提案する(6 個ある)
- `build_hypotheses` — 上の `suggest_*` を全部呼んで 1 つのリストにまとめる
- `main` — 全部を順番に呼んで、画面表示と JSON 保存をする

新しい観点を足したいときは、`suggest_*` と同じ形の関数を 1 つ書いて、
`build_hypotheses` の中に 1 行足せばよい。

---

### STEP 2 — `src/train_baseline.py`

**何をするか**

**わざと弱い**モデルを 1 本だけ作って、基準になるスコアを出す。
使う列は加工なしの数値列 5 つ(`Pclass`, `Age`, `SibSp`, `Parch`, `Fare`)だけ。

**なぜわざと弱くするのか**

「工夫してどれだけ良くなったか」を測るための物差しだから。
ここで頑張ってしまうと、後から特徴量を足したときの改善分が見えなくなる。

**いつ実行するか**

最初に 1 回だけ。**このファイルは基準なので、以後は書き換えない。**

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe src/train_baseline.py
```

**現在の結果**

```
CV AUC = 0.7550   Fold別 = 0.8086 / 0.8017 / 0.7144 / 0.7265 / 0.7347
```

**中身の構造**

```python
BASELINE_FEATURE_COLUMNS = ["Pclass", "Age", "SibSp", "Parch", "Fare"]

def make_baseline_features(fold_train_df, fold_valid_df, test_df):
    """使う列を取り出して、Age と Fare の空欄を中央値で埋める"""

def make_baseline_model():
    """学習前の新しい LightGBM を 1 つ返す"""

def main():
    """データを読んで run_cv に渡し、結果を保存する"""
```

`make_baseline_features` の中に「fold 内 train だけを使う範囲」というコメントで
囲まれた部分がある。ここが**カンニング防止の境界線**。
中央値を計算するのに使ってよいのは学習用の 4/5 だけで、
採点用の 1/5 と test を使ってはいけない。

---

### 部品 — `src/cv.py`

**何をするか**

**採点のルールそのもの。このプロジェクトで最も重要なファイル。**

891 行のデータを 5 つに分け、「4/5 で学習 → 残り 1/5 で採点」を 5 回繰り返す。
CS でいうところのテストランナーにあたる。

**★ このファイルは書き換えないこと**

理由: 採点ルールを実験ごとに変えると、過去のスコアと比較できなくなる。
「昨日は 80 点、今日は 85 点」と言えるのは、テストの問題が同じときだけ。

**中身は関数 2 つだけ**

```python
def get_folds(df, target_col, ...):
    """891 行を 5 グループに分けて、行番号のリストを返す"""

def run_cv(train_df, test_df, feature_fn, model_fn, target_col, ...):
    """5 回学習・採点して、OOF 予測・test 予測・スコアを返す"""
```

**`run_cv` の引数の考え方**

`feature_fn` と `model_fn` に「関数そのもの」を渡す形になっている。
これは CS でいうコールバック/依存性注入で、
**採点の手順は固定したまま、特徴量とモデルだけを差し替えられる**ようにするため。

| 引数 | 渡すもの | 役割 |
|---|---|---|
| `feature_fn` | 関数 | (fold内train, fold内valid, test) を受け取り、特徴量に変換して返す |
| `model_fn` | 関数 | 引数なしで呼ぶと、学習前の新しいモデルを 1 つ返す |

`model_fn` が「モデル」ではなく「モデルを作る関数」なのは、
fold ごとに毎回新品のモデルを用意して、前の fold の学習内容が混ざらないようにするため。

**戻り値**

```python
{
    "oof_pred":    # train と同じ行数の予測確率
    "test_pred":   # test の予測確率(5 fold の平均)
    "fold_scores": # fold ごとの AUC 5 個のリスト
    "cv_score":    # OOF 全体でまとめて計算した AUC
}
```

**用語**

- **fold(フォールド)** — 5 分割したうちの 1 グループ
- **OOF (Out-Of-Fold)** — その行を学習に使っていないモデルが出した予測。カンニング無しの予測
- **AUC** — 分類の性能指標。0.5 がでたらめ、1.0 が完璧

---

### 部品 — `src/features.py`

**何をするか**

**新しい列を作る関数の置き場。あなたが一番よく触るファイル。**

**ルール: 1 つの関数で 1 つの列だけ作る**

こう書くことで、「この特徴量だけオフにする」が簡単にできる。

```python
def add_family_size(df: pd.DataFrame) -> pd.DataFrame:
    """同乗している家族の人数を表す family_size 列を追加する。"""
    df = df.copy()
    # 兄弟配偶者の数 + 親子の数 + 本人1人
    df["family_size"] = df["SibSp"] + df["Parch"] + 1
    return df
```

決まった形は 3 つ。

1. 引数は `df` 1 つ、戻り値も `df`
2. 最初に `df = df.copy()` する(元のデータを壊さないため)
3. 列を 1 つ足して `return df`

**ファイル末尾のスイッチ**

```python
FEATURE_FUNCTIONS = [
    add_sex_numeric,
    add_cabin_missing_flag,
    # add_embarked_numeric,   ← # が付いているのでオフ
    # add_age_missing,        ← オフ
    # add_title_category,     ← オフ
]
```

行頭の `#` を消せばオン、付ければオフ。
効かなかった特徴量は**削除せず `#` を付けて残す**。
「これは試して駄目だった」という記録が消えると、後で同じことをまた試すことになる。

**★ ここに書いてはいけない処理**

**他の行の情報を使う計算**は、このファイルに書いてはいけない。

| 書いてよい(その行だけで決まる) | 書いてはいけない(他の行を見る) |
|---|---|
| `df["SibSp"] + df["Parch"] + 1` | 平均値・中央値で空欄を埋める |
| `df["Cabin"].isna()` | その値が何回出てくるか数える(頻度) |
| `df["Sex"].map({"male": 0, "female": 1})` | グループごとの集計 |

判断の仕方: **「この計算は、その 1 行だけ見れば決まるか?」**
決まらない計算は、カンニング(リーク)になる可能性があるため、
`train_exp_sex_cabin.py` 側の「fold 内 train だけを使う範囲」で行う必要がある。

---

### STEP 3 — `src/train_exp_sex_cabin.py`

**何をするか**

`features.py` で作った特徴量を使ってモデルを学習し、スコアを出す。
**普段の作業はこのファイルと `features.py` の往復になる。**

**いつ実行するか**

特徴量を足す/外すたび。1 回 30 秒ほど。

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe src/train_exp_sex_cabin.py
```

**現在の結果**

```
CV AUC = 0.8750   Fold別 = 0.9064 / 0.8936 / 0.8398 / 0.8567 / 0.8831
```

**★ 触る場所は 37 行目の 1 箇所**

```python
EXPERIMENT_FEATURE_COLUMNS = BASELINE_FEATURE_COLUMNS + ["sex_numeric", "cabin_missing"]
```

ここに**列名**を足す。`features.py` に足すのは**関数名**なので、間違えないこと。

| ファイル | 足すもの | 例 |
|---|---|---|
| `features.py` の `FEATURE_FUNCTIONS` | 関数名(クォート無し) | `add_family_size,` |
| `train_exp_sex_cabin.py` の `EXPERIMENT_FEATURE_COLUMNS` | 列名(クォート付き) | `"family_size"` |

**安全装置がある**

37 行目への追加を忘れると、作った列は黙って捨てられる。
そうなると「特徴量を足したのにスコアが 1 ミリも変わらない」という気づきにくい失敗になるため、
検知して止めるようにしてある。

```
AssertionError: features.py が作った列 ['family_size'] が
EXPERIMENT_FEATURE_COLUMNS に入っていません。
```

このエラーが出たら、37 行目に列名を足せばよい。

---

### STEP 4 — `src/ensemble.py`

**何をするか**

学習済みの予測結果から、提出用の `data/submission.csv` を作る。

**やっていること**

モデルが出すのは「生存する確率」(0.0〜1.0 の小数)だが、
提出する必要があるのは 0 か 1 のどちらか。その境目を決めている。

1. OOF 予測を使って、正解率が最も高くなる境目を 0.01 刻みで探す
2. 見つけた境目(現在は 0.56)を test の予測に当てはめて 0/1 にする
3. `data/submission.csv` に書き出す
4. 行数と `PassengerId` の並びが `data/test.csv` と一致するか検証する

**いつ実行するか**

Kaggle に提出したくなったとき。

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe src/ensemble.py
```

**★ 重要なルール**

境目を探すのに使ってよいのは **OOF 予測(train 側)だけ**。
test の予測を見て境目を調整すると、それはカンニングになる。

**名前について**

「アンサンブル」は本来、複数のモデルの予測を混ぜて精度を上げる手法のこと。
今は採用モデルが 1 本だけなので、混ぜる処理は動いていない。
モデルが 2 本以上になったら、ここに混ぜる処理が加わる。

---

## 3. 特徴量を 1 つ試す手順(まとめ)

### ① `src/features.py` に関数を書く

```python
def add_family_size(df: pd.DataFrame) -> pd.DataFrame:
    """同乗している家族の人数を表す family_size 列を追加する。"""
    df = df.copy()
    df["family_size"] = df["SibSp"] + df["Parch"] + 1
    return df
```

### ② 同じファイルのリストに関数名を足す

```python
FEATURE_FUNCTIONS = [
    add_sex_numeric,
    add_cabin_missing_flag,
    add_family_size,        # 追加
]
```

### ③ `src/train_exp_sex_cabin.py` の 37 行目に列名を足す

```python
EXPERIMENT_FEATURE_COLUMNS = BASELINE_FEATURE_COLUMNS + ["sex_numeric", "cabin_missing", "family_size"]
```

### ④ 実行する

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe src/train_exp_sex_cabin.py
```

### ⑤ 5 つの数字を見比べて、何個上がったか数える

```
今まで: 0.9064 / 0.8936 / 0.8398 / 0.8567 / 0.8831
今回  : ????? / ????? / ????? / ????? / ?????
```

| 結果 | 判断 |
|---|---|
| 5 個中 4〜5 個上がった | **採用**。そのまま残す |
| 3 個以下 | **不採用**。`#` を付けて戻す |

**平均だけ見てはいけない。** 平均が上がっていても、
1 つの fold がたまたま大きく伸びただけということが実際にあった。

### ⑥ `experiments/log.md` に 1 行書く

**上がらなかった実験こそ記録する。** 何を試して駄目だったかが残らないと、
数週間後に同じことをまた試すことになる。

---

## 4. やってはいけないこと

| してはいけないこと | 理由 |
|---|---|
| `cv.py` を書き換える | 採点ルールが変わり、過去のスコアと比較できなくなる |
| 一度に 2 つ以上の特徴量を足す | どちらが効いたか分からなくなる |
| 平均スコアだけで採否を決める | fold 1 個のまぐれで判断してしまう |
| 効かなかった実験を消す | 同じ失敗を繰り返す |
| `features.py` に平均・頻度の計算を書く | カンニング(リーク)になり、CV が嘘をつく |
| `train_baseline.py` を改造する | 基準がずれて改善量が測れなくなる |

---

## 5. 用語集

| 用語 | 意味 |
|---|---|
| **特徴量** | モデルに与える列のこと。「新しい特徴量を作る」= 新しい列を計算して足す |
| **CV (Cross Validation)** | データを分割して、学習と採点を複数回繰り返す評価方法 |
| **fold** | CV で分割したグループ 1 つ分 |
| **OOF (Out-Of-Fold)** | その行を学習に使っていないモデルによる予測。カンニング無しの予測値 |
| **AUC** | 分類性能の指標。0.5 でたらめ、1.0 完璧。今は 0.8750 |
| **リーク (Data Leakage)** | 本来知らないはずの情報が混入すること。CV だけ良くなり本番で落ちる |
| **ベースライン** | 比較の基準にする、あえて素朴なモデル |
| **LB (Leaderboard)** | Kaggle 上の順位表。提出すると出るスコア |
| **LightGBM** | 決定木を大量に組み合わせるモデル。表形式データで定番 |
| **StratifiedKFold** | 分割時に、各グループの正解の比率が同じになるように分ける方法 |

---

## 6. 困ったときは

| 症状 | 原因と対処 |
|---|---|
| `ModuleNotFoundError` | `.venv` の Python を使っていない。`./.venv/Scripts/python.exe` で実行する |
| 日本語が文字化けする | 先頭に `PYTHONIOENCODING=utf-8` を付ける |
| `AssertionError: features.py が作った列...` | `train_exp_sex_cabin.py` の 37 行目に列名を足す |
| 特徴量を足したのにスコアが全く変わらない | 上と同じ原因の可能性。安全装置が出るはずだが、出ない場合は列名のスペルを確認 |
| `KeyError: 'xxx'` | 列名のスペルミス。`data/train.csv` の 1 行目で正しい綴りを確認する |
