"""③ETL — 匿名化データを集めて・整えて・1枚のクリーン表にする。

■ ETL とは
  Extract（取り出す）→ Transform（整える）→ Load（置く）。
  医療データは特に汚い（手入力ミス・単位ゆれ・欠損・重複）。分析の前に必ず掃除する。

■ ここでやる Transform（掃除）
  1. 型の修復 : ki67_pct の「　23.0 」のような全角空白混じり文字 → 数値に直す。
  2. 重複除去 : 完全に同じ検査行を1つにする。
  3. 外れ値処理: ありえない値（負の腫瘍径など）を欠損扱いにする。
  4. 欠損補完 : 数値の欠損を中央値で埋める（外れ値に強い）。
  5. 突合(join): 検査データに患者属性(年齢・性別・地域)を pid_hash でくっつける。

■ コホート構築（cohort）
  分析対象を決めること。ここでは「成人(18歳以上)」だけに絞る。
  研究では『どんな患者を対象にするか』の定義が結果を左右する重要ステップ。

■ 冪等（idempotent）
  run_etl は毎回ゼロから作り直して上書き保存する。何回流しても同じクリーン表。

実行:
    python -m medical_pipeline.etl
"""

from __future__ import annotations

import pandas as pd

from .common import DATA_DIR, ensure_dirs
from .deidentify import DEID_EXAMS_PATH, DEID_PATIENTS_PATH, deidentify

CLEAN_PATH = DATA_DIR / "clean_cohort.csv"

NUMERIC_COLS = ["tumor_size_mm", "ki67_pct", "nuclear_atypia", "mitosis_count", "cell_density"]


def clean_exams(exams: pd.DataFrame) -> pd.DataFrame:
    """検査テーブルの掃除: 型修復 → 重複除去 → 外れ値 → 欠損補完。"""
    df = exams.copy()

    # 1) 型の修復: 数値であるべき列が文字型なら、空白を消して数値化。
    for col in NUMERIC_COLS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            cleaned = (df[col].astype(str)
                       .str.replace("　", "", regex=False)  # 全角空白
                       .str.strip())
            df[col] = pd.to_numeric(cleaned, errors="coerce")  # 変換不能はNaN

    # 2) 重複除去（完全に同じ行を1つに）。
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)

    # 3) 外れ値処理: ありえない値（0以下や極端）を欠損にして後で補完。
    df.loc[df["tumor_size_mm"] <= 0, "tumor_size_mm"] = pd.NA
    df.loc[df["ki67_pct"] < 0, "ki67_pct"] = pd.NA
    df.loc[df["ki67_pct"] > 100, "ki67_pct"] = pd.NA

    # 4) 欠損補完: 中央値で埋める（平均より外れ値に強い）。
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    print(f"  掃除: 重複 {removed} 行除去 / 外れ値→欠損→中央値補完")
    return df


def merge_patient_attrs(exams: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    """検査(1行=1検査)に、患者属性(年齢・性別・地域)を pid_hash で突合する。"""
    keep = ["pid_hash", "age", "sex", "region"]
    merged = exams.merge(patients[keep], on="pid_hash", how="left")
    return merged


def build_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """コホート構築: 分析対象を『成人(18歳以上)』に絞る。"""
    before = len(df)
    df = df[df["age"] >= 18].reset_index(drop=True)
    print(f"  コホート: 成人(18歳以上)に限定 → {before} 件中 {len(df)} 件")
    return df


def run_etl(save: bool = True) -> pd.DataFrame:
    """ETL を頭から流して、クリーンなコホート表を返す（冪等）。"""
    ensure_dirs()
    print("ETL 開始")
    if not (DEID_PATIENTS_PATH.exists() and DEID_EXAMS_PATH.exists()):
        deidentify()
    patients = pd.read_csv(DEID_PATIENTS_PATH)
    exams = pd.read_csv(DEID_EXAMS_PATH)

    exams = clean_exams(exams)
    merged = merge_patient_attrs(exams, patients)
    cohort = build_cohort(merged)
    cohort = cohort.sort_values(["pid_hash", "exam_id"]).reset_index(drop=True)

    if save:
        cohort.to_csv(CLEAN_PATH, index=False, encoding="utf-8")
        print(f"保存: {CLEAN_PATH.name}（{len(cohort)} 行 × {cohort.shape[1]} 列）")
    return cohort


def main() -> None:
    cohort = run_etl()
    print("\n---- クリーン表 先頭5行 ----")
    print(cohort.head().to_string(index=False))
    print(f"\n陽性(悪性)率 = {cohort['malignant'].mean()*100:.1f}%")


if __name__ == "__main__":
    main()
