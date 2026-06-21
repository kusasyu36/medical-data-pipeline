"""①データ生成 — 合成の「患者 × 病理検査」データを作る（わざと汚す）。

■ なぜ合成データ？（たとえ話）
  本物の患者データは個人情報のかたまりで、勝手に使えない。
  そこで「現実そっくりの偽データ」を自分で作って練習する。
  ただし"本番の難しさ"を再現するため、わざと汚しておく:
    - 個人情報の列（氏名・カルテ番号・生年月日）を入れる → 後で匿名化する練習
    - 病気は「まれ」（陽性は約15%）            → クラス不均衡の練習
    - 欠損・単位ゆれ（全角空白混じり文字）・重複  → 品質チェック(QC)の練習
    - 1人の患者が複数回検査を受ける             → 患者単位split の練習

■ 仕込んだ相関（モデルが学べるように）
  腫瘍の大きさ・Ki67（増殖の指標）・核異型度・核分裂数 が高いほど「悪性(陽性)」に
  なりやすいようにしてある。AIがこの関係を見つけられるかを後で試す。

実行:
    python -m medical_pipeline.generate_data
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import DATA_DIR, SEED, ensure_dirs, new_rng

PATIENTS_PATH = DATA_DIR / "raw_patients.csv"
EXAMS_PATH = DATA_DIR / "raw_exams.csv"

SEXES = ["M", "F"]
REGIONS = ["東京", "大阪", "福岡", "札幌", "名古屋"]
FAMILY_NAMES = ["佐藤", "鈴木", "高橋", "田中", "渡辺", "伊藤", "山本", "中村"]


def _make_patients(rng: np.random.Generator, n_patients: int) -> pd.DataFrame:
    """患者マスタを作る（個人情報を含む）。1行＝1人。"""
    rows = []
    for i in range(n_patients):
        # patient_id は内部の通し番号。氏名・カルテ番号・生年月日は"直接識別子"。
        pid = f"P{i:05d}"
        name = rng.choice(FAMILY_NAMES) + "　" + rng.choice(list("一二三四五六七八九十"))
        mrn = f"MRN-{int(rng.integers(10_000_000, 99_999_999))}"  # カルテ番号
        age = int(np.clip(rng.normal(62, 14), 18, 95))            # 年齢（成人中心）
        birth_year = 2026 - age
        birth_date = f"{birth_year}-{int(rng.integers(1,13)):02d}-{int(rng.integers(1,29)):02d}"
        sex = rng.choice(SEXES)
        region = rng.choice(REGIONS)
        rows.append({"patient_id": pid, "name": name, "mrn": mrn,
                     "birth_date": birth_date, "age": age, "sex": sex, "region": region})
    return pd.DataFrame(rows)


def _make_exams(rng: np.random.Generator, patients: pd.DataFrame) -> pd.DataFrame:
    """検査データを作る。1人が1〜4回検査を受ける（＝患者と検査は1対多）。"""
    rows = []
    for _, p in patients.iterrows():
        n_exams = int(rng.integers(1, 5))
        # 患者ごとの"体質"（基礎リスク）。同じ患者の検査は似た値になる＝相関の元。
        base_risk = rng.normal(0, 1)
        for k in range(n_exams):
            tumor_size = float(np.clip(rng.normal(18 + 4 * base_risk, 8), 1, 60))   # mm
            ki67 = float(np.clip(rng.normal(20 + 8 * base_risk, 12), 0, 95))        # %
            atypia = float(np.clip(rng.normal(2.0 + 0.6 * base_risk, 0.8), 0, 4))   # 核異型度 0-4
            mitosis = float(np.clip(rng.normal(6 + 3 * base_risk, 4), 0, 40))       # 核分裂数/10HPF
            cell_density = float(np.clip(rng.normal(50 + 5 * base_risk, 15), 5, 100))

            # 悪性(陽性)になりやすさ＝危険因子の重み付き和。シグモイドで確率に。
            score = (0.06 * tumor_size + 0.05 * ki67 + 0.9 * atypia
                     + 0.12 * mitosis + 0.8 * base_risk - 6.5)
            prob = 1 / (1 + np.exp(-score))
            # 陽性が約15%になるよう、確率を少し抑えてサンプリング。
            label = int(rng.random() < prob * 0.7)

            rows.append({
                "exam_id": f"E{len(rows):06d}",
                "patient_id": p["patient_id"],
                "exam_date": f"2025-{int(rng.integers(1,13)):02d}-{int(rng.integers(1,29)):02d}",
                "tumor_size_mm": round(tumor_size, 1),
                "ki67_pct": round(ki67, 1),
                "nuclear_atypia": round(atypia, 2),
                "mitosis_count": round(mitosis, 1),
                "cell_density": round(cell_density, 1),
                "malignant": label,   # ← 予測したい答え（1=悪性, 0=良性）
            })
    return pd.DataFrame(rows)


def _dirty(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """現実の汚れを混ぜる: 欠損・単位ゆれ(全角空白の文字)・重複行。"""
    df = df.copy()

    # 1) ki67_pct の一部を「　23.0 」のような全角空白混じり"文字列"にする（単位ゆれ）。
    df["ki67_pct"] = df["ki67_pct"].astype(object)
    dirty_idx = rng.choice(df.index, size=len(df) // 12, replace=False)
    for i in dirty_idx:
        df.at[i, "ki67_pct"] = f"　{df.at[i, 'ki67_pct']} "

    # 2) tumor_size_mm の一部を欠損(NaN)にする。
    miss_idx = rng.choice(df.index, size=len(df) // 15, replace=False)
    df.loc[miss_idx, "tumor_size_mm"] = np.nan

    # 3) 完全な重複行を数行混ぜる（同じ検査が二重登録された想定）。
    dup = df.sample(n=8, random_state=SEED)
    df = pd.concat([df, dup], ignore_index=True)
    return df


def generate(n_patients: int = 800, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """患者マスタと検査データ（汚し済み）を作って CSV 保存する。"""
    ensure_dirs()
    rng = new_rng(seed)
    patients = _make_patients(rng, n_patients)
    exams = _dirty(_make_exams(rng, patients), rng)

    patients.to_csv(PATIENTS_PATH, index=False, encoding="utf-8")
    exams.to_csv(EXAMS_PATH, index=False, encoding="utf-8")

    pos_rate = exams["malignant"].mean()
    print(f"患者 {len(patients)} 人 / 検査 {len(exams)} 件を生成")
    print(f"陽性(悪性)率 = {pos_rate*100:.1f}%（まれ＝不均衡データ）")
    print(f"保存: {PATIENTS_PATH.name}, {EXAMS_PATH.name}")
    return patients, exams


def main() -> None:
    patients, exams = generate()
    print("\n---- 患者マスタ 先頭3行（個人情報入り）----")
    print(patients.head(3).to_string(index=False))
    print("\n---- 検査データ 先頭3行 ----")
    print(exams.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
