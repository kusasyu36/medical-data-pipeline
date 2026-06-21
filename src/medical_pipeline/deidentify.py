"""②匿名化（de-identification）— 個人を特定できる情報を消す/隠す。

■ なぜ必要？（たとえ話）
  研究や分析に患者データを使うとき、氏名やカルテ番号がそのまま残っていると
  「誰のデータか」分かってしまい、プライバシー侵害になる。
  だから分析に入る前に、個人を特定できる情報を「消す・置き換える」。

■ ここでやる3つの処理
  1. 直接識別子の除去 : 氏名・カルテ番号(mrn)・生年月日 を落とす。
  2. 仮名化(ハッシュ) : patient_id を一方向ハッシュに置き換える。
       同じ患者は同じ符号になる（＝検査をまとめられる）が、符号から本人は復元できない。
  3. 日付シフト       : 検査日を、患者ごとの秘密のズレ幅だけずらす。
       「いつ受けたか」の絶対日付は隠しつつ、患者内での前後関係は保てる。

■ 大事な原則
  匿名化は「分析に必要な情報は残し、本人を特定できる情報だけ消す」バランス。
  消しすぎると分析できず、残しすぎるとプライバシーが守れない。

実行:
    python -m medical_pipeline.deidentify
"""

from __future__ import annotations

import hashlib

import pandas as pd

from .common import DATA_DIR, ensure_dirs
from .generate_data import EXAMS_PATH, PATIENTS_PATH, generate

# 仮名化に使う秘密の塩(ソルト)。これを混ぜてハッシュすると、塩を知らない人は
# 「元のIDからハッシュを逆算」しにくくなる。本番は安全な場所に保管する。
SALT = "medical-pipeline-demo-salt-2026"

DEID_PATIENTS_PATH = DATA_DIR / "deid_patients.csv"
DEID_EXAMS_PATH = DATA_DIR / "deid_exams.csv"

# 直接識別子（そのまま個人が分かる列）。これらは落とす。
DIRECT_IDENTIFIERS = ["name", "mrn", "birth_date"]


def _hash_id(patient_id: str) -> str:
    """patient_id を一方向ハッシュ(SHA-256)で仮名化する。

    一方向＝ハッシュから元のIDは戻せない。でも同じIDは必ず同じハッシュになるので、
    「同じ患者の検査をまとめる」ことはできる（患者単位split に必須）。
    """
    h = hashlib.sha256((SALT + patient_id).encode("utf-8")).hexdigest()
    return "PT_" + h[:12]  # 先頭12文字だけ使う（十分に衝突しにくい）


def _date_shift_offsets(patient_ids, ) -> dict:
    """患者ごとの「日付をずらす日数」を、IDから決める（毎回同じ・再現可能）。"""
    offsets = {}
    for pid in patient_ids:
        # ハッシュの数値から -180〜+180 日のズレを決める。患者ごとに固定。
        h = int(hashlib.sha256((SALT + "date" + pid).encode()).hexdigest(), 16)
        offsets[pid] = (h % 361) - 180
    return offsets


def deidentify(patients: pd.DataFrame | None = None,
               exams: pd.DataFrame | None = None, save: bool = True):
    """患者・検査データを匿名化して返す（必要なら保存）。"""
    ensure_dirs()
    if patients is None or exams is None:
        if not (PATIENTS_PATH.exists() and EXAMS_PATH.exists()):
            generate()
        patients = pd.read_csv(PATIENTS_PATH)
        exams = pd.read_csv(EXAMS_PATH)

    offsets = _date_shift_offsets(patients["patient_id"].unique())

    # --- 患者マスタ ---
    p = patients.copy()
    p["pid_hash"] = p["patient_id"].map(_hash_id)   # 仮名化
    p = p.drop(columns=DIRECT_IDENTIFIERS + ["patient_id"])  # 直接識別子を除去

    # --- 検査データ ---
    e = exams.copy()
    e["pid_hash"] = e["patient_id"].map(_hash_id)
    # 日付シフト（患者ごとのズレを足す）。日付として読めれば加算、ダメなら欠損のまま。
    shifted = pd.to_datetime(e["exam_date"], errors="coerce") + pd.to_timedelta(
        e["patient_id"].map(offsets).fillna(0).astype(int), unit="D")
    e["exam_date"] = shifted.dt.strftime("%Y-%m-%d")
    e = e.drop(columns=["patient_id"])

    # 検算: 直接識別子が本当に消えているか確認（残っていたら事故）。
    leaked = [c for c in DIRECT_IDENTIFIERS if c in p.columns or c in e.columns]
    assert not leaked, f"匿名化もれ: {leaked}"

    if save:
        p.to_csv(DEID_PATIENTS_PATH, index=False, encoding="utf-8")
        e.to_csv(DEID_EXAMS_PATH, index=False, encoding="utf-8")
        print(f"匿名化して保存: {DEID_PATIENTS_PATH.name}, {DEID_EXAMS_PATH.name}")
    print(f"  除去した直接識別子: {DIRECT_IDENTIFIERS}")
    print(f"  patient_id → 仮名(pid_hash) に置換 / 検査日を患者ごとにシフト")
    return p, e


def main() -> None:
    p, e = deidentify()
    print("\n---- 匿名化後の患者マスタ 先頭3行（氏名・カルテ番号・生年月日は消えた）----")
    print(p.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
