"""匿名化 と ETL のテスト。"""

from __future__ import annotations

import pandas as pd

from medical_pipeline.deidentify import DIRECT_IDENTIFIERS, _hash_id, deidentify
from medical_pipeline.etl import clean_exams, build_cohort
from medical_pipeline.generate_data import generate


def test_generate_has_pii_and_imbalance():
    """生成データに個人情報列があり、陽性がまれ(不均衡)であること。"""
    patients, exams = generate(n_patients=120, seed=1)
    for col in DIRECT_IDENTIFIERS:
        assert col in patients.columns        # 氏名・カルテ番号・生年月日がある
    pos = exams["malignant"].mean()
    assert 0.0 < pos < 0.4                     # まれ（不均衡）


def test_deidentify_removes_identifiers():
    """匿名化で直接識別子が消え、仮名(pid_hash)が付くこと。"""
    patients, exams = generate(n_patients=120, seed=2)
    p, e = deidentify(patients, exams, save=False)
    for col in DIRECT_IDENTIFIERS + ["patient_id"]:
        assert col not in p.columns
        assert col not in e.columns
    assert "pid_hash" in p.columns and "pid_hash" in e.columns


def test_hash_is_deterministic_and_irreversible():
    """同じIDは同じハッシュ・別IDは別ハッシュ・元IDは含まれない。"""
    h1 = _hash_id("P00001")
    h2 = _hash_id("P00001")
    h3 = _hash_id("P00002")
    assert h1 == h2 and h1 != h3
    assert "P00001" not in h1


def test_clean_exams_fixes_types_and_dupes():
    """型修復(全角空白文字→数値)・重複除去・欠損補完が効くこと。"""
    df = pd.DataFrame({
        "exam_id": ["E1", "E2", "E2"],          # E2 が重複
        "pid_hash": ["A", "B", "B"],
        "tumor_size_mm": [10.0, None, None],     # 欠損
        "ki67_pct": ["　20.0 ", "30.0", "30.0"],  # 全角空白混じり文字
        "nuclear_atypia": [1.0, 2.0, 2.0],
        "mitosis_count": [3.0, 5.0, 5.0],
        "cell_density": [40.0, 50.0, 50.0],
        "malignant": [0, 1, 1],
    })
    out = clean_exams(df)
    assert len(out) == 2                         # 重複が1つに
    assert pd.api.types.is_numeric_dtype(out["ki67_pct"])  # 数値化された
    assert out["tumor_size_mm"].isna().sum() == 0          # 欠損が埋まった


def test_cohort_adults_only():
    """コホート構築で18歳未満が除外されること。"""
    df = pd.DataFrame({"age": [10, 18, 65, 5], "malignant": [0, 1, 0, 1]})
    out = build_cohort(df)
    assert (out["age"] >= 18).all()
    assert len(out) == 2
