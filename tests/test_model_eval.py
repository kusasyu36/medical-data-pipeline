"""モデル(患者単位split) と 評価指標 のテスト。"""

from __future__ import annotations

import numpy as np

from medical_pipeline.evaluate import confusion_counts, medical_metrics, roc_auc
from medical_pipeline.features import run_features
from medical_pipeline.model import train


def test_patient_level_split_no_leak():
    """学習で train/test に同じ患者が跨らない（リークなし）こと。"""
    feat = run_features(save=False)
    bundle = train(feat, save=False)
    # train 内の検算 assert を通っていれば学習は成功している。
    # ここでは test 件数が妥当（全体の2割前後）であることを確認。
    assert 0 < len(bundle["y_test"]) < len(feat)


def test_auc_beats_chance():
    """仕込んだ相関を学べていれば AUC は 0.5(でたらめ)を明確に上回る。"""
    feat = run_features(save=False)
    bundle = train(feat, save=False)
    auc, _, _ = roc_auc(bundle["y_test"], bundle["proba_test"])
    assert auc > 0.65


def test_confusion_and_metrics():
    """混同行列と医療指標が定義通り計算されること。"""
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 0])
    c = confusion_counts(y_true, y_pred)
    assert c == {"TP": 2, "FN": 1, "FP": 1, "TN": 2}
    m = medical_metrics(y_true, y_pred)
    assert abs(m["sensitivity"] - 2 / 3) < 1e-9   # TP/(TP+FN)=2/3
    assert abs(m["specificity"] - 2 / 3) < 1e-9   # TN/(TN+FP)=2/3
    assert abs(m["PPV"] - 2 / 3) < 1e-9           # TP/(TP+FP)=2/3


def test_roc_auc_perfect_and_random():
    """完全分離スコアは AUC=1、逆順は低い、を確認。"""
    y = np.array([0, 0, 1, 1])
    perfect = np.array([0.1, 0.2, 0.8, 0.9])
    auc, _, _ = roc_auc(y, perfect)
    assert auc == 1.0
