"""⑤診断モデル — 検査値から「悪性かどうか」を予測する。

■ ★この章で一番大事なこと：患者単位split（リーク防止）
  1人の患者は複数回検査を受ける。普通にランダムに train/test を分けると、
  同じ患者の検査が train と test の両方に入ってしまう。
  すると「その患者の体質」をカンニングでき、本番より点が高く出る（＝リーク）。
  だから『患者ごと』に train/test を分ける（GroupShuffleSplit / GroupKFold）。
  たとえ話: 試験で「同じ人の別の答案」を練習に使ったら、その人の本番は当てやすい。
            だから人ごと（患者ごと）にきっぱり分ける。

■ クラス不均衡への対応
  悪性はまれ（約15%）。何も対策しないと「全部良性」と答えるだけのモデルになりがち。
  class_weight='balanced' で、少数派(悪性)の間違いを重く罰して、ちゃんと見つけさせる。

■ 検証
  GroupKFold で交差検証し、AUC（後述）で安定した実力を測る。

実行:
    python -m medical_pipeline.model   （先に features を実行しておくこと）
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score

from .common import OUTPUT_DIR, SEED, ensure_dirs
from .features import FEATURES_PATH, run_features

# 予測に使う手がかり。pid_hash や exam_id は識別子なので入れない（リークの元）。
FEATURES = ["tumor_size_mm", "ki67_pct", "nuclear_atypia", "mitosis_count",
            "cell_density", "age", "size_x_ki67", "high_mitosis", "sex_M"]
TARGET = "malignant"
GROUP = "pid_hash"
BUNDLE_PATH = OUTPUT_DIR / "model_bundle.joblib"


def make_xyg(df: pd.DataFrame):
    """データを 手がかりX / 答えy / グループg(患者) に分ける。"""
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()
    g = df[GROUP].copy()
    return X, y, g


def train(df: pd.DataFrame | None = None, save: bool = True) -> dict:
    """患者単位split＋交差検証でモデルを学習・検証して結果一式を返す。"""
    ensure_dirs()
    if df is None:
        df = pd.read_csv(FEATURES_PATH) if FEATURES_PATH.exists() else run_features()

    X, y, g = make_xyg(df)

    # --- 患者単位で train/test を分ける（同じ患者は片方だけに入る）---
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups=g))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    g_train = g.iloc[train_idx]

    # 検算: train と test に同じ患者がいないこと（リークしていないこと）を確認。
    overlap = set(g.iloc[train_idx]) & set(g.iloc[test_idx])
    assert not overlap, f"患者リーク: {len(overlap)} 人が train/test 両方に存在"

    # --- 本命: ランダムフォレスト（不均衡対応つき）---
    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced",
        random_state=SEED, n_jobs=-1,
    )

    # --- 交差検証（患者単位の GroupKFold・AUCで評価）---
    gkf = GroupKFold(n_splits=5)
    cv_auc = cross_val_score(model, X_train, y_train, groups=g_train,
                             cv=gkf, scoring="roc_auc")

    model.fit(X_train, y_train)

    # 確率予測（陽性=悪性の確率）。後の評価で閾値を変えて指標を出す。
    proba_test = model.predict_proba(X_test)[:, 1]

    print("=== モデル検証（患者単位split・不均衡対応）===")
    print(f"交差検証 AUC（5分割の平均）: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}")
    print(f"train 患者数 {g.iloc[train_idx].nunique()} / test 患者数 {g.iloc[test_idx].nunique()}"
          f"（重複 0 ＝リークなし）")
    print(f"test 検査件数 {len(y_test)} / うち悪性 {int(y_test.sum())}")

    bundle = {
        "model": model,
        "features": FEATURES,
        "X_test": X_test, "y_test": y_test, "proba_test": proba_test,
        "cv_auc": cv_auc,
    }
    if save:
        joblib.dump(bundle, BUNDLE_PATH)
        print(f"保存: {BUNDLE_PATH.name}")
    return bundle


def main() -> None:
    train()


if __name__ == "__main__":
    main()
