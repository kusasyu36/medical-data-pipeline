"""⑥評価 — 医療で使う"ものさし"でモデルの実力を測る。

■ なぜ accuracy(正解率) だけではダメ？
  悪性はまれ(約15%)。「全部良性」と答えるだけで正解率は約85%になる。
  でもそれは1人も悪性を見つけられていない＝医療では最悪。
  だから医療では次の指標を見る。

■ 混同行列（confusion matrix）= 4つの数
  TP: 悪性を悪性と当てた   FN: 悪性を見逃した（一番こわい）
  FP: 良性を悪性と誤検知   TN: 良性を良性と当てた

■ 医療の代表的な指標
  - 感度(sensitivity/recall) = TP/(TP+FN) … 悪性をどれだけ見逃さず拾えたか。検診で最重要。
  - 特異度(specificity)      = TN/(TN+FP) … 良性をどれだけ正しく良性と言えたか。
  - PPV(陽性的中率/precision) = TP/(TP+FP) … 「悪性」と言ったうち本当に悪性の割合。
  - NPV(陰性的中率)          = TN/(TN+FN) … 「良性」と言ったうち本当に良性の割合。
  - AUC                      … 閾値に依らない総合力。0.5=でたらめ, 1.0=完璧。

■ トレードオフ
  「見逃しを減らす(感度↑)」と「誤検知が増える(特異度↓)」は綱引き。
  検診では見逃しが致命的なので、感度を優先して閾値を下げることが多い。

実行:
    python -m medical_pipeline.evaluate   （先に model を実行しておくこと）
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .common import FIGURE_DIR, ensure_dirs, setup_japanese_font
from .model import BUNDLE_PATH, train


def confusion_counts(y_true, y_pred) -> dict:
    """混同行列の4つの数（TP/FN/FP/TN）を数える。"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return {"TP": tp, "FN": fn, "FP": fp, "TN": tn}


def medical_metrics(y_true, y_pred) -> dict:
    """感度・特異度・PPV・NPV を計算する（0割りは0扱い）。"""
    c = confusion_counts(y_true, y_pred)
    tp, fn, fp, tn = c["TP"], c["FN"], c["FP"], c["TN"]

    def safe(a, b):
        return a / b if b > 0 else 0.0

    return {
        "sensitivity": safe(tp, tp + fn),   # 感度（見逃さない力）
        "specificity": safe(tn, tn + fp),   # 特異度
        "PPV": safe(tp, tp + fp),           # 陽性的中率
        "NPV": safe(tn, tn + fn),           # 陰性的中率
        **c,
    }


def roc_auc(y_true, scores) -> tuple[float, np.ndarray, np.ndarray]:
    """ROC曲線(FPR, TPR)と AUC を自前で計算する。

    AUC = ROC曲線の下の面積。閾値を高→低に動かしながら、
    各点での「偽陽性率(FPR)・真陽性率(TPR)」をたどって面積を台形則で積む。
    """
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(scores))  # スコアの高い順
    y = y_true[order]
    P = y.sum()
    N = len(y) - P
    if P == 0 or N == 0:
        return 0.5, np.array([0, 1]), np.array([0, 1])
    tpr = np.cumsum(y) / P                 # ここまでで拾えた陽性の割合
    fpr = np.cumsum(1 - y) / N             # ここまでの誤検知の割合
    tpr = np.concatenate([[0], tpr])
    fpr = np.concatenate([[0], fpr])
    auc = float(np.trapezoid(tpr, fpr))    # 台形則で面積
    return auc, fpr, tpr


def plot_roc_and_cm(y_true, scores, y_pred) -> None:
    """ROC曲線と混同行列を1枚に。"""
    setup_japanese_font()
    auc, fpr, tpr = roc_auc(y_true, scores)
    c = confusion_counts(y_true, y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "r--", lw=1, label="でたらめ (AUC=0.5)")
    axes[0].set_title("ROC曲線（左上に寄るほど良い）")
    axes[0].set_xlabel("偽陽性率 FPR (1-特異度)")
    axes[0].set_ylabel("真陽性率 TPR (感度)")
    axes[0].legend()

    mat = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
    im = axes[1].imshow(mat, cmap="Blues")
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["予測:良性", "予測:悪性"])
    axes[1].set_yticks([0, 1]); axes[1].set_yticklabels(["実際:良性", "実際:悪性"])
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=14)
    axes[1].set_title("混同行列")
    fig.colorbar(im, ax=axes[1], shrink=0.8)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "04_roc_confusion.png", dpi=120)
    plt.close()


def run_evaluate(threshold: float = 0.5) -> dict:
    """保存済みモデルを読み、test データで医療指標を出す。"""
    ensure_dirs()
    if BUNDLE_PATH.exists():
        import joblib
        bundle = joblib.load(BUNDLE_PATH)
    else:
        bundle = train()

    y_test = np.asarray(bundle["y_test"])
    proba = np.asarray(bundle["proba_test"])
    y_pred = (proba >= threshold).astype(int)

    auc, _, _ = roc_auc(y_test, proba)
    m = medical_metrics(y_test, y_pred)

    # 比較用ベースライン: 「全部良性」と答えるだけ。
    base_pred = np.zeros_like(y_test)
    base = medical_metrics(y_test, base_pred)

    print(f"=== 評価（test・閾値 {threshold}）===")
    print(f"AUC = {auc:.3f}（閾値に依らない総合力。0.5=でたらめ）")
    print(f"感度(見逃さない力) = {m['sensitivity']*100:5.1f}%  ← 検診で最重要")
    print(f"特異度            = {m['specificity']*100:5.1f}%")
    print(f"PPV(陽性的中率)   = {m['PPV']*100:5.1f}%")
    print(f"NPV(陰性的中率)   = {m['NPV']*100:5.1f}%")
    print(f"混同行列: TP={m['TP']} FN={m['FN']} FP={m['FP']} TN={m['TN']}")
    print(f"\n[参考] 『全部良性』ベースライン: 感度 {base['sensitivity']*100:.1f}%"
          "（1人も悪性を拾えない＝医療では無価値。accuracyは高く見えても無意味）")

    plot_roc_and_cm(y_test, proba, y_pred)
    print(f"図を保存: {FIGURE_DIR / '04_roc_confusion.png'}")

    return {"auc": auc, "metrics": m, "threshold": threshold}


def main() -> None:
    run_evaluate()


if __name__ == "__main__":
    main()
