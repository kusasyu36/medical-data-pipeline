"""⑦価値設計 — この分析は"誰の・どんな臨床判断"に役立つのか。

医療AIは「当てて終わり」では絶対にダメ。
「誰が・どんな意思決定に使い・間違えたら何が起きるか」まで考えて初めて価値になる。
ここでは結果を読み解き、誠実な但し書きつきの日本語レポート(outputs/report.md)を書く。

実行:
    python -m medical_pipeline.value   （先に model を実行しておくこと）
"""

from __future__ import annotations

import joblib
import pandas as pd

from .common import OUTPUT_DIR, ensure_dirs
from .evaluate import run_evaluate
from .model import BUNDLE_PATH, train

REPORT_PATH = OUTPUT_DIR / "report.md"


def feature_importance(bundle: dict) -> pd.Series:
    """モデルが各検査値をどれだけ予測に使ったか（降順）。"""
    imp = pd.Series(bundle["model"].feature_importances_, index=bundle["features"])
    return imp.sort_values(ascending=False)


def build_report(bundle: dict, eval_res: dict) -> str:
    imp = feature_importance(bundle)
    m = eval_res["metrics"]
    lines = []
    lines.append("# 病理AI 診断モデル レポート\n")
    lines.append("自動生成（`python -m medical_pipeline.value`）。"
                 "**合成データ**に基づく学習用の分析です。\n")

    lines.append("## 1. 誰の・どんな臨床判断に役立つか\n")
    lines.append("- **病理医**: 多数の標本のうち『悪性の疑いが高いもの』を先に確認する優先順位づけ（トリアージ）。")
    lines.append("- **検診運用**: 見逃し（偽陰性）を減らす二次チェックの補助。")
    lines.append("- **研究**: どの検査指標が悪性と強く関係するかの仮説出し。\n")

    lines.append("## 2. モデルの成績（患者単位split・初見データ）\n")
    lines.append(f"- 交差検証 AUC（5分割平均）: **{bundle['cv_auc'].mean():.3f}**")
    lines.append(f"- test AUC: **{eval_res['auc']:.3f}**（0.5=でたらめ / 1.0=完璧）")
    lines.append(f"- 感度（見逃さない力）: **{m['sensitivity']*100:.1f}%** / 特異度: {m['specificity']*100:.1f}%")
    lines.append(f"- PPV: {m['PPV']*100:.1f}% / NPV: {m['NPV']*100:.1f}%")
    lines.append(f"- 混同行列: TP={m['TP']} / FN={m['FN']}（見逃し）/ FP={m['FP']} / TN={m['TN']}\n")

    lines.append("## 3. モデルが重視した検査値（feature importance）\n")
    lines.append("| 順位 | 検査値 | 効き具合 |")
    lines.append("|---|---|---|")
    for rank, (name, val) in enumerate(imp.head(6).items(), 1):
        lines.append(f"| {rank} | {name} | {val:.3f} |")
    lines.append("")

    lines.append("## 4. 限界と注意（誠実な但し書き）\n")
    lines.append("- 本データは**合成データ**であり、実際の病理所見ではない。傾向はこちらが仕込んだルール。")
    lines.append("- **相関は因果ではない**。ある検査値が高いと悪性が多くても、その値が原因とは限らない。")
    lines.append("- **見逃し(偽陰性)の重大さ**: 医療では悪性の見逃しが致命的。閾値は感度を優先して調整すべき。")
    lines.append("- AIは**最終診断ではなく補助**。確定診断は必ず専門医が行う。")
    lines.append("- 実運用には、実データ接続・前向き検証・規制(薬機法等)・倫理審査・公平性(地域や性別の偏り)の確認が必要。")
    return "\n".join(lines)


def run_value(save: bool = True) -> str:
    ensure_dirs()
    bundle = joblib.load(BUNDLE_PATH) if BUNDLE_PATH.exists() else train()
    eval_res = run_evaluate()
    report = build_report(bundle, eval_res)
    if save:
        REPORT_PATH.write_text(report, encoding="utf-8")
        print(f"\nレポートを保存: {REPORT_PATH}")
    return report


def main() -> None:
    report = run_value()
    print("\n" + "=" * 50)
    print(report)


if __name__ == "__main__":
    main()
