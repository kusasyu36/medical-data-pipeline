"""④特徴量づくり と 可視化。

■ 特徴量（feature）
  生の検査値に加え、モデルが学びやすい「料理した数字」を足す。
    - size_x_ki67    : 腫瘍径 × Ki67（大きく増殖が速いほど悪性疑い、の交互作用）
    - high_mitosis   : 核分裂数が多いか（0/1のフラグ）
  性別はワンホット化（文字→0/1）。

■ 可視化（医療データ特有の見どころ）
  - クラス不均衡: 陽性がどれだけ少ないかを棒グラフで（accuracyが当てにならない理由）
  - 分布       : 陽性/陰性で検査値の分布がどう違うか
  - 相関       : どの検査値が悪性と一緒に動くか

実行:
    python -m medical_pipeline.features
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 画面を出さずファイル保存だけ（サーバーでも動く）

import matplotlib.pyplot as plt
import pandas as pd

from .common import DATA_DIR, FIGURE_DIR, ensure_dirs, setup_japanese_font
from .etl import CLEAN_PATH, run_etl

FEATURES_PATH = DATA_DIR / "features.csv"

BASE_NUMERIC = ["tumor_size_mm", "ki67_pct", "nuclear_atypia", "mitosis_count", "cell_density", "age"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """クリーン表から特徴量を作る。"""
    df = df.copy()
    # 交互作用: 大きさ×増殖。掛け算で「両方高い」を1つの数字に。
    df["size_x_ki67"] = (df["tumor_size_mm"] * df["ki67_pct"] / 100).round(2)
    # フラグ: 核分裂数が中央値より多いか。
    df["high_mitosis"] = (df["mitosis_count"] > df["mitosis_count"].median()).astype(int)
    # 性別をワンホット（文字→0/1）。モデルは数字しか食べられない。
    df["sex_M"] = (df["sex"] == "M").astype(int)
    return df


def plot_class_balance(df: pd.DataFrame) -> None:
    """図1: クラス不均衡（陽性がどれだけ少ないか）。"""
    counts = df["malignant"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["良性(0)", "悪性(1)"], [counts.get(0, 0), counts.get(1, 0)],
           color=["#4f8cff", "#ff6b6b"])
    ax.set_title("クラス不均衡（悪性はまれ）")
    ax.set_ylabel("件数")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "01_class_balance.png", dpi=120)
    plt.close()


def plot_distributions(df: pd.DataFrame) -> None:
    """図2: 陽性/陰性で検査値の分布がどう違うか（箱ひげ）。"""
    cols = ["tumor_size_mm", "ki67_pct", "nuclear_atypia", "mitosis_count"]
    fig, axes = plt.subplots(1, len(cols), figsize=(14, 4))
    for ax, c in zip(axes, cols):
        data = [df.loc[df["malignant"] == 0, c], df.loc[df["malignant"] == 1, c]]
        ax.boxplot(data, tick_labels=["良性", "悪性"])
        ax.set_title(c)
    fig.suptitle("検査値の分布（良性 vs 悪性）")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "02_distributions.png", dpi=120)
    plt.close()


def plot_correlation(df: pd.DataFrame) -> None:
    """図3: 数値どうしの相関ヒートマップ。"""
    cols = BASE_NUMERIC + ["size_x_ki67", "malignant"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black")
    ax.set_title("相関（悪性と一緒に動く検査値は？）")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "03_correlation.png", dpi=120)
    plt.close()


def run_features(save: bool = True) -> pd.DataFrame:
    """ETL→特徴量→図 をまとめて実行し、特徴量テーブルを返す。"""
    ensure_dirs()
    setup_japanese_font()
    clean = pd.read_csv(CLEAN_PATH) if CLEAN_PATH.exists() else run_etl()
    feat = build_features(clean)

    plot_class_balance(feat)
    plot_distributions(feat)
    plot_correlation(feat)
    print(f"グラフ3枚を保存: {FIGURE_DIR}")

    if save:
        feat.to_csv(FEATURES_PATH, index=False, encoding="utf-8")
        print(f"保存: {FEATURES_PATH.name}（{len(feat)} 行 × {feat.shape[1]} 列）")
    return feat


def main() -> None:
    feat = run_features()
    print("\n---- 特徴量テーブル 先頭5行（一部列）----")
    show = ["pid_hash", "tumor_size_mm", "ki67_pct", "size_x_ki67", "high_mitosis", "malignant"]
    print(feat[show].head().to_string(index=False))


if __name__ == "__main__":
    main()
