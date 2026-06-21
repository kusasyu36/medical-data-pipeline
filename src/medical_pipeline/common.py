"""共通の道具箱（出力先・乱数シード・日本語フォント）。

どのファイルからも使う「みんなで共有する小物」をここに置く。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# プロジェクトのルート（このファイルから2つ上 = src/ の親）。
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"             # 生成データ・中間データを置く場所
OUTPUT_DIR = ROOT / "outputs"        # レポートやモデルの保存先
FIGURE_DIR = OUTPUT_DIR / "figures"  # グラフの保存先

SEED = 42  # 乱数の種。毎回同じ結果にして再現性を出す（誰がやっても同じ図になる）。


def ensure_dirs() -> None:
    """出力フォルダを作る（無ければ作る・あっても何も起きない＝冪等）。"""
    for d in (DATA_DIR, OUTPUT_DIR, FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def new_rng(seed: int = SEED) -> np.random.Generator:
    """乱数発生器を作る小道具。seed を固定すると毎回同じ乱数列になる。"""
    return np.random.default_rng(seed)


def setup_japanese_font() -> None:
    """グラフの日本語が「□□□」(豆腐)に化けないよう、日本語フォントを設定する。

    Mac に入っていそうな日本語フォントを順に探して使う。見つからなければ
    そのまま（英数字は出る）。マイナス記号の化けも防ぐ。
    """
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "YuGothic",
                  "Yu Gothic", "AppleGothic", "Noto Sans CJK JP"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
