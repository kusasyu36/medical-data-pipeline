# medical-data-pipeline

医療／病理データを正しく扱うためのデータパイプラインを、自己完結（合成データ・外部依存最小）で実装した学習用プロジェクト。

## カバーするテーマ
- 匿名化（de-identification）— 直接識別子の除去・ハッシュ化・日付シフト
- ETL / データ品質（QC）— 欠損・外れ値・単位ゆれの修復、コホート構築
- リーク防止 — **患者単位 split**（同一患者が train/test に跨らない）
- クラス不均衡対応（疾患は稀）
- 医療評価指標 — 感度 / 特異度 / PPV / NPV / AUC / 混同行列

## 構成（src/medical_pipeline/）
| ファイル | 役割 |
|---|---|
| generate_data.py | 合成の患者×検査データ生成（不均衡・欠損・単位ゆれを仕込む） |
| deidentify.py | 匿名化（ハッシュ化・日付シフト） |
| etl.py | QC → 突合 → コホート構築（冪等） |
| features.py | 特徴量＋可視化 |
| model.py | 患者単位 split ＋交差検証＋不均衡対応の診断モデル |
| evaluate.py | 医療指標の自前計算＋ROC曲線・混同行列 |
| value.py | feature importance ＋発見＋限界を report.md に出力 |

## 実行
```bash
arch -arm64 python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
python -m medical_pipeline.generate_data   # 以降 deidentify→etl→features→model→evaluate→value
pytest
```

## 結果（合成データ）
AUC 0.862 / 感度 79.8% / 特異度 81.0%（「全員陰性」ベースラインは感度0%で無価値）。pytest 9件 green。

## 限界
合成データに基づく学習用の実装であり、実際の臨床データ・統計値ではない。相関は因果ではない。実運用には実データ接続・規制/倫理対応・専門家の検証が必要。

---
> 📝 学習目的の自己完結プロジェクトです（合成データで動く再実装）。AIコーディング支援を活用して実装し、設計・各処理を自分の言葉で説明できる状態にした上で公開しています。研究成果ではなく学習用です。
