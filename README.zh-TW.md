# 使用 FinBERT 分析金融新聞情緒

[![CI](https://github.com/r13323038/News_Sentiment_Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/r13323038/News_Sentiment_Analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
[![Code license: MIT](https://img.shields.io/badge/Code-MIT-green)](LICENSE)

[English](README.md) · 繁體中文

進一步微調 FinBERT 後，模型對哪一類語句的辨識能力有所改善？本研究比較四種英文金融文本情緒分類方法，並從情緒類別與標註者的一致程度兩個角度，分析微調前後的預測差異。

在相同的 484 句測試資料中，**微調後有 21 句由錯轉對，另有 14 句由對轉錯**。整體準確率從 89.26% 升至 90.70%。模型正確辨識了更多中立語句，但正面與負面類別的 Recall 均下降。

## 資料與方法

本研究使用 [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) 的 `sentences_50agree`。原始資料共 4,846 句。清理文字後，內容相同的語句只保留第一筆，兩組標籤不一致的重複句也採用相同規則。剩下的 4,838 句依情緒類別分層抽樣（`seed=42`）。

```mermaid
flowchart LR
    A["4,838 句"] --> B["訓練集<br/>3,870 句"]
    A --> C["驗證集<br/>484 句"]
    A --> D["測試集<br/>484 句"]
    B --> E["訓練模型"]
    C --> F["選擇 C 與 checkpoint"]
    E --> F
    F --> G["比較四種分類方法"]
    D --> G
    G --> H["分析誤判"]
```

Majority baseline 將所有語句歸為訓練集中最常見的中立類別。其餘需要選擇參數或權重的模型，均以驗證集的 Macro F1 為準。TF-IDF + Logistic Regression 選出的參數為 `C=2.0`。FinBERT 共微調三個 epoch，第一個 epoch 的驗證結果最佳，因此採用該次的 checkpoint。

[資料統計](results/metrics/dataset_audit.json) · [訓練紀錄](results/metrics/training_history.json) · [研究方法與參數設定](docs/methodology.md)

## 分類結果

[ProsusAI 發布的 FinBERT](https://huggingface.co/ProsusAI/finbert) 已使用 Financial PhraseBank 微調。以下結果來自同一資料集的一次切分，本研究未使用獨立資料集進行外部驗證。

| Model | Accuracy | Macro F1 | Positive F1 | Negative F1 | Neutral F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.5930 | 0.2482 | 0.0000 | 0.0000 | 0.7445 |
| TF-IDF + Logistic Regression | 0.7603 | 0.7096 | 0.6716 | 0.6281 | 0.8290 |
| Original FinBERT | 0.8926 | 0.8867 | 0.8601 | 0.8889 | 0.9111 |
| Fine-tuned FinBERT | 0.9070 | 0.8997 | 0.8561 | 0.9120 | 0.9310 |

![四種分類模型的準確率與 Macro F1 比較](results/figures/model_comparison.png)

[完整評估結果](results/metrics/model_comparison.csv) · [各類別 F1 比較圖](results/figures/per_class_f1.png)

## 錯誤分析

### 微調前後的變化

兩個版本都判對的有 418 句，都判錯的有 31 句。原本判錯的 52 句中，微調後有 21 句改判正確。原本判對的 432 句中，則有 14 句改判錯誤。

微調後，正確分類的中立語句從 246 句增至 263 句，正面語句從 126 句減至 119 句，負面語句從 60 句減至 57 句。微調後的 45 筆誤判中，有 34 筆是正面與中立兩類互相混淆。

**為什麼負面類別的 F1 仍然上升？** 模型把其他語句誤判為負面的次數從 14 次降至 7 次，Precision 因此從 81.1% 升至 89.1%。另一方面，在 61 句負面語句中，Recall 從 98.4% 降至 93.4%。

![Logistic Regression 與兩個版本 FinBERT 的混淆矩陣](results/figures/confusion_matrices.png)

### 標註一致性與分類表現

Financial PhraseBank 依標註者的一致程度提供四個彼此重疊的子集。本研究同時比對句子與標籤，將每筆資料歸入符合條件且一致性要求最高的子集。下表的組別沿用原始檔名，每句只計算一次。

| 組別 | 句數 | Original FinBERT 準確率（誤判數） | Fine-tuned FinBERT 準確率（誤判數） |
| --- | ---: | ---: | ---: |
| AllAgree | 214 | 97.66% (5) | 98.13% (4) |
| 75Agree | 117 | 92.31% (9) | 95.73% (5) |
| 66Agree | 79 | 83.54% (13) | 83.54% (13) |
| 50Agree | 74 | 66.22% (25) | 68.92% (23) |

標註一致性較低的組別，兩個版本的準確率都較低。50Agree 組僅占測試集的 **15.3%**，卻占微調後全部誤判的 **51.1%**。這項比較呈現錯誤的分布，無法據此判定個別句子的誤判原因。

[逐句比較統計、分組結果與誤判案例](results/metrics/error_analysis.json)

## 新聞情緒與 ETF 報酬方向（早期研究）

[原始研究](https://github.com/r13323038/News_Sentiment_Analysis/blob/64fdc12fbf68ca1750e9378f7858632f61650405/notebooks/04_analysis.ipynb)分析新聞情緒與 QQQ、SPY、DIA、IWM 每日漲跌方向的關係。模型使用相同的 20 個交易日進行估計與評估，結果僅反映樣本內的表現。

[目前的 notebook](notebooks/04_analysis.ipynb) 已調整新聞與交易日的配對方式。原始新聞資料未收錄於本專案，歷史迴歸結果也未以新版程式重新估計。[歷史結果與交易日配對方法](docs/market-analysis.md)

## 專案結構

```text
News_Sentiment_Analysis/
├── configs/                  # 實驗參數設定檔（YAML）
├── data/
│   ├── README.md             # 資料格式與 Financial PhraseBank 說明
│   └── sample/               # 快速推論測試用模擬新聞標題
├── docs/
│   ├── methodology.md        # 資料清理、切分與訓練流程說明
│   └── market-analysis.md    # 早期 ETF 分析與交易日對齊說明
├── notebooks/                # 探索性與歷史研究用 notebooks
├── results/
│   ├── figures/              # 模型比較、各類別 F1 與混淆矩陣圖表
│   └── metrics/              # 資料統計、指標比較表與錯誤分析 JSON
├── scripts/                  # CLI 執行腳本（run_experiments、predict、generate_figures）
├── src/finbert_analysis/     # 模組化 Python 套件（資料、訓練、評估、推論）
└── tests/                    # 單元測試（一致性分組、日期對齊、標籤與評估）
```

## 執行方式

在專案根目錄使用 Python 3.10 以上版本建立環境並執行測試。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

### 為六則範例新聞評分

[範例檔案](data/sample/sample_news_headlines.csv)包含六則模擬新聞標題。輸出 CSV 包含預測類別、各類機率與情緒分數 `P(positive) − P(negative)`。

```bash
python scripts/predict.py \
  --input data/sample/sample_news_headlines.csv \
  --output data/output/sample_scored.csv \
  --model ProsusAI/finbert
```

### 訓練與評估模型

以下指令會重新訓練與評估模型，並覆寫 `results/` 內的指標與圖表。若本機尚無快取，程式會從 Hugging Face 下載所需檔案。

```bash
python scripts/run_experiments.py --phrasebank
python scripts/generate_figures.py
```

訓練完成後，在新聞評分指令中改用 `--model models/finbert_sentiment` 即可載入微調後的模型。若只需評估兩個基準模型與原始 FinBERT，可在實驗指令加上 `--skip-finetune`。

省略 `--phrasebank` 時，程式會優先讀取本機的 `data/archive/all_data.csv`。由於該 CSV 未記錄各句所屬的子集，使用本機 CSV 時會略過標註一致性分析。[資料格式說明](data/README.md)

## 作者與授權

**林于順（Yu-Shun Lin）** · [GitHub](https://github.com/r13323038) · [LinkedIn](https://www.linkedin.com/in/r13323038/)

本專案的原創程式碼採用 [MIT 授權](LICENSE)。[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank)（Malo 等，2014）及錯誤分析中選錄的例句適用 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)。[ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) 原始模型權重適用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。
