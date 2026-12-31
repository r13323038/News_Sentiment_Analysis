# 使用 FinBERT 分析金融文本情緒

[English](README.md) · 繁體中文

本研究使用 Financial PhraseBank 比較四種英文金融文本情緒分類方法，並分析 FinBERT 在微調前後辨識正面（positive）、負面（negative）與中立（neutral）語句的表現。

## 分類結果

四種方法都使用相同的 484 句測試資料。微調後，FinBERT 正確分類的句數從 432 句增加到 439 句，Macro F1 從 0.8867 升至 0.8997。

| Model | Accuracy | Macro F1 | Positive F1 | Negative F1 | Neutral F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.5930 | 0.2482 | 0.0000 | 0.0000 | 0.7445 |
| TF-IDF + Logistic Regression | 0.7603 | 0.7096 | 0.6716 | 0.6281 | 0.8290 |
| ProsusAI/finbert | 0.8926 | 0.8867 | 0.8601 | 0.8889 | 0.9111 |
| Fine-tuned FinBERT | 0.9070 | 0.8997 | 0.8561 | 0.9120 | 0.9310 |

[ProsusAI 的模型說明](https://huggingface.co/ProsusAI/finbert)指出，公開版 FinBERT 已使用 Financial PhraseBank 微調。本研究在同一資料集上比較各模型，未使用獨立資料集進行外部驗證。

### 各類別的分類表現

微調後，FinBERT 正確辨識的中立語句從 246 句增至 263 句，正面語句從 126 句減至 119 句，負面語句則從 60 句減至 57 句。

以負面類別為例，模型將正面或中立語句誤判為負面的次數從 14 次降至 7 次，Precision 因此從 81.1% 升至 89.1%。另一方面，在 61 句負面語句中，漏判的句數從 1 句增至 4 句，Recall 從 98.4% 降至 93.4%。

![混淆矩陣（TF-IDF、原始 FinBERT、微調後的 FinBERT）](results/figures/confusion_matrices.png)

[完整評估結果](results/metrics/model_comparison.json) · [各類誤判次數與案例](results/metrics/error_analysis.json)

## 資料與方法

實驗使用 [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) 的 `sentences_50agree`。原始資料共 4,846 句。清理文字後，內容相同的句子只保留第一筆，包含兩組標籤不一致的重複句。其餘 4,838 句依情緒類別分層抽樣（`seed=42`），分為訓練集 3,870 句、驗證集 484 句和測試集 484 句。[資料統計](results/metrics/dataset_audit.json)

- **Majority baseline** 將所有句子歸為訓練集中最常見的類別（中立）。
- **TF-IDF + Logistic Regression** 使用 unigram 和 bigram 作為特徵，依驗證集的 Macro F1 選出 `C=2.0`。
- **FinBERT** 先直接評估 `ProsusAI/finbert`，再用訓練集微調三個 epoch。第一個 epoch 的驗證集 Macro F1 最高（0.8695），因此使用第一個 epoch 結束時的 checkpoint 評估測試集。[訓練紀錄](results/metrics/training_history.json) · [實驗設定](configs/experiment.yaml)

## 執行方式

在專案根目錄使用 Python 3.10 以上版本建立環境並執行測試。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

### 為新聞標題評分

以下指令使用 `ProsusAI/finbert` 處理[六則範例標題](data/sample/sample_news_headlines.csv)。輸出 CSV 包含預測類別、各類機率和情緒分數。情緒分數的計算方式為 `P(positive) − P(negative)`。

```bash
python scripts/predict.py \
  --input data/sample/sample_news_headlines.csv \
  --output data/output/sample_scored.csv \
  --model ProsusAI/finbert
```

### 重新訓練與評估

`run_experiments.py` 優先讀取 `data/archive/all_data.csv`。若該檔案不存在，程式會從 Hugging Face 載入上述資料集。以下指令會更新 `results/metrics/` 與 `results/figures/` 內的檔案。

```bash
python scripts/run_experiments.py
python scripts/generate_figures.py
```

微調後的模型儲存於 `models/finbert_sentiment/`。要使用該模型為新聞標題評分，請將上方指令的模型參數改為 `--model models/finbert_sentiment`。

## ETF 報酬方向分析

[原始研究](https://github.com/r13323038/News_Sentiment_Analysis/blob/64fdc12fbf68ca1750e9378f7858632f61650405/notebooks/04_analysis.ipynb)以 20 個交易日的資料，分析新聞情緒與 QQQ、SPY、DIA、IWM 漲跌方向的關係。模型使用同一批資料估計與評估，結果僅反映樣本內的表現。

目前的 [分析程式](notebooks/04_analysis.ipynb)已調整新聞與交易日的配對方式。原始新聞資料未收錄於此專案，先前的迴歸結果也未以新版程式重新估計。
