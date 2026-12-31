# FinBERT 金融新聞情緒分析

以 FinBERT 進行金融新聞情緒分類微調、基準模型比較、錯誤分析與美股 ETF 漲跌方向探索性研究。

[English](README.md) · [繁體中文](README.zh-TW.md)

## 1. 研究概述

本專案探討領域預訓練語言模型（`ProsusAI/finbert`）於金融文本情緒分類的表現，並研究如何將新聞標題層級的情緒分數彙整為交易日特徵，連結至美股指數型 ETF（`QQQ`、`SPY`、`DIA`、`IWM`）的每日報酬方向。

核心研究重心為 **Financial NLP**：包含資料集品質盤點、去重後分層切分、保留原始模型標籤對應、與傳統機器學習基準模型比較，以及結構化錯誤分析。次要部分保留原始的**動態羅吉斯迴歸探索性市場分析**，修正時間對齊邏輯並明確揭露小樣本與樣本內評估限制。

## 2. 主要發現

`ProsusAI/finbert` 曾以 Financial PhraseBank 微調，可能已看過部分測試句。以下比較來自單次切分，未檢定模型間差異是否顯著。

- **情緒分類基準比較（`Financial PhraseBank`，`sentences_50agree`，`N_test = 484`）：**
  - `Fine-tuned FinBERT` 達到 **0.9070 Accuracy** 與 **0.8997 Macro F1**，優於 `Original FinBERT`（**0.8926 Accuracy**、**0.8867 Macro F1**）、`TF-IDF + Logistic Regression`（**0.7603 Accuracy**、**0.7096 Macro F1**）與 `Majority Baseline`（**0.5930 Accuracy**、**0.2482 Macro F1**）。
  - 微調將測試集總錯誤數由 **52 筆（10.74%）** 降至 **45 筆（9.30%）**，提升 `Negative F1`（`0.8889 -> 0.9120`）與 `Neutral F1`（`0.9111 -> 0.9310`），而 `Positive F1` 略降（`0.8601 -> 0.8561`）。中立句多判對 17 筆，正面句少判對 7 筆，負面句少判對 3 筆。
- **錯誤結構：** `neutral <-> positive` 混淆佔微調後 FinBERT 錯誤的 **75.6%（34/45）**。下方列出高信心誤判案例，未逐筆歸納所有錯誤的成因。
- **探索性市場分析（原始保存結果）：** 在 20 個交易日的歷史樣本中，原始動態 Logit 模型於 `QQQ` 的**樣本內準確率為 65%**（多數類別基準 55%，平均情緒係數 `p = 0.091`）。由於估計與評估使用同一批資料，此結果僅屬探索性樣本內觀察，尚不足以主張樣本外預測能力。

## 3. 研究流程

```mermaid
flowchart LR
    A["Financial PhraseBank<br/>(4,846 筆)"] --> B["資料盤點與去重<br/>(4,838 筆不重複)"]
    B --> C["分層切分<br/>80 / 10 / 10 (seed=42)"]
    C --> D["基準模型<br/>Majority & TF-IDF+LogReg"]
    C --> E["原始 FinBERT<br/>(ProsusAI/finbert)"]
    C --> F["微調 FinBERT<br/>(沿用原生標籤對應)"]
    D --> G["模型評估與錯誤分析<br/>(results/metrics/)"]
    E --> G
    F --> G
    F --> H["單次批次推論<br/>(財經新聞標題)"]
    H --> I["美東時間交易日對齊<br/>(16:00 ET 與休市日)"]
    I --> J["探索性動態 Logit<br/>(QQQ / SPY / DIA / IWM)"]
```

## 4. 資料集說明

- **來源：** Financial PhraseBank（`sentences_50agree`，Malo et al., 2014），可由本地 CSV（`data/archive/all_data.csv`）或 Hugging Face Hub（`takala/financial_phrasebank`）載入。
- **授權：** CC BY-NC-SA 3.0。完整資料集已透過 `.gitignore` 排除於版本控制之外。
- **資料盤點結果（`results/metrics/dataset_audit.json`）：**
  - 原始筆數：**4,846 筆**（`neutral`：2,879 / 59.41%；`positive`：1,363 / 28.13%；`negative`：604 / 12.46%）。
  - 缺失值：**0 筆**。
  - 重複文本：**8 筆重複列**（共 16 列屬於重複群組，其中 **2 句存在標籤衝突**）。
  - 去重規則：同一文本僅保留第一筆，標籤衝突時亦同。切分前先移除完全重複文本，分層切分為 **訓練 3,870 / 驗證 484 / 測試 484**，各切分間文本重疊為 **0**。
- **資料重疊揭露：** `ProsusAI/finbert` 原始模型已使用 Financial PhraseBank 進行過情緒分類微調（Araci, 2019），因此本測試集結果不可視為完全獨立的跨領域樣本外評估。

![資料集類別分布](results/figures/dataset_distribution.png)

## 5. 研究方法

- **原生標籤對應：** `ProsusAI/finbert` 官方 `config.json` 定義 `0: positive`、`1: negative`、`2: neutral`。本專案透過 `LabelMapping.from_model_config(model.config)` 動態讀取標籤對應，避免覆寫設定導致預訓練分類頭錯位或硬編碼索引錯誤。
- **基準模型：**
  - `Majority Baseline`：預測訓練集多數類別（`neutral`）。
  - `TF-IDF + Logistic Regression`：1–2 gram TF-IDF（`max_features=15,000`、`sublinear_tf=True`）搭配類別加權羅吉斯迴歸，依驗證集 Macro F1 挑選正則化參數（`best_C = 2.0`）。
- **FinBERT 微調：** 使用 `ProsusAI/finbert` 進行 3 個 epoch 微調（`lr=2e-5`、`weight_decay=0.01`、`warmup_ratio=0.1`、`batch_size=16`、`max_length=128`、動態填充），以驗證集 Macro F1 挑選最佳模型。
- **情緒分數定義：** 單次批次推論（`model.eval()`、`torch.inference_mode()`）同時輸出類別、信心度、各類機率與連續分數：
  $$S_i = P(\text{positive} \mid x_i) - P(\text{negative} \mid x_i) \in [-1, 1]$$
- **交易日時間對齊：** 具發布時間之新聞轉為美東時間（`America/New_York`），交易日 16:00 ET 前對應當日收盤報酬，16:00 ET 起、週末及美股休市日對應下一個交易日；僅有搜尋日期時保守對應至下一個交易日，且不再重複執行 `.shift(1)`。

## 6. 實驗結果

以下指標皆由 `scripts/run_experiments.py` 於相同測試集（`N = 484`、`seed = 42`）實際執行產出，儲存於 `results/metrics/model_comparison.csv`。

| 模型 | Accuracy | Macro F1 | Weighted F1 | Positive F1 | Negative F1 | Neutral F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority Baseline | 0.5930 | 0.2482 | 0.4415 | 0.0000 | 0.0000 | 0.7445 |
| TF-IDF + Logistic Regression | 0.7603 | 0.7096 | 0.7595 | 0.6716 | 0.6281 | 0.8290 |
| Original FinBERT (`ProsusAI/finbert`) | 0.8926 | 0.8867 | 0.8940 | 0.8601 | 0.8889 | 0.9111 |
| Fine-tuned FinBERT | 0.9070 | 0.8997 | 0.9075 | 0.8561 | 0.9120 | 0.9310 |

![模型表現比較](results/figures/model_comparison.png)

![各類別 F1 比較](results/figures/per_class_f1.png)

![混淆矩陣](results/figures/confusion_matrices.png)

## 7. 錯誤分析

混淆次數及兩個 FinBERT 模型各自信心最高的 15 筆誤判案例儲存於 `results/metrics/error_analysis.json`。

- **混淆變化：** 原始 FinBERT 有 `30` 筆 `neutral -> positive` 與 `11` 筆 `neutral -> negative` 誤判；微調後降至 `20` 筆與 `4` 筆，中立與負面類別的 F1 上升，但 `positive -> neutral` 由 `7` 筆增至 `14` 筆。
- **典型高信心錯誤類型：**
  1. **正負訊號混合：** 同時提及營業利益下滑與營收成長的財報句，標註為 `neutral`，模型以 >0.97 信心判為 `negative`。
  2. **客觀數量成長：** 產業原物料進口或需求量成長統計，標註為 `neutral`，模型以 0.98 信心判為 `positive`。
  3. **否定負面事件：** 聲明「不會將工作移出當地」的正面消息，微調模型以 0.96 信心判為 `neutral`。
  4. **標註邊界模糊：** `sentences_50agree` 本身包含標註者意見分歧的句子，標註歧義可能影響結果，但本次未取得個別標註者的投票紀錄。

## 8. 探索性市場分析

原始研究（`notebooks/04_analysis.ipynb`，原圖保留於 `notebooks/plots/`）以 20 個交易日資料建立樣本內動態 Logit 模型：

| ETF | 追蹤市場 | 樣本數 | 樣本內準確率 | 多數類別基準 | 平均情緒係數 | p-value |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| QQQ | Nasdaq-100 | 20 | 65% | 55% | 14.61 | 0.091 |
| SPY | S&P 500 | 20 | 65% | 60% | 14.62 | 0.107 |
| DIA | Dow Jones | 20 | 60% | 55% | 9.06 | 0.197 |
| IWM | Russell 2000 | 20 | 60% | 60% | 7.99 | 0.281 |

數字來自[原始 notebook](https://github.com/r13323038/News_Sentiment_Analysis/blob/64fdc12fbf68ca1750e9378f7858632f61650405/notebooks/04_analysis.ipynb)。因缺少原始新聞 CSV，本次未使用修正後的時間對齊方式重跑迴歸。重構後的 `finbert_analysis.market_analysis` 模組已修正雙重落後問題、統一對數報酬率計算並加入美東時間與休市日對齊，供未來擴充樣本時使用。

## 9. 研究限制

- **交易日與時點：** 預設休市日清單涵蓋 2024–2026 年，提前收盤日仍以美東 16:00 為界。盤中新聞發布時，當日收盤對收盤的報酬區間已經開始，因此同日結果僅描述關聯。

- **預訓練與測試資料重疊：** `ProsusAI/finbert` 已於 Financial PhraseBank 微調，無法主張完全獨立的樣本外泛化能力。
- **資料規模與類別不均：** 去重後僅 4,838 句，其中負面樣本佔 12.5%。
- **市場樣本過小與樣本內評估：** 20 個交易日不足以進行滾動樣本外驗證，四檔 ETF 的平均情緒係數均未達 5% 顯著水準，亦未做多重檢定校正。
- **新聞時間精確度：** Google News 搜尋日期不等同於文章精確發布時間。
- **未含交易回測：** 方向分類準確率未考量交易成本、滑價與風險調整報酬。

## 10. 快速開始

```bash
git clone https://github.com/r13323038/News_Sentiment_Analysis.git
cd News_Sentiment_Analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps

# 1. 執行單元測試（離線、無需 GPU）
pytest -v

# 2. 執行完整模型比較實驗（需下載 Financial PhraseBank 與 ProsusAI/finbert）
python scripts/run_experiments.py

# 3. 由實驗指標重新產生圖表
python scripts/generate_figures.py

# 4. 使用範例新聞執行單次批次推論
python scripts/predict.py \
  --input data/sample/sample_news_headlines.csv \
  --output data/output/sample_scored.csv \
  --model ProsusAI/finbert
```

## 11. 專案結構

```text
News_Sentiment_Analysis/
├── configs/experiment.yaml          # 實驗超參數與路徑設定
├── data/
│   ├── README.md                    # 資料來源與授權說明
│   └── sample/                      # 輕量範例新聞資料（僅供流程測試）
├── docs/methodology.md              # 研究方法與時間對齊規範
├── notebooks/                       # 研究 Notebooks（01–04）與原始圖表
├── results/
│   ├── metrics/                     # 實際產出之評估指標與錯誤分析
│   └── figures/                     # 程式產生之研究圖表
├── scripts/                         # 可獨立執行之 CLI 腳本
├── src/finbert_analysis/            # 可重複使用之核心 Python 模組
└── tests/                           # 單元測試（pytest）
```

## 12. 可重現性

- **執行環境：** Python 3.13.2、PyTorch 2.16.0（Apple Silicon MPS）、Transformers 5.27.1、scikit-learn 1.10.0。
- **隨機種子：** 統一固定 `seed = 42`。
- **硬體需求：** Apple Silicon MPS 上完成 3 epoch FinBERT 微調約需 13 分鐘；無 GPU 環境可加 `--skip-finetune` 執行基準與推論評估。

## 13. 參考文獻

1. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.
2. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT.
3. Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts*. JASIST, 65(4), 782–796.
4. ProsusAI/finbert Model Card: https://huggingface.co/ProsusAI/finbert
