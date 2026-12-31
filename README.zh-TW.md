# FinBERT 金融新聞情緒分析

於 Financial PhraseBank 進行 `ProsusAI/finbert` 情緒分類基準評估與微調、單次批次新聞推論，以及美股 ETF 每日漲跌方向探索性分析。

[English](README.md) · [繁體中文](README.zh-TW.md)

## 1. 專案概述

本專案實作模組化 Python 套件（`finbert_analysis`），涵蓋兩項核心工作：

1. **金融文本情緒分類：** 對 Financial PhraseBank（`sentences_50agree`）進行品質盤點與切分前去重、保留 `ProsusAI/finbert` 原生標籤對應、在相同分層切分測試集上比較傳統機器學習與 Transformer 模型，並依人工標註一致性等級剖析測試集誤差來源。
2. **新聞推論與探索性市場分析：** 將財經新聞標題轉換為連續情緒分數，依美東時間（`America/New_York`）與美股休市日對齊交易日，並以動態羅吉斯迴歸針對美股 ETF（`QQQ`、`SPY`、`DIA`、`IWM`）每日報酬方向進行探索性建模。

## 2. 核心結果

- **情緒分類基準比較（`Financial PhraseBank`，`sentences_50agree`，`N_test = 484`，`seed = 42`）：**
  - `Fine-tuned FinBERT` 達到 **0.9070 Accuracy** 與 **0.8997 Macro F1**；對照組中，`Original FinBERT` 為 **0.8926 Accuracy / 0.8867 Macro F1**，`TF-IDF + Logistic Regression` 為 **0.7603 Accuracy / 0.7096 Macro F1**，`Majority Baseline` 為 **0.5930 Accuracy / 0.2482 Macro F1**。
  - 微調將測試集誤判數由 **52 筆（10.74%）** 降至 **45 筆（9.30%）**：`neutral` 正確分類增加 17 筆（`246 -> 263`），`positive` 與 `negative` 正確分類分別減少 7 筆（`126 -> 119`）與 3 筆（`60 -> 57`），使 `Neutral F1`（`0.9111 -> 0.9310`）與 `Negative F1`（`0.8889 -> 0.9120`）上升，`Positive F1` 由 `0.8601` 變為 `0.8561`。
- **誤差結構與標註一致性分層：**
  - `Fine-tuned FinBERT` 有 **75.6%（34/45）** 的錯誤發生於 `neutral` 與 `positive` 之間（`20` 筆 `neutral -> positive`、`14` 筆 `positive -> neutral`）。
  - 模型準確率隨人工標註一致性等級單調遞減：`Fine-tuned FinBERT` 於 **100% 標註一致**子集達 **98.13% 準確率（214 句僅錯 4 句）**，於 **50–65% 標註一致**子集則為 **68.92% 準確率（74 句錯 23 句）**——全測試集 **51.1%** 的錯誤集中於僅佔樣本 **15.3%** 的最低一致性區間。
- **探索性市場方向分析（`notebooks/04_analysis.ipynb`，20 個交易日）：**
  - 在既有 2025 年 11–12 月紀錄（`N = 20` 個交易日）中，動態 Logit 模型於 `QQQ` 的**樣本內準確率為 65%**（多數類別基準為 **55%**，平均情緒係數 `14.61`，`p = 0.091`）。由於參數估計與分類評估使用同一批 20 筆觀測值，此結果屬於樣本內描述性擬合。

## 3. 系統架構與工作流程

```mermaid
flowchart TB
    subgraph W1["1. 情緒分類基準實驗 (scripts/run_experiments.py)"]
        A["Financial PhraseBank<br/>(原始 4,846 筆 -> 去重後 4,838 筆)"] --> B["分層切分 80/10/10<br/>(3,870 / 484 / 484, seed=42)"]
        B --> C["基準模型<br/>Majority & TF-IDF + LogReg"]
        B --> D["原始 FinBERT<br/>(ProsusAI/finbert)"]
        B --> E["微調 FinBERT<br/>(3 epochs, 原生標籤對應)"]
        C --> F["評估指標、一致性分層分析與圖表<br/>(results/metrics/ & results/figures/)"]
        D --> F
        E --> F
    end

    subgraph W2["2. 新聞推論與市場分析管線 (scripts/predict.py, notebooks/01-04)"]
        G["新聞標題 CSV"] --> H["單次批次推論<br/>(類別、機率、情緒分數)"]
        H --> I["美股交易日對齊<br/>(16:00 ET 切點與休市日曆)"]
        I --> J["每日情緒特徵彙整與<br/>探索性動態 Logit"]
    end
```

## 4. 資料集

- **來源：** Financial PhraseBank v1.0（`sentences_50agree`，Malo et al., 2014）。若本機存在 `data/archive/all_data.csv` 則直接讀取，否則自動自 Hugging Face Hub 下載官方壓縮檔 `takala/financial_phrasebank`（`FinancialPhraseBank-v1.0.zip`）。
- **授權：** CC BY-NC-SA 3.0。原始語料檔案已透過 `.gitignore` 排除於版本控制之外。
- **資料盤點數據（`results/metrics/dataset_audit.json`）：**
  - 原始筆數：**4,846 筆**（`neutral`：2,879 / 59.41%；`positive`：1,363 / 28.13%；`negative`：604 / 12.46%）。
  - 缺失值：**0 筆**。
  - 重複句子：**8 組重複句子**（共 16 列），其中 **2 句在原始檔案中同時出現 `neutral` 與 `positive` 兩種標籤**。
  - 去重與切分：切分前以 `drop_duplicates(subset=["text"], keep="first")` 移除重複文本，再依 `seed = 42` 進行 80/10/10 分層切分，得到 **訓練集 3,870 筆 / 驗證集 484 筆 / 測試集 484 筆**，三個切分間完全重疊句數為 **0**。
- **語料庫內預訓練說明：** `ProsusAI/finbert` 由 Araci (2019) 於 Financial PhraseBank 微調而成，且原始訓練／測試切分索引並未公開；因此本資料集上的測試指標反映**同語料庫內（in-corpus）表現**，而非跨領域外部泛化能力。

![資料集類別分布](results/figures/dataset_distribution.png)

## 5. 研究方法

- **原生標籤對應：** `ProsusAI/finbert` 的 `config.json` 定義 `0: positive`、`1: negative`、`2: neutral`。程式以 `LabelMapping.from_model_config(model.config)` 動態取得類別索引，不硬編碼欄位順序，亦不在載入預訓練權重後覆寫 `model.config`。
- **比較模型：**
  - `Majority Baseline`：固定預測訓練集多數類別（`neutral`）。
  - `TF-IDF + Logistic Regression`：1–2 gram TF-IDF（`max_features=15,000`、`min_df=2`、`sublinear_tf=True`）搭配 `class_weight="balanced"` 之羅吉斯迴歸，於 `{0.25, 1.0, 2.0, 4.0}` 中以驗證集 Macro F1 選出最佳正則化參數（`best_C = 2.0`，驗證集 Macro F1 `0.7183`）。
  - `Original FinBERT`：直接以 `ProsusAI/finbert` 預訓練權重進行推論評估。
  - `Fine-tuned FinBERT`：以 `ProsusAI/finbert` 微調 3 個 epoch（`lr = 2e-5`、`weight_decay = 0.01`、前 10% 步數線性 warmup、`train_batch_size = 16`、`max_length = 128`、`DataCollatorWithPadding` 動態填充）。第 1 個 epoch 之驗證集 Macro F1 最高（`0.8695`、`eval_loss = 0.3176`；第 2、3 個 epoch 分別為 `0.8456` 與 `0.8670`，見 `results/metrics/training_history.json`），因此由 `load_best_model_at_end=True` 選用第 1 個 epoch 結束時之權重進行測試集評估。
- **連續情緒分數：** `SentimentPredictor` 於 `model.eval()` 與 `torch.inference_mode()` 下單次前向傳播產出各類機率，驗證機率總和為 `1.0` 後計算：
  $$S_i = P(\text{positive} \mid x_i) - P(\text{negative} \mid x_i) \in [-1, 1]$$
- **交易日對齊（`finbert_analysis.market_analysis`）：** 發布時間統一轉換為 `America/New_York`（無時區標記之時間視為美東時間），並對照 2024–2026 年 NYSE/NASDAQ 休市日曆以 `16:00 ET` 收盤為切點：交易日 `16:00 ET` 前歸入當日，`16:00 ET` 起、週末與休市日歸入下一個交易日；僅含搜尋日期（`search_date`）之紀錄則直接對應至下一個交易日，不再額外執行 `.shift(1)`。

## 6. 實驗結果

以下數據由 `scripts/run_experiments.py` 於測試集（`N = 484`、`seed = 42`）產出，完整檔案見 `results/metrics/model_comparison.csv`。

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

混淆次數、標註一致性分層統計與各模型信心最高的前 15 筆誤判句子均儲存於 `results/metrics/error_analysis.json`。

### 7.1 混淆對分布變化

- `Original FinBERT`（共 `52` 筆誤判）：`neutral -> positive`（`30`）、`neutral -> negative`（`11`）、`positive -> neutral`（`7`）、`positive -> negative`（`3`）、`negative -> positive`（`1`）。
- `Fine-tuned FinBERT`（共 `45` 筆誤判）：`neutral -> positive`（`20`）、`positive -> neutral`（`14`）、`neutral -> negative`（`4`）、`positive -> negative`（`3`）、`negative -> positive`（`3`）、`negative -> neutral`（`1`）。
- 以少數類別 `negative`（`N = 61`）為例，被誤判為 `negative` 的句數由 `14` 筆（`11` 筆中立、`3` 筆正面）降至 `7` 筆（`4` 筆中立、`3` 筆正面），使 Precision 由 `0.8108` 升至 `0.8906`，Recall 則由 `0.9836`（`60/61`）變為 `0.9344`（`57/61`）。

### 7.2 依人工標註一致性等級分層之測試準確率

將 484 筆測試句對照 Financial PhraseBank 官方四個標註一致性子集（`Sentences_AllAgree`、`75Agree`、`66Agree`、`50Agree`），可見模型誤判高度集中於低標註一致性區間：

| 標註一致性區間 | 測試句數 (`N`) | Original FinBERT 準確率（誤判數） | Fine-tuned FinBERT 準確率（誤判數） |
| --- | ---: | ---: | ---: |
| 100%（`Sentences_AllAgree`） | 214 | 0.9766 (5) | 0.9813 (4) |
| 75–99% | 117 | 0.9231 (9) | 0.9573 (5) |
| 66–74% | 79 | 0.8354 (13) | 0.8354 (13) |
| 50–65% | 74 | 0.6622 (25) | 0.6892 (23) |
| **合計（`sentences_50agree`）** | **484** | **0.8926 (52)** | **0.9070 (45)** |

### 7.3 高信心誤判實例（`Fine-tuned FinBERT`）

| 測試集索引 | 一致性區間 | 真實標籤 | 預測標籤 | 預測信心 | 文本內容特徵 |
| ---: | --- | --- | --- | ---: | --- |
| 398 | 66–74% | `positive` | `neutral` | 0.9841 | 敘述報紙讀者人數達 38.5 萬與大赫爾辛基地區逾 40% 觸及率，無直接財務損益字眼。 |
| 389 | 50–65% | `neutral` | `positive` | 0.9776 | 敘述芬蘭原木進口量達 2,000 萬立方公尺，較前一年增加 15%。 |
| 244 | 50–65% | `neutral` | `negative` | 0.9764 | 同一句中同時陳述 12 個月營業利益下滑與淨營收成長。 |
| 248 | 50–65% | `positive` | `neutral` | 0.9627 | 以否定句陳述正面結果（*"Jobs will not be transferred from Finland, however."*）。 |

## 8. 探索性市場方向分析

`notebooks/04_analysis.ipynb`（圖表保存於 `notebooks/plots/`）以 2025 年 11–12 月共 20 個交易日資料，對四檔美股 ETF 估計樣本內動態羅吉斯迴歸：

$$\log\frac{P(Y_t = 1)}{1 - P(Y_t = 1)} = \alpha + \beta_1 \text{AvgSentiment}_{t-1} + \beta_2 \text{StdSentiment}_{t-1} + \gamma r_{t-1}$$

其中 $Y_t = \mathbb{I}(r_t > 0)$ 為當日收盤對收盤對數報酬方向，$r_{t-1}$ 為前一日對數報酬率（百分比單位）：

| ETF | 追蹤指數 | 觀測日數 | 樣本內準確率 | 多數類別基準 | 平均情緒係數 | p-value |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| QQQ | Nasdaq-100 | 20 | 65% | 55% | 14.61 | 0.091 |
| SPY | S&P 500 | 20 | 65% | 60% | 14.62 | 0.107 |
| DIA | Dow Jones | 20 | 60% | 55% | 9.06 | 0.197 |
| IWM | Russell 2000 | 20 | 60% | 60% | 7.99 | 0.281 |

原始 Notebook 先將新聞日期映射至下一個平日，合併前再額外執行一次 `.shift(1)`。重構後的 `finbert_analysis.market_analysis` 已移除重複移位、統一對數報酬計算，並改以明確的 `America/New_York` 收盤時間與休市日曆對齊。

## 9. 研究範圍與限制

- **同語料庫評估：** `ProsusAI/finbert` 原始權重已於 Financial PhraseBank 微調，本專案分類指標不代表外部未知語料之零樣本泛化表現。
- **類別不均與單次切分：** 去重後 4,838 句中 `negative` 僅佔 12.5%，且評估基於單一固定分層切分（`seed = 42`）。
- **市場樣本數與樣本內擬合：** ETF 迴歸以 20 筆觀測值估計 4 個參數（含截距項），無樣本外保留集；四檔 ETF 之平均情緒係數 p-value 均大於 `0.05`，且未做多重檢定校正。
- **當期交易時段與跨期預測切點：** 以 `16:00 ET` 切分會將 `(t-1 16:00 ET, t 16:00 ET)` 歸入交易日 $t$，其中涵蓋當日正規交易時段（`09:30–16:00 ET`）。若直接與當日收盤對收盤報酬 $r_t$ 對齊，衡量的屬於當期收盤區間關聯；若要嚴格以 $t-1$ 收盤前可得資訊預測 $r_t$，則須將 `16:00 ET` 彙整序列再落後一個交易日。內建休市日曆涵蓋 2024–2026 年，提前收盤日仍以 `16:00 ET` 為界。
- **搜尋日期與實際發布時點：** 當新聞來源缺少精確時間戳記時，Google News 搜尋日期不等同於文章實際發布時間。
- **未含交易策略回測：** 分類準確率未納入交易成本、買賣價差與風險調整後報酬。

## 10. 快速開始

```bash
git clone https://github.com/r13323038/News_Sentiment_Analysis.git
cd News_Sentiment_Analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 1. 執行單元測試（離線執行，無需 GPU）
pytest -v

# 2. 執行基準比較與 FinBERT 微調（自動下載 Financial PhraseBank 與 ProsusAI/finbert）
python scripts/run_experiments.py

# 3. 由已儲存之 JSON 指標重新產生圖表
python scripts/generate_figures.py

# 4. 對範例新聞執行單次批次推論
python scripts/predict.py \
  --input data/sample/sample_news_headlines.csv \
  --output data/output/sample_scored.csv \
  --model ProsusAI/finbert
```

若於無 GPU 環境執行，可於 `scripts/run_experiments.py` 加上 `--skip-finetune`，僅評估基準模型與原始 `ProsusAI/finbert`。

## 11. 檔案結構

```text
News_Sentiment_Analysis/
├── configs/experiment.yaml          # 隨機種子、切分比例與訓練超參數
├── data/
│   ├── README.md                    # 資料來源與授權說明
│   └── sample/                      # 6 筆合成範例新聞（供推論流程驗證）
├── docs/methodology.md              # 標籤對應與交易日時間對齊規格
├── notebooks/                       # 研究 Notebooks（01–04）與既有市場分析圖表
├── results/
│   ├── metrics/                     # JSON/CSV 評估指標與錯誤分析紀錄
│   └── figures/                     # 由實測數據產生之研究圖表
├── scripts/                         # CLI 執行腳本（run_experiments, predict, generate_figures）
├── src/finbert_analysis/            # 核心 Python 套件
└── tests/                           # 單元測試（pytest）
```

## 12. 可重現性

- **固定隨機種子：** Python、NumPy、PyTorch、分層切分與 Hugging Face `Trainer` 均固定 `seed = 42`。
- **實測環境：** macOS Apple Silicon（`mps`）、Python 3.13.2、PyTorch 2.16.0、Transformers 5.27.1、scikit-learn 1.10.0、statsmodels 0.15.0（完整 3-epoch 微調與評估耗時約 13 分鐘）。

## 13. 參考文獻

1. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.
2. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT.
3. Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts*. JASIST, 65(4), 782–796.
4. ProsusAI/finbert Model Card: https://huggingface.co/ProsusAI/finbert
