# Classification methods

## Corpus and split

The benchmark uses the [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) archive, file `Sentences_50Agree.txt`. The [data audit](../results/metrics/dataset_audit.json) records 2,879 neutral, 1,363 positive and 604 negative observations. Eight sentences occurred twice. Two pairs had conflicting positive and neutral labels. We kept the first occurrence of each cleaned sentence in file order, including those two pairs.

We stratified by class twice with seed 42, reserving 20% of sentences and dividing that portion equally between validation and test. The training, validation and test sets contain 3,870, 484 and 484 sentences respectively, with no identical cleaned text shared across splits. This check applies only to our split. [ProsusAI](https://github.com/ProsusAI/finBERT#datasets) used Reuters TRC2 for language model training and Financial PhraseBank for sentiment fine-tuning. The comparison therefore evaluates further fine-tuning within the same corpus.

## Model selection

- The majority classifier predicts neutral for every sentence.
- Logistic Regression uses balanced class weights and TF-IDF unigrams and bigrams with `min_df=2`, `max_features=15000` and sublinear term frequency. Among C values of 0.25, 1, 2 and 4, C = 2 gave the highest validation Macro F1 (0.7183).
- The original FinBERT classifier uses the released weights without updates. Additional training starts from the same weights with a learning rate of 0.00002, weight decay of 0.01, a warmup ratio of 0.1, batches of 16 and dynamic padding up to 128 tokens.
- Validation Macro F1 was 0.8695, 0.8456 and 0.8670 in epochs 1, 2 and 3. The trainer restored the first checkpoint for test evaluation.

[Configuration](../configs/experiment.yaml) · [Training history](../results/metrics/training_history.json) · [Model comparison](../results/metrics/model_comparison.json)

## Error analysis

We paired predictions in test order and compared both with the same reference label. The four outcomes are mutually exclusive. Two incorrect predictions count as `both_wrong` even if the models predicted different classes.

| Original prediction | After fine-tuning, correct | After fine-tuning, incorrect |
| --- | ---: | ---: |
| Correct | 418 | 14 |
| Incorrect | 21 | 31 |

For each cleaned sentence and reference label, [the grouping function](../src/finbert_analysis/data.py) checks the archive files in this order: `AllAgree`, `75Agree`, `66Agree`, `50Agree`. The first match wins. For example, the 75Agree row excludes all pairs already in AllAgree. The groups use file membership because the archive does not supply individual vote counts. A local two-column CSV alone does not identify these groups.

[Error analysis](../results/metrics/error_analysis.json) includes directional confusion counts, group counts and the 15 highest-confidence errors for each FinBERT model. Confidence is the maximum softmax probability. For instance, test row 389 reports a 15% increase in roundwood imports. Its reference label is neutral and the fine-tuned model predicted positive with probability 0.9776.

## Headline inference

The [predictor](../src/finbert_analysis/inference.py) reads the class indices from the checkpoint configuration. The released model maps 0 to positive, 1 to negative and 2 to neutral. Each batch requires one forward pass. The sentiment score is the positive probability minus the negative probability and ranges from −1 to 1.

The [ETF study](market-analysis.md) used a separate collection of news headlines.
