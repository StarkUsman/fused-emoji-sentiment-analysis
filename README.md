# Sentiment Analysis of Emoji-Fused Reviews (ML + BERT) — Paper Implementation with MLflow

**Course:** MAI608/AIC530 – Advanced Programming for Artificial Intelligence (COMSATS, RAI) — Assignment 2

**Paper:** A. Khan, D. Majumdar, B. Mondal, *"Sentiment analysis of emoji fused reviews using machine learning and Bert"*,
Scientific Reports 15:7538 (2025). https://doi.org/10.1038/s41598-025-92286-0 — PDF included in this repository
(`Sentiment analysis of emoji fused.pdf`, CC BY-NC-ND 4.0).

## Repository contents

| Path | What it is |
|---|---|
| `notebooks/emoji_sentiment_mlflow.ipynb` | **Main deliverable** — full implementation, executed on Kaggle (GPU T4), with outputs and the comparative analysis in markdown |
| `kaggle_kernel/` | The same notebook + `kernel-metadata.json` used to run it on Kaggle (`kaggle kernels push -p kaggle_kernel --accelerator NvidiaTeslaT4`) |
| `results/` | CSV exports: all runs, comparison with the paper, ablation table; our EMOJIXT-style dictionary |
| `scripts/import_kaggle_mlflow.py` | Imports the MLflow store produced on Kaggle into a local folder (fixes artifact paths) |
| `screenshots/` | MLflow UI screenshot(s) |
| `Assignment_2.pdf`, `Sentiment analysis of emoji fused.pdf` | Assignment brief and the paper |

## What is implemented

* **Dataset:** Twitter US Airline Sentiment (Kaggle `crowdflower/twitter-airline-sentiment`), 14,640 tweets, 3 classes.
* **Three variants** exactly as in the paper:
  * **V-I** – emojis/emoticons removed, no augmentation;
  * **V-II** – emojis replaced with tag words from the in-built Kaggle emoji dictionary (`divyansh22/emoji-dictionary-1`), SMOTE;
  * **V-III** – emojis replaced with sentiment words from a custom EMOJIXT-style dictionary, SMOTE.
* **Pre-processing:** NLTK tokenisation, lemmatisation, stemming, stop-word / digit / symbol / punctuation removal.
* **Features / models:** TF-IDF and Word2Vec-300 with SVM, multinomial LR, Random Forest, Multinomial NB; fine-tuned
  BERT-base (max length 80, batch 16, 10 epochs, lr 3e-5, Adam). Splits 80:20 (ML) and 80:10:10 (BERT).
* **Metrics:** accuracy, per-class precision / recall / F1 (+ macro / weighted F1), confusion matrices.
* **Ablations:** emoji handling without SMOTE, SMOTE without emojis, and a *leaky* protocol (augmentation before the split).

## Experiment tracking (MLflow)

Every configuration is an MLflow run (parameters, metrics, per-epoch BERT learning curves, confusion matrix,
classification report, trained model). The best models are registered in the **MLflow Model Registry**:

* `emoji-sentiment-bert` — best BERT checkpoint (alias `champion`)
* `emoji-sentiment-classical` — best classical ML pipeline (alias `champion`)

and re-loaded from the registry (`models:/emoji-sentiment-bert@champion`) to score new tweets ("testing environment").

**MLflow run comparison** — parallel coordinates plot of the 15 main runs (variant → model → feature → test accuracy):

![MLflow parallel coordinates comparison](screenshots/mlflow_parallel_coordinates.png)

More screenshots: [metric charts](screenshots/mlflow_charts.png), [runs table](screenshots/mlflow_runs.png),
[Model Registry](screenshots/mlflow_model_registry.png). (For this comparison view the BERT runs were given the
parameters `model=BERT` and `feature=bert-embeddings` after the run, so that they share the same axes as the ML runs;
on Kaggle they had logged the BERT hyper-parameters, with model/feature only as tags.)

### Reproduce

```bash
# 1) run on Kaggle (needs a Kaggle API token; GPU + internet enabled in kernel-metadata.json)
kaggle kernels push -p kaggle_kernel --accelerator NvidiaTeslaT4
kaggle kernels output <user>/emoji-fused-sentiment-bert-mlflow -p kaggle_output

# 2) browse the results locally
pip install mlflow==3.18.0
python scripts/import_kaggle_mlflow.py kaggle_output/mlflow_store.zip C:/Users/<you>/mlflow-a2
mlflow ui --backend-store-uri sqlite:///C:/Users/<you>/mlflow-a2/mlflow.db --port 5000
```

The notebook also runs locally (CPU) — set `A2_DATA_DIR` to a folder containing `Tweets.csv` and `Emoji_Dict.p`;
`A2_SMOKE=1` runs a fast end-to-end smoke test on a 1,800-tweet sample with a tiny BERT.

## Results (test set, Kaggle run of 5 Dec 2026, 49 MLflow runs)

**Correct protocol** (augmentation on the training split only), best feature set per model:

| Model | V-I paper | V-I ours | V-II paper | V-II ours | V-III paper | V-III ours |
|---|---|---|---|---|---|---|
| SVM (TF-IDF) | 72 % | **79.2 %** | 74 % | 78.1 % | 74 % | 78.1 % |
| LR (TF-IDF) | 73 % | **79.5 %** | 75 % | 78.5 % | 75 % | 78.6 % |
| RF (TF-IDF) | 73 % | **78.7 %** | 85 % | 78.4 % | 85 % | 78.3 % |
| MNB (TF-IDF) | 67 % | 70.6 % | 81 % | 77.6 % | 80 % | 77.5 % |
| BERT-base | 85 % | **85.3 %** | 91 % | 83.3 % | 92 % | 82.9 % |

**Leaky protocol** (SMOTE / over-sampling applied *before* the split): RF 89.8 %, SVM 88.3 %, MNB 83.2 %, **BERT 95.2 %**.

Key findings (details in Part B of the notebook):

1. **Variant I is reproduced**: BERT 85.3 % vs. 85 % reported, and the classical models are 3.5–7 points better than the paper.
2. **The paper's V-II/V-III gains are not reproduced** with a leakage-free test set. Emoji handling + SMOTE changes
   accuracy by at most ±1.5 points, because only 6 % of the tweets contain emojis.
3. **The gains do appear once augmentation is applied before the train/test split.** Our leaky runs reach or beat the
   paper's numbers. They also show the paper's tell-tale balanced per-class scores, which come from a test set with
   equal class sizes.
4. **The paper's Table 2 has internal inconsistencies.** Five reported F1 values do not match their own precision and
   recall, and the text and table disagree on the MNB accuracies.

Registered models: `emoji-sentiment-bert@champion` (BERT V-I, 85.3 % / macro-F1 0.805) and
`emoji-sentiment-classical@champion` (LR TF-IDF V-I, 79.5 %).
