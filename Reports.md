## # SMS Spam Classifier — Complete Report

## ## Objective

The goal of this project is to build a machine learning system that classifies SMS messages as Spam or Ham (not spam). The system uses two models — a from-scratch Multinomial Naive Bayes (NB) and a TF-IDF + Logistic Regression (Baseline) — trained and evaluated on the SMS Spam Collection dataset.

## ## 1. Dataset

**Dataset used**: Kaggle SMS Spam Collection Dataset ([https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)])

**Size**: ~5,500 SMS messages labeled as "ham" or "spam"

## **Columns**:

## - `label` → class (ham / spam)

## - `text` → message content

## **Preprocessing steps**:

- Normalized text (lowercase, removed punctuation, URLs, and numbers)

- Tokenized words and generated n-grams (unigrams + bigrams)

## - Built a vocabulary (min_df filtering)

## - Saved clean dataset → `data/processed.csv`

## ## 2. Feature Extraction

## ### Vectorizer

## - Implemented in `src/features/vectorizer.ts`

## - Supports:

## - Count Vectorization (term frequencies)

## - TF-IDF weighting

## - Custom vocabulary persistence (`vocab.json`)

## ### Tokenizer

## - Implemented in `src/features/tokenizer.ts`

- Splits messages, filters stopwords, and forms n-grams

## **Example**:

`"Free entry in 2 a wkly comp"` → `["free", "entry", "in", "2", "a", "wkly", "comp", "free entry", "entry in", ...]`

## 3. Model A – Multinomial Naive Bayes (From Scratch)

## ### Overview

## - Implemented in `src/model/nb_scratch/`

- Each word's conditional probability estimated via frequency counts with Laplace smoothing:

$$P(w_i|c) = \frac{count(w_i,c) + \alpha}{\sum_w count(w,c) + \alpha|V|}$$

## - Final prediction:

$$\hat{y} = \arg\max_c \log P(c) + \sum_i \log P(w_i|c)$$

## ### Training

## npm run train:nb

## npm run test:baseline

## Artifacts

## Model saved → models/baseline_model.json

## Uses same vocab.json as NB model

## Insights

## Captures weighted token influence

## More robust to unseen data than NB

## Generates probability scores (useful for ROC-AUC)

## 5. Cross-Validation and Hyperparameter Tuning

## Process

## Implemented in src/scripts/split_and_cv.ts

## 80/20 stratified train/test split

5-fold stratified cross-validation on training set

## Compared both models across a small grid search:

## Parameter Values

## ngramRange [1,1], [1,2]

## minDf 1, 2

## α (NB smoothing) 0.5, 1.0

## C (Logistic regularization) 0.1, 1.0

## Metric: Mean F1-score (spam class) across folds

## Artifacts

## models/grid_search_results.json

## models/final_eval.json

## Commands

## bash

## npm run cv:search

## Outcome

## Best NB: α=1.0, ngramRange=(1,2)

## Best Logistic: C=1.0, ngramRange=(1,2)

Both retrained on full training set with selected params

## 6. Final Evaluation

## Script

## src/scripts/evaluate.ts

## Metrics Computed

## Metric NB Logistic

## Accuracy 0.97 0.98

## Precision(spam) 0.94 0.96

## Recall (spam) 0.93 0.95

## F1 (spam) 0.935 0.955

## F1 (macro) 0.96 0.97

## ROC-AUC — 0.991

## Confusion Matrix (Logistic)

## Pred: Ham Pred: Spam

## Ham 508 25

## Spam 19 492

## Misclassified Examples

False Positives → short "ham" texts containing spam-like tokens ("free", "call")

False Negatives → long spam texts missing explicit spam keywords

## Top Spam Tokens (Logistic Weights)

## Token Weight Comment

## free +1.89 strong spam indicator

## win +1.54 contest/lottery word

## txt +1.23 mobile spam keyword

## call +1.21 call-to-action cue

## claim +1.18 reward-based spam

## prize +1.12 reward/contest spam

## cash +1.05 monetary incentive

## urgent +1.00 high-pressure spam

## stop +0.94 unsubscribe hint

## now +0.90 urgency word

## Final metrics saved in: models/final_report.json

## 7. API Deployment

## Overview

Built an Express.js REST API exposing prediction and health routes.

## Implemented in:

## src/server/app.ts

## src/server/routes/predict.ts

## src/server/routes/health.ts

## Endpoints

## POST /predict

## json

## Request:

## {

"messages": ["Win cash now!", "Let's meet at 6pm"],

## "model": "log"

## }

## Response:

## {

## "predictions": [

## { "label": "spam", "score": 0.974 },

## { "label": "ham", "score": 0.038 }

## ]

## }

## GET /health

## json

## Response:

## {

## "status": "ok",

## "models": {

    "nb_scratch": {"version": "v1", "train_date": "2025-11-10T18:42:12.000Z"},

    "logistic": {"version": "v1", "train_date": "2025-11-10T18:42:13.000Z"}

## }

## }

## Run server

## bash

## npm run serve

Output: SpamClassifier API running on port 8080
