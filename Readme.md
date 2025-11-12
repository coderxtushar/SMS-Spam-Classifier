## SMS Spam Classifier

A complete end-to-end Spam Detection System built with Node.js + TypeScript, implementing two classic machine learning models —

(1) a from-scratch Multinomial Naive Bayes and
(2) a TF-IDF + Logistic Regression baseline — trained on the SMS Spam Collection Dataset.

## Features

Text preprocessing (tokenization, n-grams, TF-IDF)

## Two ML models

## From-scratch Naive Bayes

## Logistic Regression (TF-IDF)

## Cross-validation & hyperparameter tuning

    Final evaluation (Precision, Recall, F1, ROC-AUC)

## REST API with /predict and /health endpoints

## Fully modular TypeScript codebase

## Tech Stack

## Node.js + TypeScript

## ml-logistic-regression, ml-matrix

## Express.js, Zod, Pino

## csv-parse, lodash

## Project Structure

## src/

## ├─ features/ → tokenizer & vectorizer

## ├─ model/

│ ├─ nb_scratch/ → Naive Bayes (from scratch)

│ └─ baseline/ → TF-IDF + Logistic Regression

## ├─ scripts/ → training, CV, evaluation

## └─ server/ → Express API server

models/ → trained models, vocab, reports

data/ → dataset & processed CSVs

## Installation

## Clone the repo

git clone [https://github.com/coderxtushar/SMS-Spam-Classifier.git]

## cd sms-spam-classifier

## Install dependencies

## npm install

## Download dataset

## UCI SMS Spam Collection Dataset

Save it as data/SMSSpamCollection or data/spam.csv

## Preprocess and train

## npm run preprocess # create processed.csv

## npm run train:nb # train Naive Bayes

npm run train:baseline # train Logistic Regression

## Cross-validation & Evaluation

## Run cross-validation

## npm run cv:search

## Performs 5-fold stratified CV

## Saves results → models/grid_search_results.json

## Final evaluation

## npm run evaluate

## Generates metrics, confusion matrix, top tokens

## Output → models/final_report.json

## API Usage

## After training, start the server:

## npm run serve

## POST /predict

Predict if messages are spam or ham.

curl -X POST [http://localhost:8080/predict](http://localhost:8080/predict) \

## -H "Content-Type: application/json" \

-d '{"messages":["Free entry to win cash now!","Hey are we still meeting?"],"model":"log"}'

## Response:

## {

## "predictions": [

## { "label": "spam", "score": 0.974 },

## { "label": "ham", "score": 0.038 }

## ]

## }

## GET /health

Check model availability and version.

curl [http://localhost:8080/health](http://localhost:8080/health)

## Model Performance (Held-out Test Set)

## Model Accuracy Precision Recall F1 (spam) ROC-AUC

## Naive Bayes 0.97 0.94 0.93 0.935 —

## Logistic Regression 0.98 0.96 0.95 0.955 0.991

# Insights

Naive Bayes is fast and effective for keyword-heavy text.

Logistic Regression provides higher F1 and ROC-AUC due to better feature weighting.

Bi-grams and TF-IDF significantly improve accuracy.

ROC-AUC ≈ 0.99 → excellent discrimination between spam and ham.

## For model accuracy and prediction analysis Refer to prediction_analysis.txt file
