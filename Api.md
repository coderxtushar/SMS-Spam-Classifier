## API Documentation — SMS Spam Classifier

## Overview

This REST API provides programmatic access to the trained Spam Detection Models.

It allows clients to send text messages and receive predictions (spam or ham) using either the Logistic Regression (TF-IDF) or Naive Bayes (from scratch) models.

## 🔌 Base URL

## When running locally:

[http://localhost:8080](http://localhost:8080)

## 📬 Endpoints

## 1. POST /predict

## Description

Classifies one or more messages as Spam or Ham.

## Request Format

## Method: POST

## URL: /predict

## Content-Type: application/json

## JSON Body

## {

## "model": "log",

## "messages": [

## "Win a FREE vacation to Bahamas now!",

## "Hey, how was your day?"

## ]

## }

## Parameters

## Field Type Description

model string Which model to use: "log" for Logistic Regression, "nb" for Naive Bayes

messages string[] Array of SMS messages to classify

## Example Request

curl -X POST [http://localhost:8080/predict](http://localhost:8080/predict) \

## -H "Content-Type: application/json" \

## -d '{

## "model": "log",

## "messages": [

      "Congratulations! You have won a $1000 Walmart gift card!",

## "Let’s catch up tomorrow evening."

## ]

## }'

## Example Response

## {

## "predictions": [

## { "label": "spam", "score": 0.9328 },

## { "label": "ham", "score": 0.0287 }

## ]

## }

## Error Responses

## HTTP Code Description Example

400 Invalid request body { "error": "Invalid input. 'messages' must be a non-empty array." }

500 Server error { "error": "Model failed to load or predict." }

## 2. GET /health

## Description

Returns server and model status information.

## Example Request

curl [http://localhost:8080/health](http://localhost:8080/health)

## Example Response

## {

## "status": "ok",

## "models": {

## "nb_scratch": {

## "version": "v1",

## "train_date": "2025-11-10T18:42:12.000Z"

## },

## "logistic": {

## "version": "v1",

## "train_date": "2025-11-10T18:42:13.000Z"

## }

## }

## }
