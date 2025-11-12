import fs from 'fs/promises';
import path from 'path';
import { Matrix } from 'ml-matrix';
import { FastLogisticRegression } from './fast_logreg';

export interface BaselineModelData {
  weights: number[][];
  intercept: number[];
  vocabSize: number;
  labelIndex: Record<string, number>;
  opts: {
    learningRate: number;
    iterations: number;
    lambda: number;
  };
}

/** Train logistic regression on TF-IDF vectors using fast SGD trainer */
export async function trainBaseline(
  X: number[][],
  yLabels: string[],
  opts = { learningRate: 0.1, iterations: 500, lambda: 0.01 }
): Promise<BaselineModelData> {
  // map string labels to numeric 0/1
  const uniqueLabels = Array.from(new Set(yLabels));
  const labelIndex: Record<string, number> = {};
  uniqueLabels.forEach((l, i) => (labelIndex[l] = i));

  const yNum = yLabels.map((l) => labelIndex[l]);

  console.log(`Preparing training data: ${X.length} samples, ${X[0].length} features`);
  const Xmat = new Matrix(X);
  const Ymat = Matrix.columnVector(yNum);

  console.log(`Training logistic regression with ${opts.iterations} iterations...`);
  const logreg = new FastLogisticRegression({
    learningRate: opts.learningRate,
    iterations: opts.iterations,
    lambda: opts.lambda,
    verbose: true,
  });
  logreg.train(Xmat, Ymat, {
    learningRate: opts.learningRate,
    iterations: opts.iterations,
    lambda: opts.lambda,
    batchSize: 64,
    verbose: true,
  });
  console.log('Training completed');

  // Convert weights to 2D array (single row for binary classification)
  const weights = [logreg.weights];
  const intercept = [logreg.bias];

  const model: BaselineModelData = {
    weights,
    intercept,
    vocabSize: X[0].length,
    labelIndex,
    opts,
  };

  return model;
}

/** Predict class and probability */
export function predictBaseline(
  model: BaselineModelData,
  X: number[][]
): { labels: string[]; probs: number[] } {
  const scores: number[] = [];

  for (const row of X) {
    let z = model.intercept[0] || 0;
    for (let j = 0; j < model.weights[0].length; j++) {
      z += model.weights[0][j] * row[j];
    }
    const prob = 1 / (1 + Math.exp(-z));
    scores.push(prob);
  }

  const inverseMap: Record<number, string> = {};
  for (const [label, idx] of Object.entries(model.labelIndex)) {
    inverseMap[idx] = label;
  }

  const labels = scores.map((p) => (p >= 0.5 ? inverseMap[1] : inverseMap[0]));
  return { labels, probs: scores };
}

/** Save model to file */
export async function saveBaseline(
  model: BaselineModelData,
  filePath = path.join(__dirname, '..', '..', '..', 'models', 'baseline_model.json')
) {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.writeFile(filePath, JSON.stringify(model, null, 2), 'utf8');
  console.log('Saved baseline model to', filePath);
}

/** Load model from file */
export async function loadBaseline(
  filePath = path.join(__dirname, '..', '..', '..', 'models', 'baseline_model.json')
): Promise<BaselineModelData> {
  const raw = await fs.readFile(filePath, 'utf8');
  const model = JSON.parse(raw);
  return model;
}
