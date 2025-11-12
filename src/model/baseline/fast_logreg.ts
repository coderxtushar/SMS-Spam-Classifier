/**
 * Fast logistic regression trainer for large sparse feature sets.
 * Uses simple SGD (stochastic gradient descent) for speed.
 * Much faster than ml-logistic-regression on high-dimensional sparse data.
 */

import { Matrix } from 'ml-matrix';

export interface FastLogRegTrainerOpts {
  learningRate?: number;
  iterations?: number;
  lambda?: number;
  batchSize?: number; // mini-batch size
  tolerance?: number; // early stopping threshold
  verbose?: boolean; // log progress every N iterations
}

export class FastLogisticRegression {
  weights: number[];
  bias: number;
  learningRate: number;
  lambda: number;
  private iterationsTrained: number;

  constructor(opts: FastLogRegTrainerOpts = {}) {
    this.learningRate = opts.learningRate ?? 0.01;
    this.lambda = opts.lambda ?? 0.01;
    this.weights = [];
    this.bias = 0;
    this.iterationsTrained = 0;
  }

  /**
   * Train on X (samples x features) and y (binary labels: 0 or 1)
   */
  train(X: number[][] | Matrix, y: number[] | Matrix, opts: FastLogRegTrainerOpts = {}) {
    const X_arr = X instanceof Matrix ? X.to2DArray() : X;
    const y_arr = y instanceof Matrix ? y.to1DArray() : y;

    const nSamples = X_arr.length;
    const nFeatures = X_arr[0].length;

    // Initialize weights with slightly larger values for better convergence
    this.weights = Array(nFeatures).fill(0.01);
    this.bias = 0;

    const iterations = opts.iterations ?? 100;
    const batchSize = opts.batchSize ?? Math.max(32, Math.floor(nSamples / 10));
    const verbose = opts.verbose ?? true;
    let prevLoss = Infinity;
    const tolerance = opts.tolerance ?? 1e-6; // stricter convergence check

    for (let iter = 0; iter < iterations; iter++) {
      // Shuffle indices for SGD
      const indices = Array.from({ length: nSamples }, (_, i) => i);
      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [indices[i], indices[j]] = [indices[j], indices[i]];
      }

      // Mini-batch updates
      let batchLoss = 0;
      for (let b = 0; b < nSamples; b += batchSize) {
        const batchEnd = Math.min(b + batchSize, nSamples);
        const gradW = Array(nFeatures).fill(0);
        let gradB = 0;

        for (let i = b; i < batchEnd; i++) {
          const sampleIdx = indices[i];
          const x_i = X_arr[sampleIdx];
          const y_i = y_arr[sampleIdx];

          // Forward pass: sigmoid(w·x + b)
          let z = this.bias;
          for (let j = 0; j < nFeatures; j++) z += this.weights[j] * x_i[j];
          const sig = 1 / (1 + Math.exp(-Math.min(Math.max(z, -100), 100))); // robust clipping

          // Gradient for log-loss + L2 regularization
          const err = sig - y_i;
          for (let j = 0; j < nFeatures; j++) {
            gradW[j] += err * x_i[j] + this.lambda * this.weights[j];
          }
          gradB += err;
          batchLoss += -(
            y_i * Math.log(Math.max(sig, 1e-10)) +
            (1 - y_i) * Math.log(Math.max(1 - sig, 1e-10))
          );
        }

        // Update weights and bias with adaptive learning rate
        const batchLen = batchEnd - b;
        // No decay - keep learning rate constant for better convergence
        for (let j = 0; j < nFeatures; j++) {
          this.weights[j] -= (this.learningRate / batchLen) * gradW[j];
        }
        this.bias -= (this.learningRate / batchLen) * gradB;
      }

      // Log progress and early stop
      batchLoss /= nSamples;
      if (verbose && (iter + 1) % Math.max(1, Math.floor(iterations / 10)) === 0) {
        console.log(`  Iteration ${iter + 1}/${iterations}, Loss: ${batchLoss.toFixed(4)}`);
      }

      // Early stopping if loss plateaus significantly
      if (Math.abs(prevLoss - batchLoss) < tolerance) {
        if (verbose) console.log(`  Early stopping at iteration ${iter + 1}`);
        break;
      }
      prevLoss = batchLoss;
    }

    this.iterationsTrained = iterations;
  }

  /** Predict probability for samples */
  predict(X: number[][] | Matrix): number[] {
    const X_arr = X instanceof Matrix ? X.to2DArray() : X;
    const probs: number[] = [];

    for (const x_i of X_arr) {
      let z = this.bias;
      for (let j = 0; j < this.weights.length; j++) {
        z += this.weights[j] * x_i[j];
      }
      const prob = 1 / (1 + Math.exp(-Math.min(z, 100)));
      probs.push(prob);
    }
    return probs;
  }
}
