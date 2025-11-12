import fs from 'fs/promises';
import path from 'path';
import { parse } from 'csv-parse/sync';
import _ from 'lodash';

import { Vectorizer } from '../features/vectorizer';
import { trainNB, saveNB } from '../model/nb_scratch/index';
import { predict as predictNB } from '../model/nb_scratch/math';
import { trainBaseline, saveBaseline, predictBaseline } from '../model/baseline/index';
import { makeNgrams, simpleTokenize } from '../features/tokenizer';
import { confusionMatrixBinary, f1 as f1score } from '../utils/metrics';

type Row = { label: string; text: string; normalized?: string; tokens?: string };

const IN = path.join(__dirname, '..', '..', 'data', 'processed.csv');
const OUT_DIR = path.join(__dirname, '..', '..', 'models');
const GRID_OUT = path.join(OUT_DIR, 'grid_search_results.json');
const FINAL_EVAL = path.join(OUT_DIR, 'final_eval.json');

function stratifiedSplitIndices(labels: string[], testRatio = 0.2, seed = 42) {
  const byClass: Record<string, number[]> = {};
  labels.forEach((l, i) => {
    const cls = l;
    (byClass[cls] = byClass[cls] || []).push(i);
  });
  const train: number[] = [];
  const test: number[] = [];
  const rng = (s: number) => {
    let t = s;
    return () => {
      t = (t * 9301 + 49297) % 233280;
      return t / 233280;
    };
  };
  const rand = rng(seed);

  for (const cls of Object.keys(byClass)) {
    const indices = byClass[cls].slice();
    // shuffle
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    const k = Math.floor(indices.length * testRatio);
    test.push(...indices.slice(0, k));
    train.push(...indices.slice(k));
  }
  return { trainIndices: train, testIndices: test };
}

function makeStratifiedFolds(labels: string[], indices: number[], nFolds = 5): number[][] {
  // Group indices per class
  const byClass: Record<string, number[]> = {};
  for (const idx of indices) {
    const cls = labels[idx];
    (byClass[cls] = byClass[cls] || []).push(idx);
  }
  const folds: number[][] = Array.from({ length: nFolds }, () => []);
  for (const cls of Object.keys(byClass)) {
    const arr = byClass[cls].slice();
    // simple shuffle for randomness
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    // distribute round-robin
    let i = 0;
    for (const idx of arr) {
      folds[i % nFolds].push(idx);
      i++;
    }
  }
  return folds;
}

function avg(nums: number[]) {
  return nums.length === 0 ? 0 : nums.reduce((a, b) => a + b, 0) / nums.length;
}

async function main() {
  try {
    const raw = await fs.readFile(IN, 'utf8');
    const rows = parse(raw, { columns: true, skip_empty_lines: true }) as Row[];
    const N = rows.length;
    console.log(`Loaded ${N} rows from processed.csv`);

    const labels = rows.map((r) => r.label.trim().toLowerCase());
    // split 80/20 stratified
    const { trainIndices, testIndices } = stratifiedSplitIndices(labels, 0.2, 42);
    console.log(`Train: ${trainIndices.length}, Test: ${testIndices.length}`);

    // create train docs/labels
    const trainDocsAll = trainIndices.map((i) =>
      (rows[i].tokens || '').split(/\s+/).filter(Boolean)
    );
    const trainLabelsAll = trainIndices.map((i) => labels[i]);
    const testDocs = testIndices.map((i) => (rows[i].tokens || '').split(/\s+/).filter(Boolean));
    const testLabels = testIndices.map((i) => labels[i]);

    // make stratified 5 folds from trainIndices
    const folds = makeStratifiedFolds(labels, trainIndices, 5);
    console.log(
      'Fold sizes:',
      folds.map((f) => f.length)
    );

    // hyperparameter grid (limited for speed)
    const grid = [];
    const ngramOptions: [number, number][] = [
      [1, 1],
      [1, 2],
    ];
    const minDfOptions = [1, 2]; // absolute doc freq
    const alphaOptions = [0.5, 1.0]; // NB smoothing
    const COptions = [0.1, 1.0]; // logistic inverse regularization

    for (const ngram of ngramOptions) {
      for (const minDf of minDfOptions) {
        for (const alpha of alphaOptions) {
          for (const C of COptions) {
            grid.push({
              ngramRange: ngram,
              minDf,
              nbAlpha: alpha,
              logC: C,
            });
          }
        }
      }
    }

    console.log(`Grid size: ${grid.length} experiments`);

    const gridResults: any[] = [];

    // Loop over grid
    for (const combo of grid) {
      const { ngramRange, minDf, nbAlpha, logC } = combo;
      console.log('Running combo:', combo);

      const nbF1s: number[] = [];
      const logF1s: number[] = [];

      // For each fold (train on folds except i, validate on fold i)
      for (let i = 0; i < folds.length; i++) {
        // build train/val indices for this CV fold
        const valIdx = folds[i];
        const trainIdx = folds.flatMap((f, j) => (j === i ? [] : f));

        // Build docs & labels for this fold
        const trainDocs = trainIdx.map((idx) =>
          (rows[idx].tokens || '').split(/\s+/).filter(Boolean)
        );
        const trainLabels = trainIdx.map((idx) => labels[idx]);
        const valDocs = valIdx.map((idx) => (rows[idx].tokens || '').split(/\s+/).filter(Boolean));
        const valLabels = valIdx.map((idx) => labels[idx]);

        // 1) Fit vectorizer on this fold's train
        const vectorizer = new Vectorizer({
          useTfIdf: true,
          minDf,
          maxDf: 0.95,
          ngramRange,
        });
        vectorizer.fit(trainDocs);

        // NB: filter tokens to vocabulary
        const filteredTrainDocsForNB = trainDocs.map((ds) =>
          ds.filter((t) => vectorizer.vocab.has(t))
        );
        const filteredValDocsForNB = valDocs.map((ds) => ds.filter((t) => vectorizer.vocab.has(t)));

        // Train NB
        const nbModel = trainNB({
          docs: filteredTrainDocsForNB,
          labels: trainLabels,
          alpha: nbAlpha,
        });

        // Predict NB on val
        const nbPreds = valLabels.map((_, idx) => {
          const tokens = filteredValDocsForNB[idx];
          const p = predictNB(nbModel, tokens);
          return p.label;
        });

        const nbConf = confusionMatrixBinary(valLabels, nbPreds, 'spam');
        const nbF1 = f1score(nbConf);
        nbF1s.push(nbF1);

        // Train logistic baseline on TF-IDF vectors
        const Xtrain = vectorizer.transformMany(trainDocs);
        const Xval = vectorizer.transformMany(valDocs);
        // Convert label strings to lower-case consistent (should already be)
        const baselineModel = await trainBaseline(Xtrain, trainLabels, {
          learningRate: 0.1,
          iterations: 400,
          lambda: 1.0 / logC, // convert C -> lambda
        });

        const { labels: logPreds } = predictBaseline(baselineModel, Xval);
        const logConf = confusionMatrixBinary(valLabels, logPreds, 'spam');
        const logF1 = f1score(logConf);
        logF1s.push(logF1);
      } // end folds

      const nbAvg = avg(nbF1s);
      const logAvg = avg(logF1s);

      const res = {
        params: combo,
        nb_cv_f1_spam: nbAvg,
        log_cv_f1_spam: logAvg,
        nb_fold_f1s: nbF1s,
        log_fold_f1s: logF1s,
      };
      gridResults.push(res);
      // write intermediate results to disk to avoid data loss in long runs
      await fs.mkdir(OUT_DIR, { recursive: true });
      await fs.writeFile(GRID_OUT, JSON.stringify(gridResults, null, 2), 'utf8');

      console.log(`Combo finished. NB f1=${nbAvg.toFixed(4)}  LOG f1=${logAvg.toFixed(4)}`);
    } // end grid

    // Select best hyperparams (highest avg F1 for spam)
    const bestNB = _.maxBy(gridResults, (r) => r.nb_cv_f1_spam);
    const bestLOG = _.maxBy(gridResults, (r) => r.log_cv_f1_spam);

    console.log('Best NB params:', bestNB.params, 'avg F1:', bestNB.nb_cv_f1_spam);
    console.log('Best LOG params:', bestLOG.params, 'avg F1:', bestLOG.log_cv_f1_spam);

    // Retrain best models on full training set (trainIndices)
    const bestNBParams = bestNB.params;
    const bestLOGParams = bestLOG.params;

    // Fit vectorizer on full train set using best params
    const trainDocsFull = trainIndices.map((i) =>
      (rows[i].tokens || '').split(/\s+/).filter(Boolean)
    );
    const trainLabelsFull = trainIndices.map((i) => labels[i]);

    const vectorizerFull = new Vectorizer({
      useTfIdf: true,
      minDf: bestNBParams.minDf, // use same minDf for both
      maxDf: 0.95,
      ngramRange: bestNBParams.ngramRange,
    });
    vectorizerFull.fit(trainDocsFull);
    await vectorizerFull.save(path.join(OUT_DIR, 'vocab_best.json'));

    // NB final: train on filtered tokens
    const filteredTrainNB = trainDocsFull.map((ds) =>
      ds.filter((t) => vectorizerFull.vocab.has(t))
    );
    const nbFinal = trainNB({
      docs: filteredTrainNB,
      labels: trainLabelsFull,
      alpha: bestNBParams.nbAlpha,
    });
    await saveNB(nbFinal, path.join(OUT_DIR, 'nb_model_best.json'));

    // LOG final: train baseline on TF-IDF vectors
    const XtrainFull = vectorizerFull.transformMany(trainDocsFull);
    const logFinal = await trainBaseline(XtrainFull, trainLabelsFull, {
      learningRate: 0.1,
      iterations: 800,
      lambda: 1.0 / bestLOGParams.logC,
    });
    await saveBaseline(logFinal, path.join(OUT_DIR, 'baseline_model_best.json'));

    // Evaluate both on the holdout test set
    // Prepare test docs: for NB filter tokens by final vocab; for LOG transform via final vectorizer
    const filteredTestNB = testDocs.map((ds) => ds.filter((t) => vectorizerFull.vocab.has(t)));
    const nbPredsTest = testLabels.map((_, idx) => predictNB(nbFinal, filteredTestNB[idx]).label);
    const logXTest = vectorizerFull.transformMany(testDocs);
    const { labels: logPredsTest, probs: logProbs } = predictBaseline(logFinal, logXTest);

    const nbConfTest = confusionMatrixBinary(testLabels, nbPredsTest, 'spam');
    const logConfTest = confusionMatrixBinary(testLabels, logPredsTest, 'spam');

    const nbMetrics = {
      precision:
        nbConfTest.tp + nbConfTest.fp === 0 ? 0 : nbConfTest.tp / (nbConfTest.tp + nbConfTest.fp),
      recall:
        nbConfTest.tp + nbConfTest.fn === 0 ? 0 : nbConfTest.tp / (nbConfTest.tp + nbConfTest.fn),
      f1: f1score(nbConfTest),
      confusion: nbConfTest,
    };

    const logMetrics = {
      precision:
        logConfTest.tp + logConfTest.fp === 0
          ? 0
          : logConfTest.tp / (logConfTest.tp + logConfTest.fp),
      recall:
        logConfTest.tp + logConfTest.fn === 0
          ? 0
          : logConfTest.tp / (logConfTest.tp + logConfTest.fn),
      f1: f1score(logConfTest),
      confusion: logConfTest,
    };

    const finalObj = {
      best_nb: { params: bestNB.params, cv_f1: bestNB.nb_cv_f1_spam, test_metrics: nbMetrics },
      best_log: { params: bestLOG.params, cv_f1: bestLOG.log_cv_f1_spam, test_metrics: logMetrics },
      grid_results: gridResults,
    };

    await fs.writeFile(FINAL_EVAL, JSON.stringify(finalObj, null, 2), 'utf8');
    console.log('Wrote final evaluation to', FINAL_EVAL);
    console.log(
      'NB test F1 (spam):',
      nbMetrics.f1.toFixed(4),
      'LOG test F1 (spam):',
      logMetrics.f1.toFixed(4)
    );
  } catch (err) {
    console.error('CV script failed:', err);
    process.exit(1);
  }
}

main();
