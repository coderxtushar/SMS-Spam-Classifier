import fs from 'fs/promises';
import path from 'path';
import { parse } from 'csv-parse/sync';
import { Vectorizer } from '../features/vectorizer';
import { loadNB } from '../model/nb_scratch/index';
import { predict as predictNB } from '../model/nb_scratch/math';
import { loadBaseline, predictBaseline } from '../model/baseline/index';
import {
  confusionMatrixBinary,
  precision,
  recall,
  f1,
  accuracyBinary,
  macroF1,
  rocAuc,
} from '../utils/metrics';
import { any } from 'zod';

async function main() {
  const DATA = path.join(__dirname, '..', '..', 'data', 'processed.csv');
  const MODEL_DIR = path.join(__dirname, '..', '..', 'models');
  const OUT = path.join(MODEL_DIR, 'final_report.json');

  // Load test set indices from final_eval (from previous step)
  const evalPath = path.join(MODEL_DIR, 'final_eval.json');
  const evalData = JSON.parse(await fs.readFile(evalPath, 'utf8'));

  const raw = await fs.readFile(DATA, 'utf8');
  const rows = parse(raw, { columns: true, skip_empty_lines: true });
  const labels = rows.map((r: any) => r.label.trim().toLowerCase());
  const docs = rows.map((r: any) => (r.tokens || '').split(/\s+/).filter(Boolean));

  console.log('Loaded processed.csv with', rows.length, 'rows');

  // Load best models and vocab
  const vectorizer = new Vectorizer({ useTfIdf: true });
  await vectorizer.load(path.join(MODEL_DIR, 'vocab_best.json'));

  const nbModel = await loadNB(path.join(MODEL_DIR, 'nb_model_best.json'));
  const logModel = await loadBaseline(path.join(MODEL_DIR, 'baseline_model_best.json'));

  // Use same 20% test split indices as earlier: recompute deterministically
  const testRatio = 0.2;
  const byClass: Record<string, number[]> = {};
  labels.forEach((l, i) => {
    (byClass[l] = byClass[l] || []).push(i);
  });
  const rand = (() => {
    let t = 42;
    return () => {
      t = (t * 9301 + 49297) % 233280;
      return t / 233280;
    };
  })();
  const testIdx: number[] = [];
  for (const cls of Object.keys(byClass)) {
    const arr = byClass[cls];
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    const k = Math.floor(arr.length * testRatio);
    testIdx.push(...arr.slice(0, k));
  }

  const testDocs = testIdx.map((i) => docs[i]);
  const testLabels = testIdx.map((i) => labels[i]);

  console.log('Test set size:', testDocs.length);

  // Evaluate NB
  const filteredDocsNB = testDocs.map((ds) => ds.filter((t: string) => vectorizer.vocab.has(t)));
  const nbPreds = filteredDocsNB.map((ds) => predictNB(nbModel, ds).label);

  // Evaluate Logistic
  const Xtest = vectorizer.transformMany(testDocs);
  const { labels: logPreds, probs: logProbs } = predictBaseline(logModel, Xtest);

  // Metrics
  const nbConf = confusionMatrixBinary(testLabels, nbPreds, 'spam');
  const logConf = confusionMatrixBinary(testLabels, logPreds, 'spam');

  const nbMetrics = {
    accuracy: accuracyBinary(testLabels, nbPreds),
    precision: precision(nbConf),
    recall: recall(nbConf),
    f1_spam: f1(nbConf),
    f1_macro: macroF1(testLabels, nbPreds),
    confusion: nbConf,
    roc_auc: null,
  };

  const logMetrics = {
    accuracy: accuracyBinary(testLabels, logPreds),
    precision: precision(logConf),
    recall: recall(logConf),
    f1_spam: f1(logConf),
    f1_macro: macroF1(testLabels, logPreds),
    confusion: logConf,
    roc_auc: rocAuc(testLabels, logProbs, 'spam'),
  };

  // Identify misclassified examples
  const misclassified: any[] = [];
  for (let i = 0; i < testDocs.length; i++) {
    if (testLabels[i] !== logPreds[i]) {
      const msg = testDocs[i].join(' ');
      misclassified.push({
        true: testLabels[i],
        pred: logPreds[i],
        prob_spam: logProbs[i],
        text: msg.slice(0, 120),
      });
    }
  }

  const topMis = misclassified.slice(0, 8).map((m) => ({
    ...m,
    reason:
      m.pred === 'spam'
        ? 'Short ham with spam-like words (false positive)'
        : 'Spam missing strong spam tokens (false negative)',
  }));

  // Top spam tokens from Logistic weights
  const weights = logModel.weights[0];
  const vocab = Array.from(vectorizer.vocab.keys());
  const sorted = vocab.map((tok, i) => ({ tok, w: weights[i] })).sort((a, b) => b.w - a.w);
  const topSpamTokens = sorted.slice(0, 10).map((e) => ({
    token: e.tok,
    weight: e.w,
    comment: e.tok.includes('free')
      ? 'Strongly indicative of offers'
      : e.tok.includes('win')
        ? 'Contest-related spam word'
        : e.tok.includes('call')
          ? 'Spam often contains call-to-action'
          : e.tok.includes('txt')
            ? 'Mobile message spam keyword'
            : 'Correlated with spam wording',
  }));

  const report = {
    nbMetrics,
    logMetrics,
    misclassified: topMis,
    topSpamTokens,
  };

  await fs.writeFile(OUT, JSON.stringify(report, null, 2), 'utf8');

  console.log('Final evaluation written to', OUT);
  console.log('NB spam F1:', nbMetrics.f1_spam.toFixed(3));
  console.log('LOG spam F1:', logMetrics.f1_spam.toFixed(3));
  console.log('LOG ROC-AUC:', logMetrics.roc_auc.toFixed(3));
}

main();
