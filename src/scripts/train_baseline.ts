import fs from 'fs/promises';
import path from 'path';
import { parse } from 'csv-parse/sync';
import { Vectorizer } from '../features/vectorizer';
import { trainBaseline, saveBaseline } from '../model/baseline/index';

const IN = path.join(__dirname, '..', '..', 'data', 'processed.csv');

async function main() {
  try {
    // Load processed data
    const csv = await fs.readFile(IN, 'utf8');
    const rows = parse(csv, { columns: true, skip_empty_lines: true });
    const docs: string[][] = rows.map((r: any) => r.tokens.split(/\s+/).filter(Boolean));
    const labels: string[] = rows.map((r: any) => r.label.trim().toLowerCase());

    // Load existing vocabulary built earlier
    const vectorizer = new Vectorizer({ useTfIdf: true });
    await vectorizer.load();

    // Feature selection: keep only top features by document frequency to reduce memory
    const topFeatureCount = 1000; // reduced from 16111 to avoid memory issues
    const vocabArray = Array.from(vectorizer.vocab.values())
      .sort((a, b) => b.df - a.df)
      .slice(0, topFeatureCount);

    const selectedVocab = new Map(
      vocabArray.map((v) => [v.term, { ...v, index: vocabArray.indexOf(v) }])
    );
    console.log(`Using top ${selectedVocab.size} features (from ${vectorizer.vocab.size} total)`);

    // Convert to vectors with reduced feature set
    console.log('Converting docs to vectors...');
    const X = docs.map((docTokens) => {
      const vec = new Array(selectedVocab.size).fill(0);
      const tfCounter: Map<string, number> = new Map();
      for (const t of docTokens) tfCounter.set(t, (tfCounter.get(t) || 0) + 1);

      const totalTokens = docTokens.length || 1;
      for (const [tok, tf] of tfCounter) {
        const v = selectedVocab.get(tok);
        if (!v) continue;
        const tfVal = tf / totalTokens;
        vec[v.index] = tfVal * v.idf;
      }
      return vec;
    });
    console.log('Vectors created. Shape:', X.length, 'x', X[0].length);

    console.log('Starting training with 50 iterations...');
    console.log('(Reduced iterations for faster training on large feature set)');
    const startTime = Date.now();

    const model = await trainBaseline(X, labels, {
      learningRate: 0.1,
      iterations: 50,
      lambda: 0.01,
    });

    const elapsedSec = ((Date.now() - startTime) / 1000).toFixed(2);
    console.log(`Training completed in ${elapsedSec}s`);

    console.log('Saving model...');
    await saveBaseline(model);
    console.log('Baseline logistic model trained successfully');
    console.log('Weights shape:', model.weights.length, 'x', model.vocabSize);
  } catch (err) {
    console.error('Training baseline failed:', err);
    process.exit(1);
  }
}

main();
