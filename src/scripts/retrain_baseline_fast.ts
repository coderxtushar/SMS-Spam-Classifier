import fs from 'fs/promises';
import path from 'path';
import { parse } from 'csv-parse/sync';
import { Vectorizer } from '../features/vectorizer';
import { simpleTokenize, makeNgrams } from '../features/tokenizer';
import { trainBaseline, saveBaseline, predictBaseline } from '../model/baseline/index';

async function main() {
  const ROOT = path.join(__dirname, '..', '..');
  const IN = path.join(ROOT, 'data', 'processed.csv');
  const OUT_DIR = path.join(ROOT, 'models');

  try {
    const raw = await fs.readFile(IN, 'utf8');
    const rows = parse(raw, { columns: true, skip_empty_lines: true }) as any[];
    const docs: string[][] = rows.map((r) => (r.tokens || '').split(/\s+/).filter(Boolean));
    const labels: string[] = rows.map((r) => (r.label || '').toString().trim().toLowerCase());

    console.log(`Loaded ${docs.length} documents`);

    // Build vectorizer and fit
    const vectorizer = new Vectorizer({ useTfIdf: true, ngramRange: [1, 1], minDf: 2 });
    vectorizer.fit(docs);

    // Cap features to 5000
    const maxFeatures = 5000;
    let finalVocabMap = vectorizer.vocab;
    if (finalVocabMap.size > maxFeatures) {
      const top = Array.from(finalVocabMap.values())
        .sort((a, b) => b.df - a.df)
        .slice(0, maxFeatures)
        .map((v, i) => ({ ...v, index: i }));
      finalVocabMap = new Map(top.map((v) => [v.term, v]));
      // replace vectorizer.vocab with capped one
      vectorizer.vocab = finalVocabMap;
      console.log(`Capped vocab from ${vectorizer.vocab.size} to ${finalVocabMap.size} features`);
    }

    // Build training matrix
    console.log('Transforming documents to TF-IDF vectors...');
    const X = docs.map((d) => vectorizer.transform(d));

    // Train logistic regression with tuned params
    const opts = { learningRate: 0.08, iterations: 3000, lambda: 1e-6 };
    console.log('Training logistic regression with opts:', opts);
    const model = await trainBaseline(X, labels, opts as any);

    // Save retrained model and vocab
    await fs.mkdir(OUT_DIR, { recursive: true });
    const modelPath = path.join(OUT_DIR, 'baseline_model_retrained.json');
    await saveBaseline(model, modelPath);

    const vocabPath = path.join(OUT_DIR, 'vocab_retrained.json');
    await vectorizer.save(vocabPath);

    console.log('Saved retrained model and vocab.');

    // Evaluate on 20-message test set
    const testMessages = [
      'CLAIM your FREE cash prize NOW!!! Click here',
      'Hey, did you get home safely?',
      "Congratulations! You've won $1,000,000!!!",
      "Let's meet for coffee tomorrow at 2pm",
      'URGENT: Confirm your bank details immediately',
      'Just finished the meeting, heading home',
      'Win FREE iPhone 15 - Limited Time Offer!',
      'Can you send me the presentation slides?',
      '100% FREE money with NO strings attached',
      'What time works for you next week?',
      'CLICK HERE to claim your prize instantly',
      'My train is delayed, running 20 minutes late',
      'Double your salary in just 30 days GUARANTEED',
      'Do you want to grab lunch?',
      'FREE entry to our exclusive lottery draw',
      'The project files are attached to this email',
      'Act NOW before this offer expires!',
      'See you at the office tomorrow morning',
      'Unbelievable deal - 99% off everything TODAY',
      'Thank you for your help with the report',
    ];

    const expected: string[] = [
      'spam',
      'ham',
      'spam',
      'ham',
      'spam',
      'ham',
      'spam',
      'ham',
      'spam',
      'ham',
      'spam',
      'ham',
      'spam',
      'ham',
      'spam',
      'ham',
      'spam',
      'ham',
      'spam',
      'ham',
    ];

    const tokensList = testMessages.map((m) => makeNgrams(simpleTokenize(m), [1, 1]));
    const Xtest = tokensList.map((toks) => vectorizer.transform(toks));

    const { labels: predLabels, probs } = predictBaseline(model, Xtest);

    let correct = 0;
    for (let i = 0; i < expected.length; i++) {
      const ok = expected[i] === predLabels[i];
      if (ok) correct++;
      console.log(
        `Msg ${i + 1}: expected=${expected[i]} pred=${predLabels[i]} prob=${probs[i].toFixed(3)} ${ok ? 'OK' : 'WRONG'}`
      );
    }
    const acc = correct / expected.length;
    console.log(
      `Accuracy on 20-message test: ${(acc * 100).toFixed(2)}% (${correct}/${expected.length})`
    );

    // If accuracy >= 90% copy files to best
    if (acc >= 0.9) {
      const bestModelDst = path.join(OUT_DIR, 'baseline_model_best.json');
      const bestVocabDst = path.join(OUT_DIR, 'vocab_best.json');
      await fs.copyFile(modelPath, bestModelDst);
      await fs.copyFile(vocabPath, bestVocabDst);
      console.log('New best model saved to baseline_model_best.json and vocab_best.json');
    } else {
      console.log('Accuracy below 90% - not replacing best model.');
    }
  } catch (err) {
    console.error('Retrain failed:', err);
    process.exit(1);
  }
}

main();
