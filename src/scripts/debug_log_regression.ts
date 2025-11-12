import { loadBaseline, predictBaseline } from '../model/baseline/index';
import { Vectorizer } from '../features/vectorizer';
import { simpleTokenize, makeNgrams } from '../features/tokenizer';

async function run() {
  const model = await loadBaseline('models/baseline_model_best.json');

  console.log('=== Model Debug ===');
  console.log('labelIndex:', model.labelIndex);
  console.log('vocabSize:', model.vocabSize);
  console.log('weights shape:', model.weights.length, 'x', model.weights[0].length);
  console.log('intercept:', model.intercept);
  console.log('Non-zero weights:', model.weights[0].filter((w) => Math.abs(w) > 0.001).length);
  console.log(
    'Weight range: [',
    Math.min(...model.weights[0]),
    ',',
    Math.max(...model.weights[0]),
    ']'
  );

  const vectorizer = new Vectorizer({ useTfIdf: true });
  await vectorizer.load('models/vocab_best.json');

  const messages = [
    'free money cash win now',
    'congratulations you won click here',
    'hello how are you',
    'meeting at 3pm today',
  ];

  console.log('\n=== Predictions ===');
  for (const msg of messages) {
    const tokens = makeNgrams(simpleTokenize(msg), [1, 1]);
    const vec = vectorizer.transform(tokens);

    // Manual calculation to debug
    let z = model.intercept[0] || 0;
    for (let j = 0; j < model.weights[0].length; j++) {
      z += model.weights[0][j] * vec[j];
    }
    const sigmoid = 1 / (1 + Math.exp(-z));

    const X = [vec];
    const { labels, probs } = predictBaseline(model, X);

    console.log(`\n"${msg}"`);
    console.log(`  z = ${z.toFixed(6)}`);
    console.log(`  sigmoid = ${sigmoid.toFixed(6)}`);
    console.log(`  prediction = ${labels[0]} (prob: ${probs[0].toFixed(6)})`);
  }
}

run().catch((e) => console.error(e));
