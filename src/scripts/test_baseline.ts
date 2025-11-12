import { Vectorizer } from '../features/vectorizer';
import { loadBaseline, predictBaseline } from '../model/baseline/index';
import { simpleTokenize, makeNgrams } from '../features/tokenizer';

async function run() {
  const vectorizer = new Vectorizer({ useTfIdf: true });
  // Load vocab_best.json (3000 features) to match baseline_model_best training
  await vectorizer.load('models/vocab_best.json');
  // Load the best model from CV
  const model = await loadBaseline('models/baseline_model_best.json');

  const messages = [
    'Win cash prizes now!!! Visit http://scam.com',
    'Hey did you reach home safely?',
  ];

  for (const msg of messages) {
    // Use [1,1] unigrams to match CV training config
    const tokens = makeNgrams(simpleTokenize(msg), [1, 1]);
    const X = [vectorizer.transform(tokens)];
    const { labels, probs } = predictBaseline(model, X);
    console.log(`${msg}\n  => ${labels[0].toUpperCase()} (prob: ${probs[0].toFixed(3)})`);
  }
}

run();
