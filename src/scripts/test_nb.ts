import { loadNB } from '../model/nb_scratch/index';
import { predict } from '../model/nb_scratch/math';
import { simpleTokenize } from '../features/tokenizer';

async function run() {
  const model = await loadNB();
  const msgs = [
    'Free entry in 2 a weekly comp to win cash prize!',
    'Hey are we still meeting for lunch?',
  ];
  for (const m of msgs) {
    const tokens = simpleTokenize(m);
    const res = predict(model, tokens);
    console.log(`${m}\n  => ${res.label.toUpperCase()} (score: ${res.score.toFixed(3)})`);
  }
}

run();
