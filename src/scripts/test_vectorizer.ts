import { Vectorizer } from '../features/vectorizer';

async function run() {
  const vec = new Vectorizer();
  await vec.load(); // loads from models/vocab.json
  const doc = ['free', 'entry', '<NUM>', 'cup_final'];
  const v = vec.transform(doc);
  console.log('Vector length:', v.length);
  console.log('Non-zero entries:', v.filter((x) => x > 0).length);
}

run();
