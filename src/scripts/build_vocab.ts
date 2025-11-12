// src/scripts/build_vocab.ts
import fs from 'fs/promises';
import path from 'path';
import { parse } from 'csv-parse/sync';
import { Vectorizer } from '../features/vectorizer';

const IN = path.join(__dirname, '..', '..', 'data', 'processed.csv');
const OUT = path.join(__dirname, '..', '..', 'models', 'vocab.json');

async function main() {
  try {
    const raw = await fs.readFile(IN, 'utf8');
    const rows = parse(raw, { columns: true, skip_empty_lines: true });

    const docs: string[][] = rows.map((r: any) => {
      const tokensField = r.tokens || '';
      return tokensField.split(/\s+/).filter(Boolean);
    });

    const vec = new Vectorizer({
      useTfIdf: true,
      minDf: 2, // drop tokens appearing in fewer than 2 docs
      maxDf: 0.95, // drop tokens appearing in >95% of docs
      ngramRange: [1, 2],
    });

    vec.fit(docs);
    await vec.save(OUT);
    console.log(`Vocabulary size: ${vec.vocab.size}`);
  } catch (err) {
    console.error('Error building vocabulary:', err);
    process.exit(1);
  }
}

main();
