import fs from 'fs/promises';
import path from 'path';
import { parse } from 'csv-parse/sync';
import { trainNB, saveNB } from '../model/nb_scratch/index';

const IN = path.join(__dirname, '..', '..', 'data', 'processed.csv');

async function main() {
  try {
    const csv = await fs.readFile(IN, 'utf8');
    const rows = parse(csv, { columns: true, skip_empty_lines: true });
    const docs: string[][] = rows.map((r: any) => r.tokens.split(/\s+/).filter(Boolean));
    const labels: string[] = rows.map((r: any) => r.label.trim().toLowerCase());

    const model = trainNB({ docs, labels, alpha: 1 });
    await saveNB(model);
    console.log('Trained Multinomial NB');
    console.log('Classes:', model.classes.join(', '));
    console.log('Vocab size:', model.vocab.length);
  } catch (err) {
    console.error('Training failed:', err);
    process.exit(1);
  }
}

main();
