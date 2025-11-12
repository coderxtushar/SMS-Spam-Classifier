import fs from 'fs/promises';
import path from 'path';
import { NBModel } from './math';

export interface TrainInput {
  docs: string[][];
  labels: string[];
  alpha?: number;
}

/** Train Multinomial NB */
export function trainNB({ docs, labels, alpha = 1 }: TrainInput): NBModel {
  const classes = Array.from(new Set(labels));
  const vocab = new Set<string>();
  const tokenCounts: Record<string, Record<string, number>> = {};
  const classTokenTotals: Record<string, number> = {};
  const classDocCounts: Record<string, number> = {};

  for (const cls of classes) {
    tokenCounts[cls] = {};
    classTokenTotals[cls] = 0;
    classDocCounts[cls] = 0;
  }

  for (let i = 0; i < docs.length; i++) {
    const tokens = docs[i];
    const cls = labels[i];
    classDocCounts[cls]++;
    for (const t of tokens) {
      vocab.add(t);
      tokenCounts[cls][t] = (tokenCounts[cls][t] || 0) + 1;
      classTokenTotals[cls]++;
    }
  }

  const N = docs.length;
  const priors: Record<string, number> = {};
  for (const cls of classes) priors[cls] = classDocCounts[cls] / N;

  // conditional probabilities with Laplace smoothing
  const condProb: Record<string, Record<string, number>> = {};
  const V = vocab.size;
  for (const cls of classes) {
    condProb[cls] = {};
    for (const term of vocab) {
      const count = tokenCounts[cls][term] || 0;
      condProb[cls][term] = (count + alpha) / (classTokenTotals[cls] + alpha * V);
    }
  }

  return { classes, priors, condProb, vocab: Array.from(vocab), alpha };
}

/** Save NB model to file */
export async function saveNB(
  model: NBModel,
  filePath = path.join(__dirname, '..', '..', '..', 'models', 'nb_model.json')
) {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.writeFile(filePath, JSON.stringify(model, null, 2), 'utf8');
  console.log('Saved NB model to', filePath);
}

/** Load NB model from file */
export async function loadNB(
  filePath = path.join(__dirname, '..', '..', '..', 'models', 'nb_model.json')
): Promise<NBModel> {
  const txt = await fs.readFile(filePath, 'utf8');
  const model = JSON.parse(txt);
  return model;
}
