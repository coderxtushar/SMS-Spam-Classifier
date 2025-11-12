import fs from 'fs/promises';
import path from 'path';

export interface VectorizerOptions {
  ngramRange?: [number, number];
  minDf?: number; // minimum document frequency (absolute count)
  maxDf?: number | number; // maximum document frequency (absolute or ratio)
  useTfIdf?: boolean; // if false -> just term frequency
}

export interface VocabularyItem {
  term: string;
  df: number;
  idf: number;
  index: number;
}

export class Vectorizer {
  vocab: Map<string, VocabularyItem> = new Map();
  totalDocs = 0;
  opts: VectorizerOptions;

  constructor(opts: VectorizerOptions = {}) {
    this.opts = { useTfIdf: true, ngramRange: [1, 1], ...opts };
  }

  /** Fit vocabulary and compute document frequencies */
  fit(docs: string[][]) {
    this.totalDocs = docs.length;
    const dfCounter: Map<string, number> = new Map();

    for (const tokens of docs) {
      const seen = new Set<string>();
      for (const tok of tokens) {
        if (seen.has(tok)) continue;
        dfCounter.set(tok, (dfCounter.get(tok) || 0) + 1);
        seen.add(tok);
      }
    }

    // filter by minDf / maxDf
    const minDf = this.opts.minDf ?? 1;
    let maxDfAbs: number;
    if (typeof this.opts.maxDf === 'number') {
      if (this.opts.maxDf <= 1) maxDfAbs = this.totalDocs * this.opts.maxDf;
      else maxDfAbs = this.opts.maxDf;
    } else {
      maxDfAbs = this.totalDocs;
    }

    const entries = Array.from(dfCounter.entries())
      .filter(([tok, df]) => df >= minDf && df <= maxDfAbs)
      .sort((a, b) => b[1] - a[1]);

    // assign index and idf
    let index = 0;
    for (const [term, df] of entries) {
      const idf = Math.log((this.totalDocs + 1) / (df + 1)) + 1;
      this.vocab.set(term, { term, df, idf, index });
      index++;
    }
  }

  /** Transform one document (list of tokens) into vector */
  transform(docTokens: string[]): number[] {
    const vec = new Array(this.vocab.size).fill(0);
    const tfCounter: Map<string, number> = new Map();
    for (const t of docTokens) tfCounter.set(t, (tfCounter.get(t) || 0) + 1);

    const totalTokens = docTokens.length || 1;
    for (const [tok, tf] of tfCounter) {
      const v = this.vocab.get(tok);
      if (!v) continue;
      const tfVal = tf / totalTokens;
      vec[v.index] = this.opts.useTfIdf ? tfVal * v.idf : tfVal;
    }
    return vec;
  }

  /** Transform many documents at once */
  transformMany(docs: string[][]): number[][] {
    return docs.map((d) => this.transform(d));
  }

  /** Save vocabulary to JSON file */
  async save(filePath = path.join(__dirname, '..', '..', 'models', 'vocab.json')) {
    const obj = {
      totalDocs: this.totalDocs,
      opts: this.opts,
      vocab: Array.from(this.vocab.values()),
    };
    await fs.mkdir(path.dirname(filePath), { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(obj, null, 2), 'utf8');
    console.log('Saved vocabulary to', filePath);
  }

  /** Load vocabulary from JSON file */
  async load(filePath = path.join(__dirname, '..', '..', 'models', 'vocab.json')) {
    const text = await fs.readFile(filePath, 'utf8');
    const obj = JSON.parse(text);
    this.totalDocs = obj.totalDocs;
    this.opts = obj.opts;
    this.vocab = new Map<string, VocabularyItem>();
    for (const item of obj.vocab) {
      this.vocab.set(item.term, item);
    }
    console.log('Loaded vocabulary from', filePath);
  }
}
