export type NBModel = {
  classes: string[];
  priors: Record<string, number>;
  condProb: Record<string, Record<string, number>>; // condProb[class][token]
  vocab: string[];
  alpha: number;
};

export function computeLogPrior(priors: Record<string, number>): Record<string, number> {
  const logPriors: Record<string, number> = {};
  for (const [cls, p] of Object.entries(priors)) logPriors[cls] = Math.log(p);
  return logPriors;
}

/** predict class + score (softmax probability for binary case) */
export function predict(model: NBModel, tokens: string[]): { label: string; score: number } {
  const logScores: Record<string, number> = {};
  for (const cls of model.classes) {
    const logPrior = Math.log(model.priors[cls]);
    let logSum = logPrior;
    const cond = model.condProb[cls];
    for (const t of tokens) {
      const prob = cond[t];
      if (prob) logSum += Math.log(prob);
      else logSum += Math.log(model.alpha / (model.alpha * model.vocab.length)); // unseen token smoothing
    }
    logScores[cls] = logSum;
  }

  // choose label
  const entries = Object.entries(logScores);
  entries.sort((a, b) => b[1] - a[1]);
  const bestLabel = entries[0][0];

  // softmax probability (binary only)
  if (entries.length === 2) {
    const [c1, l1] = entries[0];
    const [c2, l2] = entries[1];
    const maxLog = Math.max(l1, l2);
    const exp1 = Math.exp(l1 - maxLog);
    const exp2 = Math.exp(l2 - maxLog);
    const p1 = exp1 / (exp1 + exp2);
    return { label: bestLabel, score: p1 };
  }

  return { label: bestLabel, score: NaN };
}
