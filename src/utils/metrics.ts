export type Confusion = { tp: number; fp: number; tn: number; fn: number };

export function confusionMatrixBinary(
  yTrue: string[],
  yPred: string[],
  positive = 'spam'
): Confusion {
  let tp = 0,
    fp = 0,
    tn = 0,
    fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const t = yTrue[i];
    const p = yPred[i];
    if (t === positive && p === positive) tp++;
    else if (t !== positive && p === positive) fp++;
    else if (t !== positive && p !== positive) tn++;
    else if (t === positive && p !== positive) fn++;
  }
  return { tp, fp, tn, fn };
}

export function precision(conf: Confusion) {
  return conf.tp + conf.fp === 0 ? 0 : conf.tp / (conf.tp + conf.fp);
}

export function recall(conf: Confusion) {
  return conf.tp + conf.fn === 0 ? 0 : conf.tp / (conf.tp + conf.fn);
}

export function f1(conf: Confusion) {
  const p = precision(conf);
  const r = recall(conf);
  return p + r === 0 ? 0 : (2 * p * r) / (p + r);
}

export function accuracyBinary(yTrue: string[], yPred: string[]) {
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) if (yTrue[i] === yPred[i]) correct++;
  return correct / yTrue.length;
}

export function macroF1(yTrue: string[], yPred: string[]) {
  const labels = Array.from(new Set([...yTrue, ...yPred]));
  const f1s: number[] = [];
  for (const label of labels) {
    const conf = confusionMatrixBinary(
      yTrue.map((x) => (x === label ? 'spam' : 'ham')),
      yPred.map((x) => (x === label ? 'spam' : 'ham')),
      'spam'
    );
    f1s.push(f1(conf));
  }
  return f1s.reduce((a, b) => a + b, 0) / f1s.length;
}

export function rocAuc(yTrue: string[], yScore: number[], positive = 'spam') {
  // Compute ROC-AUC via trapezoidal rule
  const pairs = yTrue.map((label, i) => ({ label, score: yScore[i] }));
  pairs.sort((a, b) => b.score - a.score);
  let tp = 0,
    fp = 0;
  const pos = pairs.filter((p) => p.label === positive).length;
  const neg = pairs.length - pos;
  const tpr: number[] = [0];
  const fpr: number[] = [0];
  for (const p of pairs) {
    if (p.label === positive) tp++;
    else fp++;
    tpr.push(tp / pos);
    fpr.push(fp / neg);
  }
  let auc = 0;
  for (let i = 1; i < tpr.length; i++) {
    auc += ((fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1])) / 2;
  }
  return 1 - auc; // area under curve
}
