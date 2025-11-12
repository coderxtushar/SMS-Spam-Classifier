import express from 'express';
import { z } from 'zod';
import path from 'path';
import fs from 'fs';
import { makeNgrams, simpleTokenize } from '../../features/tokenizer';
import { predict as predictNB } from '../../model/nb_scratch/math';
import { predictBaseline } from '../../model/baseline/index';

export const predictRouter = express.Router();

const bodySchema = z.object({
  messages: z.array(z.string().min(1)).nonempty('messages array cannot be empty'),
  model: z.enum(['nb', 'log']).optional().default('log'),
});

predictRouter.post('/', async (req, res, next) => {
  console.log('[PREDICT] Route called');
  const logger = req.app.locals.logger;
  const start = Date.now();
  try {
    const parsed = bodySchema.parse(req.body);
    const { messages, model } = parsed;

    const vectorizer = req.app.locals.vectorizer;
    const nbModel = req.app.locals.nbModel;
    const logModel = req.app.locals.logModel;

    logger.info(`Vectorizer vocab size: ${vectorizer.vocab.size}`);

    const results: { label: string; score: number | null }[] = [];

    for (const msg of messages) {
      // Use only unigrams (1-grams) to match training config
      const tokens = makeNgrams(simpleTokenize(msg), [1, 1]);

      if (model === 'nb') {
        const filtered = tokens.filter((t) => vectorizer.vocab.has(t));
        const pred = predictNB(nbModel, filtered);
        results.push({ label: pred.label, score: null }); // NB doesn't give probs
      } else {
        const X = [vectorizer.transform(tokens)];
        const debugPath = path.join(__dirname, '..', '..', '..', 'models', 'predict_debug.log');
        const debugInfo = `[${new Date().toISOString()}] Message: "${msg}"\nVocab size: ${vectorizer.vocab.size}, X shape: ${X[0].length}, Model weights: ${logModel.weights[0].length}\n\n`;
        try {
          fs.appendFileSync(debugPath, debugInfo);
        } catch {
          // Ignore debug logging errors
        }
        const { labels, probs } = predictBaseline(logModel, X);
        results.push({ label: labels[0], score: probs[0] });
      }
    }

    logger.info({
      route: '/predict',
      messageCount: messages.length,
      latency_ms: Date.now() - start,
      model,
    });

    res.json({ predictions: results });
  } catch (err) {
    next(err);
  }
});
