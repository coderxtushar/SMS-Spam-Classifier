import express from 'express';
import fs from 'fs';
import path from 'path';

export const healthRouter = express.Router();

healthRouter.get('/', (req, res) => {
  const modelDir = path.join(__dirname, '..', '..', '..', 'models');
  const nbPath = path.join(modelDir, 'nb_model_best.json');
  const logPath = path.join(modelDir, 'baseline_model_best.json');

  const nbStats = fs.existsSync(nbPath) ? fs.statSync(nbPath) : null;
  const logStats = fs.existsSync(logPath) ? fs.statSync(logPath) : null;

  res.json({
    status: 'ok',
    time: new Date().toISOString(),
    models: {
      nb_scratch: nbStats ? { version: 'v1', train_date: nbStats.mtime.toISOString() } : null,
      logistic: logStats ? { version: 'v1', train_date: logStats.mtime.toISOString() } : null,
    },
  });
});
