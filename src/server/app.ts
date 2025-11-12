import express from 'express';
import pino from 'pino';
import path from 'path';
import { json } from 'express';
import { predictRouter } from './routes/predict';
import { healthRouter } from './routes/health';
import { errorHandler } from './middleware/errorHandler';
import { Vectorizer } from '../features/vectorizer';
import { loadBaseline } from '../model/baseline/index';
import { loadNB } from '../model/nb_scratch/index';

const logger = pino({ level: 'debug' });

export async function createServer() {
  const app = express();
  app.use(json());

  // Load model files
  const MODEL_DIR = path.join(__dirname, '..', '..', 'models');
  const vectorizer = new Vectorizer({ useTfIdf: true });
  await vectorizer.load(path.join(MODEL_DIR, 'vocab_best.json'));

  const nbModel = await loadNB(path.join(MODEL_DIR, 'nb_model_best.json'));
  const logModel = await loadBaseline(path.join(MODEL_DIR, 'baseline_model_best.json'));

  // Attach shared objects to request
  app.locals.vectorizer = vectorizer;
  app.locals.nbModel = nbModel;
  app.locals.logModel = logModel;
  app.locals.logger = logger;

  // Routes
  app.use('/predict', predictRouter);
  app.use('/health', healthRouter);

  // Test route
  app.get('/test', (req, res) => {
    res.json({ message: 'Server is running', vocabSize: vectorizer.vocab.size });
  });

  // Error handler
  app.use(errorHandler);

  return app;
}

export async function startServer() {
  try {
    const app = await createServer();
    const PORT = process.env.PORT || 8080;
    const server = app.listen(PORT, () => {
      console.log(`SpamClassifier API running on port ${PORT}`);
      // Ensure stdin stays open to prevent process from exiting
      if (process.stdin.isTTY === false) {
        process.stdin.resume();
      }
    });

    // Handle uncaught exceptions and promise rejections
    process.on('unhandledRejection', (reason, promise) => {
      console.error('Unhandled Rejection at:', promise, 'reason:', reason);
    });

    process.on('uncaughtException', (error) => {
      console.error('Uncaught Exception:', error);
      process.exit(1);
    });

    // Graceful shutdown
    process.on('SIGINT', () => {
      console.log('\nShutting down gracefully...');
      server.close(() => {
        console.log('Server closed');
        process.exit(0);
      });
    });
  } catch (error) {
    console.error('Failed to start server:', error);
    process.exit(1);
  }
}

if (require.main === module) {
  startServer();
}
