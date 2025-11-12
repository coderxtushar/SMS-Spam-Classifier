import { ZodError } from 'zod';
import { Request, Response, NextFunction } from 'express';

export function errorHandler(err: any, req: Request, res: Response, next: NextFunction) {
  if (err instanceof ZodError) {
    return res.status(400).json({
      error: 'ValidationError',
      issues: err.issues.map((e) => ({ path: e.path, message: e.message })),
    });
  }

  console.error('Unhandled Error:', err);
  res.status(500).json({
    error: 'InternalServerError',
    message: 'Something went wrong',
  });
}
