declare module 'ml-logistic-regression' {
  // Minimal declarations to satisfy TypeScript when @types are not available.
  // The real package exposes a default export (constructor/function) for LogisticRegression.
  interface LogisticRegressionOptions {
    numSteps?: number;
    learningRate?: number;
    lambda?: number;
  }

  class LogisticRegression {
    constructor(opts?: LogisticRegressionOptions);
    train(X: any, y: any): any;
    predict(X: any): any;
    weights: any;
    bias?: any;
  }

  export default LogisticRegression;
}
