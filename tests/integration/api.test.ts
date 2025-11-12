import request from 'supertest';
import { createServer } from '../../src/server/app';
import { App } from 'supertest/types';

describe('Spam Classifier API Integration Tests', () => {
  let app: App;

  beforeAll(async () => {
    app = await createServer();
  });

  it('should return spam and ham predictions (log model)', async () => {
    const res = await request(app)
      .post('/predict')
      .send({
        model: 'log',
        messages: ['Win cash now!', 'Hey there!'],
      });
    expect(res.status).toBe(200);
    expect(res.body.predictions.length).toBe(2);
    expect(res.body.predictions[0]).toHaveProperty('label');
    expect(res.body.predictions[0]).toHaveProperty('score');
  });

  it('should return health status', async () => {
    const res = await request(app).get('/health');
    expect(res.status).toBe(200);
    expect(res.body.status).toBe('ok');
  });

  it('should handle invalid body gracefully', async () => {
    const res = await request(app).post('/predict').send({ model: 'log' });
    expect(res.status).toBe(400);
    expect(res.body.error).toBe('ValidationError');
  });
});
