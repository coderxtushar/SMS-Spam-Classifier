import { trainNB } from '../../src/model/nb_scratch/index';
import { predict } from '../../src/model/nb_scratch/math';

test('toy NB should classify correctly', () => {
  const docs = [
    ['spam', 'offer', 'free'],
    ['spam', 'win', 'free'],
    ['hello', 'friend'],
    ['hi', 'there'],
  ];
  const labels = ['spam', 'spam', 'ham', 'ham'];
  const model = trainNB({ docs, labels, alpha: 1 });
  const pred1 = predict(model, ['free', 'offer']);
  const pred2 = predict(model, ['hi', 'friend']);
  expect(pred1.label).toBe('spam');
  expect(pred2.label).toBe('ham');
});
