import {betaDensity, betaUpdate} from './bayes-math.mjs?v=f5b5d6c1eecc';
import {discretize, highestDensity} from './inference-math.mjs?v=f5b5d6c1eecc';

export const currentResponseRate = 10 / 12;

export function powerPriorPosterior(weight) {
  const {a, b, mean} = betaUpdate(1, 1, 10 + 24 * weight, 2 + 16 * weight);
  const density = betaDensity(a, b);
  const cells = discretize(density, x => x, 8192);
  const interval = highestDensity(cells, 0.95)[0];
  return {a, b, mean, borrowed: 40 * weight, interval, density};
}
