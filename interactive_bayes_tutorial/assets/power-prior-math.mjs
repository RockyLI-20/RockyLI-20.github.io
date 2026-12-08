import {betaUpdate} from './bayes-math.mjs?v=3ee2bc8d6778';
import {discretize, highestDensity} from './inference-math.mjs?v=3ee2bc8d6778';

export const currentResponseRate = 10 / 12;

export function powerPriorPosterior(weight) {
  const {a, b, mean} = betaUpdate(1, 1, 10 + 24 * weight, 2 + 16 * weight);
  // Discounting creates fractional shapes. Normalize the beta kernel on the same grid used for the HPD interval.
  const kernel = x => x ** (a - 1) * (1 - x) ** (b - 1);
  const cells = discretize(kernel, x => x, 8192);
  const normalizer = cells.reduce((sum, {height, lo, hi}) => sum + height * (hi - lo), 0);
  const interval = highestDensity(cells, 0.95)[0];
  return {a, b, mean, borrowed: 40 * weight, interval, density: x => kernel(x) / normalizer};
}
