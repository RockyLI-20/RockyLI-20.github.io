import {choleskySolver} from './inference-math.mjs?v=3ee2bc8d6778';

export const noiseSd = 1.0;
export const signalSd = 3;
export const lengthScale = 1.0;
export const trueMean = (x, beta) => beta * Math.sin(x) + 0.3 * x;
const noiseVariance = noiseSd ** 2;
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);

export function fitBayesianOls(data) {
  let sumX = 0;
  let sumX2 = 0;
  let sumY = 0;
  let sumXY = 0;
  for (const {x, y} of data) {
    sumX += x;
    sumX2 += x * x;
    sumY += y;
    sumXY += x * y;
  }
  const cross = sumX / noiseVariance;
  const {solve} = choleskySolver([
    [data.length / noiseVariance + 1 / 9, cross],
    [cross, sumX2 / noiseVariance + 1]
  ], 0);
  const coefficients = solve([sumY / noiseVariance, sumXY / noiseVariance]);
  const predict = x => {
    const design = [1, x];
    return {mean: dot(design, coefficients), variance: noiseVariance + dot(design, solve(design))};
  };
  return {coefficients, predict};
}

export function fitGaussianProcess(data, ell = lengthScale) {
  const kernel = (a, b) => signalSd ** 2 * Math.exp(-0.5 * ((a - b) / ell) ** 2);
  const inputs = data.map(({x}) => x);
  const {solve} = choleskySolver(inputs.map(x => inputs.map(other => kernel(x, other))), noiseVariance);
  const weights = solve(data.map(({y}) => y));
  const predict = x => {
    const covariance = inputs.map(other => kernel(x, other));
    return {
      mean: dot(covariance, weights),
      variance: noiseVariance + Math.max(0, kernel(x, x) - dot(covariance, solve(covariance)))
    };
  };
  return {weights, predict};
}
