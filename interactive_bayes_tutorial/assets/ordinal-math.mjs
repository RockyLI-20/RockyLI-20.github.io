import {choleskySolver} from './inference-math.mjs?v=cac5f4cf0ba4';

const precision = 1 / 25;
const log1pExp = x => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));
const logistic = x => 1 / (1 + Math.exp(-x));
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
const cutpointLoss = gap => -Math.log(-Math.expm1(-gap));

function cumulativeLogs(x, [lower, upper, beta], gapLoss = cutpointLoss(upper - lower)) {
  const low = lower - beta * x;
  const high = upper - beta * x;
  return [-log1pExp(-low), -log1pExp(-high) - log1pExp(low) - gapLoss, -log1pExp(high)];
}

function categoryLogs(x, [a1, b1, a2, b2]) {
  const medium = a1 + b1 * x;
  const severe = a2 + b2 * x;
  const max = Math.max(0, medium, severe);
  const logTotal = max + Math.log(Math.exp(-max) + Math.exp(medium - max) + Math.exp(severe - max));
  return [-logTotal, medium - logTotal, severe - logTotal];
}

function addCurvature(gram, row, weight) {
  for (let j = 0; j < row.length; j += 1) {
    for (let k = 0; k <= j; k += 1) gram[j][k] += weight * row[j] * row[k];
  }
}

function cumulativeLoss(data, params, gradient, gram) {
  const [lower, upper, beta] = params;
  const gap = upper - lower;
  if (gap <= 0) return Infinity;
  const gapLoss = cutpointLoss(gap);
  const gapScore = 1 / Math.expm1(gap);
  let loss = precision * (dot(params, params) / 2 + gapLoss);
  // The gap penalty keeps both cutpoints distinct even with no moderate outcomes.
  if (gradient) {
    gradient[0] += precision * gapScore;
    gradient[1] -= precision * gapScore;
    addCurvature(gram, [1, -1, 0], precision * gapScore * (1 + gapScore));
  }
  for (const {x, y} of data) {
    loss -= cumulativeLogs(x, params, gapLoss)[y];
    if (!gradient) continue;
    const low = lower - beta * x;
    const high = upper - beta * x;
    const pLow = logistic(low);
    const pHigh = logistic(high);
    const qLow = logistic(-low);
    const qHigh = logistic(-high);
    const scoreLow = y === 0 ? -qLow : y === 1 ? pLow : 0;
    const scoreHigh = y === 2 ? pHigh : y === 1 ? -qHigh : 0;
    const scoreGap = y === 1 ? gapScore : 0;
    gradient[0] += scoreLow + scoreGap;
    gradient[1] += scoreHigh - scoreGap;
    gradient[2] -= x * (scoreLow + scoreHigh);
    if (y !== 2) addCurvature(gram, [1, 0, -x], pLow * qLow);
    if (y !== 0) addCurvature(gram, [0, 1, -x], pHigh * qHigh);
    addCurvature(gram, [1, -1, 0], scoreGap * (1 + scoreGap));
  }
  return loss;
}

function categoryLoss(data, params, gradient, gram) {
  let loss = precision * dot(params, params) / 2;
  for (const {x, y} of data) {
    const logs = categoryLogs(x, params);
    loss -= logs[y];
    if (!gradient) continue;
    const [mild, moderate, severe] = logs.map(Math.exp);
    const scoreModerate = moderate - Number(y === 1);
    const scoreSevere = severe - Number(y === 2);
    gradient[0] += scoreModerate;
    gradient[1] += x * scoreModerate;
    gradient[2] += scoreSevere;
    gradient[3] += x * scoreSevere;
    addCurvature(gram, [1, x, 0, 0], mild * moderate);
    addCurvature(gram, [0, 0, 1, x], mild * severe);
    addCurvature(gram, [1, x, -1, -x], moderate * severe);
  }
  return loss;
}

function fit(data, start, loss) {
  let params = start;
  for (let iteration = 0; iteration < 60; iteration += 1) {
    const gradient = params.map(value => precision * value);
    const gram = params.map(() => params.map(() => 0));
    const currentLoss = loss(data, params, gradient, gram);
    const step = choleskySolver(gram, precision).solve(gradient);
    const decrement = dot(step, gradient);
    if (decrement < 1e-8) return params;
    for (let fraction = 1; fraction >= 2 ** -20; fraction /= 2) {
      const next = params.map((value, i) => value - fraction * step[i]);
      if (loss(data, next) <= currentLoss - 0.0001 * fraction * decrement) {
        params = next;
        break;
      }
    }
  }
  throw new Error('Ordinal model fit did not converge');
}

export const cumulativeProbabilities = (x, params) => cumulativeLogs(x, params).map(Math.exp);

export function ordinalFits(data) {
  return [
    {params: fit(data, [-1, 1, 0], cumulativeLoss), logProbabilities: cumulativeLogs},
    {params: fit(data, [0, 0, 0, 0], categoryLoss), logProbabilities: categoryLogs}
  ].map(({params, logProbabilities}) => ({
    params,
    predict: x => logProbabilities(x, params).map(Math.exp),
    logLikelihood: rows => rows.reduce((sum, {x, y}) => sum + logProbabilities(x, params)[y], 0)
  }));
}
