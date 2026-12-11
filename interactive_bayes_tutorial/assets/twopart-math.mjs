import {logistic} from './core-math.mjs?v=b2dea509b014';

export const twoPartDomain = [-3, 3];
export const twoPartBeta1 = 1.4; // Part 1 logistic slope for P(Y > 0 | x)
export const twoPartAlpha2 = 1.1; // Part 2 log-normal intercept
export const twoPartBeta2 = 0.45; // Part 2 log-normal slope
export const twoPartSigma = 0.5;  // Part 2 log-normal residual SD

export function part1Alpha(zeroRate) {
  if (zeroRate <= 0) return Infinity;
  if (zeroRate >= 1) return -Infinity;
  const p0 = 1 - zeroRate;
  return Math.log(p0 / (1 - p0));
}

export function truePart1Prob(x, zeroRate) {
  if (zeroRate <= 0) return 1;
  return logistic(part1Alpha(zeroRate) + twoPartBeta1 * x);
}

export function trueLogPositiveMean(x) {
  return twoPartAlpha2 + twoPartBeta2 * x;
}

export function trueOverallMean(x, zeroRate) {
  const pPos = truePart1Prob(x, zeroRate);
  const posMean = Math.exp(twoPartAlpha2 + twoPartBeta2 * x + 0.5 * twoPartSigma * twoPartSigma);
  return pPos * posMean;
}

export function drawTwoPartFromRaw(raw, zeroRate) {
  return raw.map(({x, u, z}) => {
    const pPos = truePart1Prob(x, zeroRate);
    if (u >= pPos) return {x, y: 0, positive: 0};
    const logY = twoPartAlpha2 + twoPartBeta2 * x + twoPartSigma * z;
    return {x, y: Math.exp(logY), logY, positive: 1};
  });
}

function fitLinearOls(pairs) {
  const n = pairs.length;
  if (n < 2) {
    const m = n === 1 ? pairs[0].y : 0;
    return {a: m, b: 0, sigma2: 0.25};
  }
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (const {x, y} of pairs) {
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  const mx = sx / n;
  const my = sy / n;
  const denom = Math.max(1e-12, sxx - n * mx * mx);
  const b = (sxy - n * mx * my) / denom;
  const a = my - b * mx;
  let rss = 0;
  for (const {x, y} of pairs) {
    const r = y - (a + b * x);
    rss += r * r;
  }
  const sigma2 = n > 2 ? rss / (n - 2) : 0.25;
  return {a, b, sigma2};
}

export function fitSinglePartOls(data) {
  const {a, b} = fitLinearOls(data);
  return {
    a,
    b,
    predictMean: x => a + b * x
  };
}

// Regularized Newton-Raphson for Part 1 Logistic: logit P(R = 1 | x) = a1 + b1 * x, N(0, 5^2) prior.
function fitLogisticPart1(data) {
  const allPos = data.every(d => d.positive === 1);
  if (allPos) return {a1: Infinity, b1: 0, predictProb: () => 1};
  const allZero = data.every(d => d.positive === 0);
  if (allZero) return {a1: -Infinity, b1: 0, predictProb: () => 0};

  const priorPrec = 1 / 25;
  let a1 = 0;
  let b1 = 0;
  for (let iter = 0; iter < 30; iter += 1) {
    let g0 = priorPrec * a1;
    let g1 = priorPrec * b1;
    let h00 = priorPrec;
    let h01 = 0;
    let h11 = priorPrec;
    for (const {x, positive} of data) {
      const p = logistic(a1 + b1 * x);
      const diff = p - positive;
      const w = p * (1 - p);
      g0 += diff;
      g1 += diff * x;
      h00 += w;
      h01 += w * x;
      h11 += w * x * x;
    }
    const det = Math.max(1e-12, h00 * h11 - h01 * h01);
    const da = (h11 * g0 - h01 * g1) / det;
    const db = (h00 * g1 - h01 * g0) / det;
    a1 -= da;
    b1 -= db;
    if (Math.max(Math.abs(da), Math.abs(db)) < 1e-7) break;
  }
  return {
    a1,
    b1,
    predictProb: x => logistic(a1 + b1 * x)
  };
}

// Two-Part Model (STAT 6206 Ch4 §4.3, Eq. 4.20-4.22):
// Part 1: Logistic regression for R_i = I(Y_i > 0)
// Part 2: Normal linear regression on log(Y_i) | (Y_i > 0)
export function fitTwoPartModel(data) {
  const part1 = fitLogisticPart1(data);
  const positives = data.filter(d => d.positive === 1).map(({x, y}) => ({x, y: Math.log(y)}));
  const part2 = fitLinearOls(positives);
  const halfVar = 0.5 * Math.min(2, part2.sigma2);
  return {
    part1,
    part2,
    predictProb: part1.predictProb,
    predictLogPosMean: x => part2.a + part2.b * x,
    predictMean: x => part1.predictProb(x) * Math.exp(part2.a + part2.b * x + halfVar)
  };
}

export function testRmse(rows, predictMean) {
  const mse = rows.reduce((sum, {x, y}) => sum + (y - predictMean(x)) ** 2, 0) / rows.length;
  return Math.sqrt(mse);
}
