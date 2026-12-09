import {dot, logistic, softplus as log1pExp} from './core-math.mjs?v=80707faa0a4e';
import {choleskySolver} from './inference-math.mjs?v=80707faa0a4e';

const precision = 1 / 25;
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
    addCurvature(gram, [1, -1, 0], scoreGap * (1 + gapScore));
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

// General J-level Cumulative Logit vs Multinomial Logit (both reduce to Binary Logistic at J = 2).
export const severeThreshold = 2.0;

export function ordinalCutpoints(levels) {
  if (levels <= 2) return [severeThreshold];
  const low = -1.5;
  const k = levels - 1;
  return Array.from({length: k}, (_, i) => low + (severeThreshold - low) * (i / (k - 1)));
}

export function ordinalProbabilities(x, cuts, beta) {
  const k = cuts.length;
  const cum = cuts.map(a => logistic(a - beta * x));
  const probs = new Array(k + 1);
  probs[0] = cum[0];
  for (let j = 1; j < k; j += 1) probs[j] = cum[j] - cum[j - 1];
  probs[k] = 1 - cum[k - 1];
  return probs.map(p => Math.max(1e-15, p));
}

function solveBFGS(dim, objGrad, init) {
  let x = init.slice();
  let {f, g} = objGrad(x);
  let H = Array.from({length: dim}, (_, i) => Array.from({length: dim}, (_, j) => (i === j ? 1 : 0)));
  for (let it = 0; it < 150; it += 1) {
    if (Math.max(...g.map(Math.abs)) < 1e-7) break;
    const d = H.map(row => -dot(row, g));
    let dg = dot(d, g);
    if (dg >= 0) {
      H = Array.from({length: dim}, (_, i) => Array.from({length: dim}, (_, j) => (i === j ? 1 : 0)));
      for (let i = 0; i < dim; i += 1) d[i] = -g[i];
      dg = dot(d, g);
    }
    let step = 1;
    let xn;
    let next;
    while (step > 1e-8) {
      xn = x.map((v, i) => v + step * d[i]);
      next = objGrad(xn);
      if (Number.isFinite(next.f) && next.f <= f + 1e-4 * step * dg) break;
      step *= 0.5;
    }
    if (step <= 1e-8) break;
    const s = xn.map((v, i) => v - x[i]);
    const y = next.g.map((v, i) => v - g[i]);
    const sy = dot(s, y);
    if (sy > 1e-12) {
      const Hy = H.map(row => dot(row, y));
      const yHy = dot(y, Hy);
      for (let i = 0; i < dim; i += 1) {
        for (let j = 0; j < dim; j += 1) {
          H[i][j] += ((sy + yHy) * s[i] * s[j]) / (sy * sy) - (Hy[i] * s[j] + s[i] * Hy[j]) / sy;
        }
      }
    }
    x = xn;
    f = next.f;
    g = next.g;
  }
  return x;
}

const clampLogit = p => {
  const c = Math.max(1e-5, Math.min(1 - 1e-5, p));
  return Math.log(c / (1 - c));
};

export function fitCumulativeLogit(data, levels) {
  const k = levels - 1;
  const decode = p => {
    const cuts = [p[0]];
    const gaps = [];
    for (let j = 1; j < k; j += 1) {
      const gap = Math.exp(Math.max(-10, Math.min(10, p[j])));
      gaps.push(gap);
      cuts.push(cuts[j - 1] + gap);
    }
    return {cuts, gaps, beta: p[k]};
  };
  const objGrad = p => {
    const {cuts, gaps, beta} = decode(p);
    let f = 0.5 * precision * (cuts.reduce((s, a) => s + a * a, 0) + beta * beta);
    const dCut = cuts.map(a => precision * a);
    let dBeta = precision * beta;
    for (const {x, y} of data) {
      const cHi = y < k ? logistic(cuts[y] - beta * x) : 1;
      const cLo = y > 0 ? logistic(cuts[y - 1] - beta * x) : 0;
      const prob = Math.max(1e-15, cHi - cLo);
      f -= Math.log(prob);
      const dHi = y < k ? cHi * (1 - cHi) : 0;
      const dLo = y > 0 ? cLo * (1 - cLo) : 0;
      if (y < k) dCut[y] -= dHi / prob;
      if (y > 0) dCut[y - 1] += dLo / prob;
      dBeta -= (-x * dHi + x * dLo) / prob;
    }
    const g = new Array(k + 1).fill(0);
    let suffix = 0;
    for (let m = k - 1; m >= 0; m -= 1) {
      suffix += dCut[m];
      if (m === 0) g[0] = suffix;
      else g[m] = suffix * gaps[m - 1] + 0.02 * p[m];
    }
    for (let j = 1; j < k; j += 1) f += 0.01 * p[j] * p[j];
    g[k] = dBeta;
    return {f, g};
  };
  const opt = solveBFGS(k + 1, objGrad, new Array(k + 1).fill(0));
  const {cuts, beta} = decode(opt);
  const topCut = cuts[k - 1];
  return {
    cuts,
    topCut,
    beta,
    predict: x => ordinalProbabilities(x, cuts, beta),
    severeProb: x => logistic(beta * x - topCut),
    severeLogit: x => beta * x - topCut,
    logLikelihood: rows => rows.reduce((sum, {x, y}) => sum + Math.log(ordinalProbabilities(x, cuts, beta)[y]), 0)
  };
}

export function fitMultinomialLogit(data, levels) {
  const k = levels - 1;
  const logProbs = (x, p) => {
    const logits = [0];
    for (let j = 0; j < k; j += 1) logits.push(p[2 * j] + p[2 * j + 1] * x);
    const max = Math.max(...logits);
    const lse = max + Math.log(logits.reduce((s, v) => s + Math.exp(v - max), 0));
    return logits.map(v => v - lse);
  };
  const objGrad = p => {
    let f = 0.5 * precision * dot(p, p);
    const g = p.map(v => precision * v);
    for (const {x, y} of data) {
      const lp = logProbs(x, p);
      f -= lp[y];
      for (let j = 0; j < k; j += 1) {
        const diff = Math.exp(lp[j + 1]) - (y === j + 1 ? 1 : 0);
        g[2 * j] += diff;
        g[2 * j + 1] += diff * x;
      }
    }
    return {f, g};
  };
  const params = solveBFGS(2 * k, objGrad, new Array(2 * k).fill(0));
  const predict = x => logProbs(x, params).map(Math.exp);
  return {
    params,
    predict,
    severeProb: x => predict(x)[k],
    severeLogit: x => clampLogit(predict(x)[k]),
    logLikelihood: rows => rows.reduce((sum, {x, y}) => sum + logProbs(x, params)[y], 0)
  };
}
