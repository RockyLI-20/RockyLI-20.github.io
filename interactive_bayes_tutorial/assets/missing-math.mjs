export const MISSING_DEFAULTS = Object.freeze({
  n: 150,
  rate: 0.4,
  beta0: 2.0,
  beta1: 1.5,
  xSd: 1.0,
  noiseSd: 1.0,
  marSlope: 2.0,
  mnarSlope: 2.0,
  seed: 3093
});

function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalDraw(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function logistic(z) {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

export function fitOls(rows) {
  const n = rows.length;
  if (n === 0) return {n: 0, intercept: NaN, slope: NaN, meanX: NaN, meanY: NaN};
  let sumX = 0;
  let sumY = 0;
  for (const r of rows) {
    sumX += r.x;
    sumY += r.y;
  }
  const meanX = sumX / n;
  const meanY = sumY / n;
  let sxx = 0;
  let sxy = 0;
  for (const r of rows) {
    const dx = r.x - meanX;
    sxx += dx * dx;
    sxy += dx * (r.y - meanY);
  }
  const slope = sxx > 1e-12 ? sxy / sxx : 0;
  const intercept = meanY - slope * meanX;
  return {n, intercept, slope, meanX, meanY};
}

export function generateCompleteData(options = {}) {
  const cfg = {...MISSING_DEFAULTS, ...options};
  const rng = mulberry32(cfg.seed);
  const rows = [];
  for (let i = 0; i < cfg.n; i++) {
    const x = cfg.xSd * normalDraw(rng);
    const y = cfg.beta0 + cfg.beta1 * x + cfg.noiseSd * normalDraw(rng);
    rows.push({
      id: i,
      x,
      y,
      uMcar: rng(),
      uMar: rng(),
      uMnar: rng()
    });
  }
  const fullOls = fitOls(rows);
  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;
  for (const r of rows) {
    if (r.x < xMin) xMin = r.x;
    if (r.x > xMax) xMax = r.x;
    if (r.y < yMin) yMin = r.y;
    if (r.y > yMax) yMax = r.y;
  }
  return {
    rows,
    fullOls,
    xDomain: [Math.floor((xMin - 0.35) * 2) / 2, Math.ceil((xMax + 0.35) * 2) / 2],
    yDomain: [Math.floor(yMin - 0.8), Math.ceil(yMax + 0.8)],
    config: cfg
  };
}

/**
 * Find intercept `a` so that mean_i logistic(a + slope * score_i) = targetRate.
 */
export function calibrateLogisticIntercept(scores, slope, targetRate) {
  if (targetRate <= 0) return -Infinity;
  if (targetRate >= 1) return Infinity;
  let lo = -30;
  let hi = 30;
  for (let iter = 0; iter < 60; iter++) {
    const mid = 0.5 * (lo + hi);
    let sum = 0;
    for (let i = 0; i < scores.length; i++) {
      sum += logistic(mid + slope * scores[i]);
    }
    if (sum / scores.length < targetRate) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

export function applyMissingMechanism(dataset, mechanism, rate) {
  const clampedRate = Math.max(0, Math.min(0.85, rate));
  const {rows, fullOls, config} = dataset;
  const observed = [];
  const missing = [];
  let intercept = null;

  if (clampedRate === 0) {
    for (const r of rows) observed.push({...r, r: 1, pMis: 0});
  } else if (mechanism === 'mcar') {
    for (const r of rows) {
      const isMissing = r.uMcar < clampedRate;
      const item = {...r, r: isMissing ? 0 : 1, pMis: clampedRate};
      if (isMissing) missing.push(item);
      else observed.push(item);
    }
  } else if (mechanism === 'mar') {
    const scores = rows.map(r => r.x);
    intercept = calibrateLogisticIntercept(scores, config.marSlope, clampedRate);
    for (const r of rows) {
      const pMis = logistic(intercept + config.marSlope * r.x);
      const isMissing = r.uMar < pMis;
      const item = {...r, r: isMissing ? 0 : 1, pMis};
      if (isMissing) missing.push(item);
      else observed.push(item);
    }
  } else if (mechanism === 'mnar') {
    const meanY = fullOls.meanY;
    const scores = rows.map(r => r.y - meanY);
    intercept = calibrateLogisticIntercept(scores, config.mnarSlope, clampedRate);
    for (const r of rows) {
      const pMis = logistic(intercept + config.mnarSlope * (r.y - meanY));
      const isMissing = r.uMnar < pMis;
      const item = {...r, r: isMissing ? 0 : 1, pMis};
      if (isMissing) missing.push(item);
      else observed.push(item);
    }
  } else {
    throw new Error(`Unknown missing data mechanism: ${mechanism}`);
  }

  const ols = fitOls(observed);
  return {
    mechanism,
    targetRate: clampedRate,
    observed,
    missing,
    nTotal: rows.length,
    nObserved: observed.length,
    nMissing: missing.length,
    observedRate: missing.length / rows.length,
    intercept,
    ols,
    fullOls,
    slopeBias: ols.slope - fullOls.slope,
    interceptBias: ols.intercept - fullOls.intercept,
    meanYBias: ols.meanY - fullOls.meanY
  };
}
