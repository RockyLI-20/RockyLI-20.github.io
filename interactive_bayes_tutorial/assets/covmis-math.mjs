import {logistic} from './core-math.mjs?v=caf2cd47c3e8';
import {calibrateLogisticIntercept} from './missing-math.mjs?v=caf2cd47c3e8';

export const COVMIS_DEFAULTS = Object.freeze({
  n: 150,
  rate: 0.5,
  rho: 0.5,
  replications: 30,
  maxReplications: 60,
  beta0: 1.0,
  beta1: 1.5,
  sigma: 1.5,
  marSlope: 1.5,
  sweeps: 50,
  burnIn: 20,
  seed: 620755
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

function sampleNormal(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function sampleGamma(shape, rng) {
  if (shape < 1) {
    const u = Math.max(1e-12, rng());
    return sampleGamma(shape + 1, rng) * Math.pow(u, 1 / shape);
  }
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x;
    let v;
    do {
      x = sampleNormal(rng);
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = rng();
    const x2 = x * x;
    if (u < 1 - 0.0331 * x2 * x2) return d * v;
    if (Math.log(Math.max(1e-12, u)) < 0.5 * x2 + d * (1 - v + Math.log(v))) return d * v;
  }
}

export function fitSimpleOls(xs, ys) {
  const n = xs.length;
  if (n < 2) return {intercept: n === 1 ? ys[0] : 0, slope: 0, meanX: n === 1 ? xs[0] : 0, sigma2: 1};
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i += 1) {
    sx += xs[i];
    sy += ys[i];
  }
  const mx = sx / n;
  const my = sy / n;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = xs[i] - mx;
    sxx += dx * dx;
    sxy += dx * (ys[i] - my);
  }
  const slope = sxx > 1e-12 ? sxy / sxx : 0;
  const intercept = my - slope * mx;
  let rss = 0;
  for (let i = 0; i < n; i += 1) {
    const err = ys[i] - (intercept + slope * xs[i]);
    rss += err * err;
  }
  const sigma2 = n > 2 ? rss / (n - 2) : 1;
  return {intercept, slope, meanX: mx, sigma2};
}

export function generateCovMisPool(options = {}) {
  const cfg = {...COVMIS_DEFAULTS, ...options};
  const rng = mulberry32(cfg.seed);
  const drawOne = () => Array.from({length: cfg.n}, (_, id) => ({
    id,
    x2: sampleNormal(rng),
    eta: sampleNormal(rng),
    eps: sampleNormal(rng),
    uMis: rng()
  }));
  const rawSets = Array.from({length: cfg.maxReplications}, drawOne);
  return {rawSets, config: cfg};
}

export function materializeCovMisSet(raw, config, {rate = config.rate, rho = config.rho} = {}) {
  const clampedRate = Math.max(0, Math.min(0.75, rate));
  const clampedRho = Math.max(0, Math.min(0.95, rho));
  const tau = Math.sqrt(Math.max(1e-6, 1 - clampedRho * clampedRho));

  const rows = raw.map(r => {
    const x1 = clampedRho * r.x2 + tau * r.eta;
    const y = config.beta0 + config.beta1 * x1 + config.sigma * r.eps;
    return {...r, x1, y};
  });

  const fullOls = fitSimpleOls(rows.map(r => r.x1), rows.map(r => r.y));
  const observedIdx = [];
  const missingIdx = [];

  if (clampedRate === 0) {
    for (let i = 0; i < rows.length; i += 1) observedIdx.push(i);
  } else {
    const scores = rows.map(r => r.y - config.beta0);
    const aR = calibrateLogisticIntercept(scores, config.marSlope, clampedRate);
    for (let i = 0; i < rows.length; i += 1) {
      const pMis = logistic(aR + config.marSlope * scores[i]);
      if (rows[i].uMis < pMis) missingIdx.push(i);
      else observedIdx.push(i);
    }
  }

  const obsSet = new Set(observedIdx);
  const obsX1 = observedIdx.map(i => rows[i].x1);
  const obsY = observedIdx.map(i => rows[i].y);
  const completeCase = fitSimpleOls(obsX1, obsY);
  const meanX1Obs = completeCase.meanX;

  const meanImpX1 = rows.map((r, i) => (obsSet.has(i) ? r.x1 : meanX1Obs));
  const meanImputation = fitSimpleOls(meanImpX1, rows.map(r => r.y));

  return {
    rows,
    observedIdx,
    missingIdx,
    nTotal: rows.length,
    nObserved: observedIdx.length,
    nMissing: missingIdx.length,
    observedRate: missingIdx.length / rows.length,
    meanX1Obs,
    fullOls,
    completeCase,
    meanImputation,
    xDomain: [-3.5, 3.5],
    yDomain: [-6, 9],
    rate: clampedRate,
    rho: clampedRho,
    config
  };
}

function sampleBivariateRegression(xs, ys, s2, rng, priorVar = 25, a0 = 2, b0Prior = 1) {
  const n = xs.length;
  const invS2 = 1 / s2;
  const pPrec = 1 / priorVar;
  let sx = 0;
  let sxx = 0;
  let sy = 0;
  let sxy = 0;
  for (let i = 0; i < n; i += 1) {
    const x = xs[i];
    const y = ys[i];
    sx += x;
    sxx += x * x;
    sy += y;
    sxy += x * y;
  }
  const p00 = pPrec + n * invS2;
  const p01 = sx * invS2;
  const p11 = pPrec + sxx * invS2;
  const r0 = sy * invS2;
  const r1 = sxy * invS2;

  const l00 = Math.sqrt(Math.max(1e-12, p00));
  const l10 = p01 / l00;
  const l11 = Math.sqrt(Math.max(1e-12, p11 - l10 * l10));

  const u0 = r0 / l00;
  const u1 = (r1 - l10 * u0) / l11;
  const m1 = u1 / l11;
  const m0 = (u0 - l10 * m1) / l00;

  const z0 = sampleNormal(rng);
  const z1 = sampleNormal(rng);
  const e1 = z1 / l11;
  const e0 = (z0 - l10 * e1) / l00;

  const intercept = m0 + e0;
  const slope = m1 + e1;

  let rss = 0;
  for (let i = 0; i < n; i += 1) {
    const err = ys[i] - (intercept + slope * xs[i]);
    rss += err * err;
  }
  const nextS2 = (b0Prior + 0.5 * rss) / sampleGamma(a0 + 0.5 * n, rng);
  return {intercept, slope, s2: nextS2};
}

/**
 * Fit the Joint Bayesian Model p(Y | X_1, β, σ²) · p(X_1 | X_2, γ, τ²) via exact conjugate Gibbs.
 * Returns posterior mean (intercept, slope) and per-observation posterior mean & 95% horizontal CI
 * for every missing X_{i1,mis} (computed analytically via Rao-Blackwellized posterior variance).
 */
export function fitCovMisJointBayes(data, options = {}) {
  const {rows, observedIdx, missingIdx, meanX1Obs, completeCase} = data;
  if (missingIdx.length === 0) {
    return {
      intercept: completeCase.intercept,
      slope: completeCase.slope,
      imputed: [],
      impRmse: 0,
      meanCiWidth: 0
    };
  }

  const sweeps = options.sweeps ?? data.config.sweeps;
  const burnIn = options.burnIn ?? data.config.burnIn;
  const seed = options.seed ?? 620677;
  const rng = mulberry32(seed);

  const ys = rows.map(r => r.y);
  const x2s = rows.map(r => r.x2);
  const x1Work = rows.map(r => r.x1);
  for (const idx of missingIdx) x1Work[idx] = meanX1Obs;

  let beta0 = completeCase.intercept;
  let beta1 = completeCase.slope;
  let sigma2 = Math.max(0.25, completeCase.sigma2);

  const obsCovFit = fitSimpleOls(
    observedIdx.map(i => rows[i].x2),
    observedIdx.map(i => rows[i].x1)
  );
  let gamma0 = obsCovFit.intercept;
  let gamma1 = obsCovFit.slope;
  let tau2 = Math.max(0.25, obsCovFit.sigma2);

  const mCount = missingIdx.length;
  let b0Sum = 0;
  let b1Sum = 0;
  const meanSum = new Float64Array(mCount);
  const meanSqSum = new Float64Array(mCount);
  const condVarSum = new Float64Array(mCount);
  let kept = 0;

  for (let s = 1; s <= sweeps; s += 1) {
    const postPrec = (beta1 * beta1) / sigma2 + 1 / tau2;
    const postVar = 1 / postPrec;
    const postSd = Math.sqrt(postVar);

    for (let m = 0; m < mCount; m += 1) {
      const idx = missingIdx[m];
      const priorMean = gamma0 + gamma1 * x2s[idx];
      const postMean = postVar * ((beta1 * (ys[idx] - beta0)) / sigma2 + priorMean / tau2);
      x1Work[idx] = postMean + postSd * sampleNormal(rng);
      if (s > burnIn) {
        meanSum[m] += postMean;
        meanSqSum[m] += postMean * postMean;
        condVarSum[m] += postVar;
      }
    }

    const out = sampleBivariateRegression(x1Work, ys, sigma2, rng);
    beta0 = out.intercept;
    beta1 = out.slope;
    sigma2 = out.s2;

    const cov = sampleBivariateRegression(x2s, x1Work, tau2, rng);
    gamma0 = cov.intercept;
    gamma1 = cov.slope;
    tau2 = cov.s2;

    if (s > burnIn) {
      b0Sum += beta0;
      b1Sum += beta1;
      kept += 1;
    }
  }

  const intercept = b0Sum / kept;
  const slope = b1Sum / kept;
  const imputed = new Array(mCount);
  let ssErr = 0;
  let widthSum = 0;

  for (let m = 0; m < mCount; m += 1) {
    const idx = missingIdx[m];
    const mean = meanSum[m] / kept;
    // Law of total variance: Var(X_mis | data) = E[Var(X_mis | θ)] + Var(E[X_mis | θ])
    const betweenVar = Math.max(0, meanSqSum[m] / kept - mean * mean);
    const totalSd = Math.sqrt(condVarSum[m] / kept + betweenVar);
    const lo = mean - 1.96 * totalSd;
    const hi = mean + 1.96 * totalSd;
    const xTrue = rows[idx].x1;
    ssErr += (mean - xTrue) ** 2;
    widthSum += hi - lo;
    imputed[m] = {
      id: rows[idx].id,
      y: rows[idx].y,
      xMean: mean,
      xLo: lo,
      xHi: hi,
      xTrue
    };
  }

  return {
    intercept,
    slope,
    imputed,
    impRmse: Math.sqrt(ssErr / mCount),
    meanCiWidth: widthSum / mCount
  };
}

export function simulateCovMisReplications(pool, {rate, rho, replications}) {
  const count = Math.min(replications, pool.rawSets.length);
  const fits = new Array(count);
  let display = null;

  for (let r = 0; r < count; r += 1) {
    const data = materializeCovMisSet(pool.rawSets[r], pool.config, {rate, rho});
    const bayes = fitCovMisJointBayes(data, {seed: 620700 + r * 31});
    if (r === 0) display = {data, bayes};
    fits[r] = {
      cc: {intercept: data.completeCase.intercept, slope: data.completeCase.slope},
      mean: {intercept: data.meanImputation.intercept, slope: data.meanImputation.slope},
      bayes: {
        intercept: bayes.intercept,
        slope: bayes.slope,
        impRmse: bayes.impRmse,
        meanCiWidth: bayes.meanCiWidth
      }
    };
  }

  return {display, fits, rate, rho, config: pool.config};
}
