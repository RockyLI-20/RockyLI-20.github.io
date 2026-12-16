// Pure statistical engine for Ch6 Explore Further (Optional):
// Double/Debiased Machine Learning (Chernozhukov et al., 2018, Econometrics Journal)
// Partially Linear Regression (PLR): Y = theta0 * D + g0(X) + eps, D = m0(X) + nu
// Compares Naive Plug-in ML (non-orthogonal, O(lambda) regularization bias) against
// Double ML (Neyman-orthogonal partialling-out + K-fold cross-fitting, O(lambda^2) bias)
// using the EXACT SAME regularized Fourier Ridge nuisance learner.

export const DML_DEFAULTS = Object.freeze({
  n: 300,
  theta0: 1.0,
  confounding: 1.5,
  lambda: 15,
  folds: 5,
  replications: 60,
  maxReplications: 100,
  harmonics: 7, // p = 1 + 2*7 = 15 Fourier features on [-2, 2]
  seed: 62068
});

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeRng(seed) {
  const u = mulberry32(seed);
  let spare = null;
  const normal = () => {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return val;
    }
    let u1 = 0;
    while (u1 <= 1e-12) u1 = u();
    const u2 = u();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    spare = r * Math.sin(theta);
    return r * Math.cos(theta);
  };
  normal.uniform = u;
  return normal;
}

function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let r = col + 1; r < n; r += 1) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = Math.abs(M[col][col]) < 1e-12 ? (M[col][col] >= 0 ? 1e-12 : -1e-12) : M[col][col];
    for (let r = col + 1; r < n; r += 1) {
      const f = M[r][col] / diag;
      for (let c = col; c <= n; c += 1) M[r][c] -= f * M[col][c];
    }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r -= 1) {
    let s = M[r][n];
    for (let c = r + 1; c < n; c += 1) s -= M[r][c] * x[c];
    const diag = Math.abs(M[r][r]) < 1e-12 ? 1e-12 : M[r][r];
    x[r] = s / diag;
  }
  return x;
}

function makeFourierFeatures(x, harmonics) {
  const p = 1 + 2 * harmonics;
  const row = new Float64Array(p);
  row[0] = 1;
  const w = Math.PI * 0.5 * x;
  for (let h = 1; h <= harmonics; h += 1) {
    row[2 * h - 1] = Math.sin(h * w);
    row[2 * h] = Math.cos(h * w);
  }
  return row;
}

function confoundingShape(x) {
  return Math.sin(0.5 * Math.PI * x) + 0.5 * Math.cos(Math.PI * x);
}

/**
 * Pre-generate deterministic standardized datasets so sliding confounding, lambda, or K
 * smoothly updates coupled replications with zero flicker.
 */
export function generateDmlPool({
  maxReplications = DML_DEFAULTS.maxReplications,
  n = DML_DEFAULTS.n,
  harmonics = DML_DEFAULTS.harmonics,
  seed = DML_DEFAULTS.seed
} = {}) {
  const rng = makeRng(seed);
  const p = 1 + 2 * harmonics;
  const reps = [];
  for (let r = 0; r < maxReplications; r += 1) {
    const x = new Float64Array(n);
    const baseConf = new Float64Array(n);
    const nu = new Float64Array(n);
    const eps = new Float64Array(n);
    const phi = new Array(n);
    for (let i = 0; i < n; i += 1) {
      const xi = -2 + 4 * rng.uniform();
      x[i] = xi;
      baseConf[i] = confoundingShape(xi);
      nu[i] = rng();
      eps[i] = rng();
      phi[i] = makeFourierFeatures(xi, harmonics);
    }
    reps.push({x, baseConf, nu, eps, phi});
  }
  return {n, p, maxReplications, reps};
}

function fitRidge(phi, y, indices, p, lambda) {
  const A = Array.from({length: p}, () => new Float64Array(p));
  const b = new Float64Array(p);
  for (let idx = 0; idx < indices.length; idx += 1) {
    const i = indices[idx];
    const row = phi[i];
    const yi = y[i];
    for (let j = 0; j < p; j += 1) {
      b[j] += row[j] * yi;
      for (let k = j; k < p; k += 1) A[j][k] += row[j] * row[k];
    }
  }
  for (let j = 0; j < p; j += 1) {
    for (let k = 0; k < j; k += 1) A[j][k] = A[k][j];
    A[j][j] += j === 0 ? 1e-6 : Math.max(1e-6, lambda);
  }
  return solveLinearSystem(A, b);
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
}

/**
 * 1. Naive Plug-in ML (Chernozhukov et al., 2018, Eq. 1.2):
 *    Estimates g_hat(X) with regularized Ridge(lambda) on auxiliary half-sample,
 *    then plugs into non-orthogonal score: theta_hat = sum(D_i (Y_i - g_hat(X_i))) / sum(D_i^2).
 */
function fitNaivePlugin(phi, d, y, p, lambda, theta0) {
  const n = d.length;
  const half = n >> 1;
  const A = Array.from({length: p + 1}, () => new Float64Array(p + 1));
  const b = new Float64Array(p + 1);
  for (let i = 0; i < half; i += 1) {
    const di = d[i];
    const yi = y[i];
    const row = phi[i];
    b[0] += di * yi;
    A[0][0] += di * di;
    for (let j = 0; j < p; j += 1) {
      b[j + 1] += row[j] * yi;
      A[0][j + 1] += di * row[j];
      for (let k = j; k < p; k += 1) A[j + 1][k + 1] += row[j] * row[k];
    }
  }
  for (let j = 0; j <= p; j += 1) {
    for (let k = 0; k < j; k += 1) A[j][k] = A[k][j];
    if (j >= 2) A[j][j] += Math.max(1e-6, lambda);
    else A[j][j] += 1e-6;
  }
  const joint = solveLinearSystem(A, b);
  const gBeta = joint.slice(1);

  let num = 0;
  let den = 0;
  for (let i = half; i < n; i += 1) {
    const gHat = dot(phi[i], gBeta);
    num += d[i] * (y[i] - gHat);
    den += d[i] * d[i];
  }
  const theta = num / Math.max(1e-12, den);
  let ss = 0;
  for (let i = half; i < n; i += 1) {
    const resid = y[i] - theta * d[i] - dot(phi[i], gBeta);
    ss += d[i] * d[i] * resid * resid;
  }
  const se = Math.sqrt(ss) / Math.max(1e-12, den);
  const covered = Math.abs(theta - theta0) <= 1.959964 * se;
  return {theta, se, covered};
}

/**
 * 2. Double/Debiased ML (Chernozhukov et al., 2018):
 *    Neyman-orthogonal partialling-out score with K-fold cross-fitting using the EXACT SAME Ridge(lambda).
 */
function fitDoubleMl(phi, d, y, p, lambda, folds, theta0, collectResiduals = false) {
  const n = d.length;
  const K = Math.max(2, Math.min(5, Math.round(folds)));
  const dTil = new Float64Array(n);
  const yTil = new Float64Array(n);

  let num = 0;
  let den = 0;
  for (let f = 0; f < K; f += 1) {
    const train = [];
    const test = [];
    for (let i = 0; i < n; i += 1) {
      if (i % K === f) test.push(i);
      else train.push(i);
    }
    const betaM = fitRidge(phi, d, train, p, lambda);
    const betaL = fitRidge(phi, y, train, p, lambda);
    for (let t = 0; t < test.length; t += 1) {
      const i = test[t];
      const dt = d[i] - dot(phi[i], betaM);
      const yt = y[i] - dot(phi[i], betaL);
      dTil[i] = dt;
      yTil[i] = yt;
      num += dt * yt;
      den += dt * dt;
    }
  }
  const theta = num / Math.max(1e-12, den);
  let ss = 0;
  for (let i = 0; i < n; i += 1) {
    const resid = yTil[i] - theta * dTil[i];
    ss += dTil[i] * dTil[i] * resid * resid;
  }
  const se = Math.sqrt(ss) / Math.max(1e-12, den);
  const covered = Math.abs(theta - theta0) <= 1.959964 * se;
  return collectResiduals ? {theta, se, covered, dTil, yTil} : {theta, se, covered};
}

export function simulateDmlReplications(
  pool,
  {
    confounding = DML_DEFAULTS.confounding,
    lambda = DML_DEFAULTS.lambda,
    folds = DML_DEFAULTS.folds,
    replications = DML_DEFAULTS.replications
  } = {}
) {
  const count = Math.max(1, Math.min(pool.maxReplications, Math.round(replications)));
  const n = pool.n;
  const p = pool.p;
  const theta0 = DML_DEFAULTS.theta0;
  const fits = [];

  for (let r = 0; r < count; r += 1) {
    const rep = pool.reps[r];
    const d = new Float64Array(n);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      const cVal = confounding * rep.baseConf[i];
      d[i] = cVal + rep.nu[i];
      y[i] = theta0 * d[i] + cVal + rep.eps[i];
    }
    const naive = fitNaivePlugin(rep.phi, d, y, p, lambda, theta0);
    // Keep residuals on every replication for clean live scatter syncing (subsampled to 120 pts for snappy draw)
    const dmlFull = fitDoubleMl(rep.phi, d, y, p, lambda, folds, theta0, true);
    const sampleN = Math.min(120, n);
    const rawPts = new Array(sampleN);
    const resPts = new Array(sampleN);
    for (let i = 0; i < sampleN; i += 1) {
      rawPts[i] = {d: d[i], y: y[i]};
      resPts[i] = {d: dmlFull.dTil[i], y: dmlFull.yTil[i]};
    }
    fits.push({
      rep: r + 1,
      naive,
      dml: {theta: dmlFull.theta, se: dmlFull.se, covered: dmlFull.covered},
      rawPts,
      resPts
    });
  }

  return {
    n,
    theta0,
    confounding,
    lambda,
    folds,
    fits
  };
}
