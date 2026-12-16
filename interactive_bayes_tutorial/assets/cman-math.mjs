// Conditional Mediation Adversarial Network (CMAN / GAMN) engine
// Zhang, Lin, Song & Ning (2023), Knowledge-Based Systems 282, 111117
// Two coupled CGAN blocks:
//   Mediator block: G_M(Z_M, T, X) <-> D_M(M, T, X)
//   Outcome  block: G_Y(Z_Y, T, X, M) <-> D_Y(Y, M, T, X)

export const CMAN_DEFAULTS = Object.freeze({
  complexity: 1.0,
  nNoiseDraws: 100,
  nTrain: 800,
  nTest: 200,
  totalSteps: 500,
  minSteps: 200,
  maxSteps: 800,
  stepChunk: 25,
  batchSize: 40,
  zDim: 2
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

function makeNormal(rng) {
  let spare = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    while (u <= 1e-12) u = rng();
    const v = rng();
    const r = Math.sqrt(-2 * Math.log(u));
    const th = 2 * Math.PI * v;
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
}

function sigmoid(x) {
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1 / (1 + e);
  }
  const e = Math.exp(x);
  return e / (1 + e);
}

// Unit-variance, zero-mean noise: Gaussian at kappa=0, right-skewed as kappa increases
function sampleSkewNoise(kappa, rng, normal) {
  const g = normal();
  if (kappa <= 1e-8) return g;
  const u = Math.max(1e-12, rng());
  const expCentered = -Math.log(u) - 1.0; // mean 0, var 1, skew +2
  const w = 0.5 * kappa;
  return (g + w * expCentered) / Math.sqrt(1 + w * w);
}

function trueMediatorMean(t, x, kappa) {
  return 1.0 * t + 0.5 * x + kappa * (1.0 * Math.tanh(1.5 * x) - 0.5 * t * Math.tanh(x));
}

function trueMediatorSd(x, kappa) {
  return 0.5 + 0.25 * kappa * Math.abs(x);
}

function trueOutcomeMean(t, m, x, kappa) {
  return 1.0 * t + 1.0 * m + 0.5 * x + kappa * (1.5 * Math.tanh(1.5 * m) - 1.5 * t * Math.tanh(m) + 1.5 * Math.sin(1.5 * x));
}

function trueOutcomeSd(t, kappa) {
  return 0.5 + 0.5 * kappa * t;
}

export function generateMediationDataset(kappa, nTrain = CMAN_DEFAULTS.nTrain, nTest = CMAN_DEFAULTS.nTest) {
  const seed = 20260830 + Math.round(kappa * 100);
  const rng = mulberry32(seed);
  const normal = makeNormal(rng);

  const sampleSplit = n => {
    const X = new Float64Array(n);
    const T = new Float64Array(n);
    const M = new Float64Array(n);
    const Y = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      const x = -2 + 4 * rng();
      const t = rng() < sigmoid(0.5 * x) ? 1 : 0;
      const m = trueMediatorMean(t, x, kappa) + trueMediatorSd(x, kappa) * sampleSkewNoise(kappa, rng, normal);
      const y = trueOutcomeMean(t, m, x, kappa) + trueOutcomeSd(t, kappa) * sampleSkewNoise(kappa, rng, normal);
      X[i] = x;
      T[i] = t;
      M[i] = m;
      Y[i] = y;
    }
    return {n, X, T, M, Y};
  };

  const train = sampleSplit(nTrain);
  const test = sampleSplit(nTest);

  // High-precision Monte Carlo truth (12,000 draws) for exact counterfactual expectations & densities
  const mcN = 12000;
  const trueY00 = new Float64Array(mcN);
  const trueY10 = new Float64Array(mcN);
  const trueY11 = new Float64Array(mcN);
  let dirSum = 0;
  let indSum = 0;
  for (let i = 0; i < mcN; i += 1) {
    const x = -2 + 4 * rng();
    const m0 = trueMediatorMean(0, x, kappa) + trueMediatorSd(x, kappa) * sampleSkewNoise(kappa, rng, normal);
    const m1 = trueMediatorMean(1, x, kappa) + trueMediatorSd(x, kappa) * sampleSkewNoise(kappa, rng, normal);
    const y00 = trueOutcomeMean(0, m0, x, kappa) + trueOutcomeSd(0, kappa) * sampleSkewNoise(kappa, rng, normal);
    const y10 = trueOutcomeMean(1, m0, x, kappa) + trueOutcomeSd(1, kappa) * sampleSkewNoise(kappa, rng, normal);
    const y11 = trueOutcomeMean(1, m1, x, kappa) + trueOutcomeSd(1, kappa) * sampleSkewNoise(kappa, rng, normal);
    trueY00[i] = y00;
    trueY10[i] = y10;
    trueY11[i] = y11;
    dirSum += y10 - y00;
    indSum += y11 - y10;
  }
  const truth = kappa <= 1e-8
    ? {direct: 1.0, indirect: 1.0, total: 2.0}
    : {direct: dirSum / mcN, indirect: indSum / mcN, total: (dirSum + indSum) / mcN};

  return {
    kappa,
    train,
    test,
    truth,
    trueCounterfactuals: {
      y00: trueY00.subarray(0, 3000),
      y10: trueY10.subarray(0, 3000),
      y11: trueY11.subarray(0, 3000)
    }
  };
}

// Small linear solver via Gauss-Jordan for OLS / Linear SEM
function solveLinear(A, b) {
  const p = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < p; col += 1) {
    let pivot = col;
    for (let r = col + 1; r < p; r += 1) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    const tmp = M[col];
    M[col] = M[pivot];
    M[pivot] = tmp;
    const div = M[col][col] || 1e-12;
    for (let c = col; c <= p; c += 1) M[col][c] /= div;
    for (let r = 0; r < p; r += 1) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= p; c += 1) M[r][c] -= factor * M[col][c];
    }
  }
  return M.map(row => row[p]);
}

function fitOls(Xmat, y) {
  const n = y.length;
  const p = Xmat[0].length;
  const XtX = Array.from({length: p}, () => new Array(p).fill(0));
  const Xty = new Array(p).fill(0);
  for (let i = 0; i < n; i += 1) {
    const row = Xmat[i];
    for (let a = 0; a < p; a += 1) {
      Xty[a] += row[a] * y[i];
      for (let b = 0; b < p; b += 1) {
        XtX[a][b] += row[a] * row[b];
      }
    }
  }
  const beta = solveLinear(XtX, Xty);
  let rss = 0;
  for (let i = 0; i < n; i += 1) {
    let pred = 0;
    for (let a = 0; a < p; a += 1) pred += Xmat[i][a] * beta[a];
    const r = y[i] - pred;
    rss += r * r;
  }
  const sigma2 = rss / Math.max(1, n - p);
  // Compute inverse (XtX)^-1 diagonal for standard errors
  const invDiag = new Array(p).fill(0);
  for (let k = 0; k < p; k += 1) {
    const e = new Array(p).fill(0);
    e[k] = 1;
    const col = solveLinear(XtX, e);
    invDiag[k] = col[k];
  }
  const se = invDiag.map(v => Math.sqrt(Math.max(0, sigma2 * v)));
  return {beta, se, sigma: Math.sqrt(sigma2)};
}

// Fit Linear SEM (Baron-Kenny / Slide p. 11 & p. 14):
//   M = b2 + a*T + gM*X + e2
//   Y = b3 + b*M + c'*T + gY*X + e3
export function fitLinearSem(dataset) {
  const {train, test} = dataset;
  const Xm = [];
  const Xy = [];
  for (let i = 0; i < train.n; i += 1) {
    Xm.push([1, train.T[i], train.X[i]]);
    Xy.push([1, train.M[i], train.T[i], train.X[i]]);
  }
  const mFit = fitOls(Xm, train.M);
  const yFit = fitOls(Xy, train.Y);

  const [b2, a, gM] = mFit.beta;
  const [b3, b, cPrime, gY] = yFit.beta;
  const seA = mFit.se[1];
  const seB = yFit.se[1];
  const seC = yFit.se[2];

  const direct = cPrime;
  const indirect = a * b;
  const total = direct + indirect;
  // Delta-method / Sobel SEs
  const seDirect = seC;
  const seIndirect = Math.sqrt(b * b * seA * seA + a * a * seB * seB);
  const seTotal = Math.sqrt(seDirect * seDirect + seIndirect * seIndirect);

  // Testing MSE on held-out test set
  let mseSum = 0;
  for (let i = 0; i < test.n; i += 1) {
    const yHat = b3 + b * test.M[i] + cPrime * test.T[i] + gY * test.X[i];
    const diff = yHat - test.Y[i];
    mseSum += diff * diff;
  }
  const testMse = mseSum / test.n;

  // Counterfactual draws from Linear SEM (Gaussian residuals)
  const rng = mulberry32(441122);
  const normal = makeNormal(rng);
  const nDraws = 1500;
  const y00 = new Float64Array(nDraws);
  const y10 = new Float64Array(nDraws);
  const y11 = new Float64Array(nDraws);
  for (let i = 0; i < nDraws; i += 1) {
    const x = test.X[i % test.n];
    const m0 = b2 + gM * x + mFit.sigma * normal();
    const m1 = b2 + a + gM * x + mFit.sigma * normal();
    y00[i] = b3 + b * m0 + gY * x + yFit.sigma * normal();
    y10[i] = b3 + b * m0 + cPrime + gY * x + yFit.sigma * normal();
    y11[i] = b3 + b * m1 + cPrime + gY * x + yFit.sigma * normal();
  }

  return {
    direct,
    directCI: [direct - 1.96 * seDirect, direct + 1.96 * seDirect],
    indirect,
    indirectCI: [indirect - 1.96 * seIndirect, indirect + 1.96 * seIndirect],
    total,
    totalCI: [total - 1.96 * seTotal, total + 1.96 * seTotal],
    testMse,
    counterfactuals: {y00, y10, y11}
  };
}

// Compact MLP with tanh hidden layers, optional direct linear skip (Slide p. 28), and Adam optimizer
class MLP {
  constructor(dims, rng, initScale = 0.85, linearSkip = false) {
    this.dims = dims;
    this.nLayers = dims.length - 1;
    this.linearSkip = linearSkip && dims[dims.length - 1] === 1;
    this.W = [];
    this.b = [];
    this.gW = [];
    this.gb = [];
    this.mW = [];
    this.vW = [];
    this.mb = [];
    this.vb = [];
    this.t = 0;

    for (let l = 0; l < this.nLayers; l += 1) {
      const fi = dims[l];
      const fo = dims[l + 1];
      const sc = initScale * Math.sqrt(2 / (fi + fo));
      const w = new Float64Array(fo * fi);
      for (let i = 0; i < w.length; i += 1) w[i] = (rng() * 2 - 1) * Math.sqrt(3) * sc;
      this.W.push(w);
      this.b.push(new Float64Array(fo));
      this.gW.push(new Float64Array(w.length));
      this.gb.push(new Float64Array(fo));
      this.mW.push(new Float64Array(w.length));
      this.vW.push(new Float64Array(w.length));
      this.mb.push(new Float64Array(fo));
      this.vb.push(new Float64Array(fo));
    }

    if (this.linearSkip) {
      const fi = dims[0];
      this.wSkip = new Float64Array(fi);
      this.gSkip = new Float64Array(fi);
      this.mSkip = new Float64Array(fi);
      this.vSkip = new Float64Array(fi);
    }
  }

  zeroGrad() {
    for (let l = 0; l < this.nLayers; l += 1) {
      this.gW[l].fill(0);
      this.gb[l].fill(0);
    }
    if (this.linearSkip) this.gSkip.fill(0);
  }

  forward(x) {
    const acts = [x];
    let cur = x;
    for (let l = 0; l < this.nLayers; l += 1) {
      const fi = this.dims[l];
      const fo = this.dims[l + 1];
      const W = this.W[l];
      const b = this.b[l];
      const next = new Float64Array(fo);
      const isLast = l === this.nLayers - 1;
      for (let o = 0; o < fo; o += 1) {
        let s = b[o];
        const row = o * fi;
        for (let i = 0; i < fi; i += 1) s += W[row + i] * cur[i];
        next[o] = isLast ? s : Math.tanh(s);
      }
      if (isLast && this.linearSkip) {
        let sk = 0;
        for (let i = 0; i < x.length; i += 1) sk += this.wSkip[i] * x[i];
        next[0] += sk;
      }
      acts.push(next);
      cur = next;
    }
    return {out: cur, acts};
  }

  backward(acts, dOut, accum = true) {
    if (this.linearSkip && accum) {
      const x = acts[0];
      const d0 = dOut[0];
      for (let i = 0; i < x.length; i += 1) this.gSkip[i] += d0 * x[i];
    }
    let delta = dOut;
    for (let l = this.nLayers - 1; l >= 0; l -= 1) {
      const fi = this.dims[l];
      const fo = this.dims[l + 1];
      const prev = acts[l];
      const W = this.W[l];
      const gW = this.gW[l];
      const gb = this.gb[l];
      const nextDelta = new Float64Array(fi);
      for (let o = 0; o < fo; o += 1) {
        const d = delta[o];
        if (accum) gb[o] += d;
        const row = o * fi;
        for (let i = 0; i < fi; i += 1) {
          if (accum) gW[row + i] += d * prev[i];
          nextDelta[i] += W[row + i] * d;
        }
      }
      if (l > 0) {
        for (let i = 0; i < fi; i += 1) {
          const a = prev[i];
          nextDelta[i] *= 1 - a * a;
        }
      }
      delta = nextDelta;
    }
    if (this.linearSkip) {
      for (let i = 0; i < delta.length; i += 1) delta[i] += this.wSkip[i] * dOut[0];
    }
    return delta;
  }

  stepAdam(lr, scale = 1, beta1 = 0.5, beta2 = 0.999, wd = 0.0003) {
    this.t += 1;
    const bc1 = 1 - Math.pow(beta1, this.t);
    const bc2 = 1 - Math.pow(beta2, this.t);
    for (let l = 0; l < this.nLayers; l += 1) {
      const W = this.W[l];
      const b = this.b[l];
      const gW = this.gW[l];
      const gb = this.gb[l];
      const mW = this.mW[l];
      const vW = this.vW[l];
      const mb = this.mb[l];
      const vb = this.vb[l];
      for (let i = 0; i < W.length; i += 1) {
        let g = gW[i] * scale + wd * W[i];
        if (g > 5) g = 5;
        else if (g < -5) g = -5;
        mW[i] = beta1 * mW[i] + (1 - beta1) * g;
        vW[i] = beta2 * vW[i] + (1 - beta2) * g * g;
        W[i] -= lr * (mW[i] / bc1) / (Math.sqrt(vW[i] / bc2) + 1e-8);
      }
      for (let i = 0; i < b.length; i += 1) {
        let g = gb[i] * scale;
        if (g > 5) g = 5;
        else if (g < -5) g = -5;
        mb[i] = beta1 * mb[i] + (1 - beta1) * g;
        vb[i] = beta2 * vb[i] + (1 - beta2) * g * g;
        b[i] -= lr * (mb[i] / bc1) / (Math.sqrt(vb[i] / bc2) + 1e-8);
      }
    }
    if (this.linearSkip) {
      for (let i = 0; i < this.wSkip.length; i += 1) {
        let g = this.gSkip[i] * scale;
        if (g > 5) g = 5;
        else if (g < -5) g = -5;
        this.mSkip[i] = beta1 * this.mSkip[i] + (1 - beta1) * g;
        this.vSkip[i] = beta2 * this.vSkip[i] + (1 - beta2) * g * g;
        this.wSkip[i] -= lr * (this.mSkip[i] / bc1) / (Math.sqrt(this.vSkip[i] / bc2) + 1e-8);
      }
    }
  }
}

function stats1D(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i += 1) s += arr[i];
  const mean = s / arr.length;
  let v = 0;
  for (let i = 0; i < arr.length; i += 1) {
    const d = arr[i] - mean;
    v += d * d;
  }
  return {mean, sd: Math.sqrt(v / arr.length) || 1};
}

function quantile(sorted, q) {
  if (!sorted.length) return 0;
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(sorted.length - 1, lo + 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export function kde1D(samples, grid) {
  const n = samples.length;
  if (!n) return grid.map(() => 0);
  const {sd} = stats1D(samples);
  const h = Math.max(0.18, 1.06 * sd * Math.pow(n, -0.2));
  const invH = 1 / h;
  const norm = 1 / (n * h * Math.sqrt(2 * Math.PI));
  const out = new Float64Array(grid.length);
  for (let g = 0; g < grid.length; g += 1) {
    const xg = grid[g];
    let sum = 0;
    for (let i = 0; i < n; i += 1) {
      const u = (xg - samples[i]) * invH;
      if (Math.abs(u) < 4.5) sum += Math.exp(-0.5 * u * u);
    }
    out[g] = sum * norm;
  }
  return out;
}

export class GamnSession {
  constructor(opts = {}) {
    this.kappa = opts.complexity ?? CMAN_DEFAULTS.complexity;
    this.nNoiseDraws = opts.nNoiseDraws ?? CMAN_DEFAULTS.nNoiseDraws;
    this.totalSteps = opts.totalSteps ?? CMAN_DEFAULTS.totalSteps;
    this.batchSize = opts.batchSize ?? CMAN_DEFAULTS.batchSize;

    this.dataset = generateMediationDataset(this.kappa);
    this.sem = fitLinearSem(this.dataset);

    const tr = this.dataset.train;
    this.xStats = stats1D(tr.X);
    this.mStats = stats1D(tr.M);
    this.yStats = stats1D(tr.Y);

    // Pre-standardized training arrays
    this.xTr = Float64Array.from(tr.X, v => (v - this.xStats.mean) / this.xStats.sd);
    this.mTr = Float64Array.from(tr.M, v => (v - this.mStats.mean) / this.mStats.sd);
    this.yTr = Float64Array.from(tr.Y, v => (v - this.yStats.mean) / this.yStats.sd);
    this.tTr = Float64Array.from(tr.T, v => v * 2 - 1); // -1 / +1 centered treatment

    const te = this.dataset.test;
    this.xTe = Float64Array.from(te.X, v => (v - this.xStats.mean) / this.xStats.sd);
    this.mTe = Float64Array.from(te.M, v => (v - this.mStats.mean) / this.mStats.sd);
    this.yTe = Float64Array.from(te.Y, v => (v - this.yStats.mean) / this.yStats.sd);
    this.tTe = Float64Array.from(te.T, v => v * 2 - 1);

    this.rng = mulberry32(884201 + Math.round(this.kappa * 97));
    this.normal = makeNormal(this.rng);

    // Block 1: Mediator CGAN  G_M(Z_M, T, X) = mu_M(T, X) + eps_M(Z_M, T, X),  D_M(r_M, T, X)
    // Following GAMN Slide p. 28: linear skip for T, M + deep nonlinear hidden layers
    this.muM = new MLP([3, 20, 20, 1], this.rng, 0.35, true);
    this.epsM = new MLP([4, 16, 16, 1], this.rng, 0.40, false);
    this.DM = new MLP([3, 18, 18, 1], this.rng, 0.85, false);

    // Block 2: Outcome CGAN   G_Y(Z_Y, T, X, M) = mu_Y(T, X, M) + eps_Y(Z_Y, T, X, M),  D_Y(r_Y, M, T, X)
    this.muY = new MLP([4, 24, 24, 1], this.rng, 0.35, true);
    this.epsY = new MLP([5, 16, 16, 1], this.rng, 0.40, false);
    this.DY = new MLP([4, 18, 18, 1], this.rng, 0.85, false);

    // Empirical zero-mean offsets for adversarial noise branches per treatment arm (t=-1 vs t=+1)
    this.epsMOffset = [0, 0];
    this.epsYOffset = [0, 0];

    // Online Linear SEM weights:
    //   Mediator: m_std = semMW[0] + semMW[1]*t_c + semMW[2]*x_std
    //   Outcome:  y_std = semW[0]  + semW[1]*m_std + semW[2]*t_c + semW[3]*x_std
    this.semMW = new Float64Array(3);
    this.semMM = new Float64Array(3);
    this.semMV = new Float64Array(3);
    this.semW = new Float64Array(4);
    this.semM = new Float64Array(4);
    this.semV = new Float64Array(4);
    this.semT = 0;

    // Running cumulative average accumulators for forest plot (Steps 1..step)
    this.cumCount = 0;
    this.cumGamnD = 0;
    this.cumGamnI = 0;
    this.cumSemD = 0;
    this.cumSemI = 0;
    this.cumGamnD2 = 0;
    this.cumGamnI2 = 0;
    this.cumSemD2 = 0;
    this.cumSemI2 = 0;

    // Fixed MC evaluation noise pool for consistent step-to-step curves
    const evalRng = mulberry32(550099);
    const evalNorm = makeNormal(evalRng);
    this.maxNg = 200;
    this.evalZm0 = new Float64Array(this.maxNg * te.n * 2);
    this.evalZm1 = new Float64Array(this.maxNg * te.n * 2);
    this.evalZy1 = new Float64Array(this.maxNg * te.n * 2);
    this.evalZy2 = new Float64Array(this.maxNg * te.n * 2);
    this.evalZy3 = new Float64Array(this.maxNg * te.n * 2);
    for (let i = 0; i < this.evalZm0.length; i += 1) {
      this.evalZm0[i] = evalNorm();
      this.evalZm1[i] = evalNorm();
      this.evalZy1[i] = evalNorm();
      this.evalZy2[i] = evalNorm();
      this.evalZy3[i] = evalNorm();
    }

    this.step = 0;
    this.history = [];
    this.recordMetrics();
  }

  refreshNoiseOffsets() {
    const te = this.dataset.test;
    const K = 16;
    const nSub = Math.min(te.n, 40);
    for (let arm = 0; arm < 2; arm += 1) {
      const t = arm === 0 ? -1 : 1;
      let sm = 0;
      let sy = 0;
      let cnt = 0;
      for (let j = 0; j < K; j += 1) {
        for (let i = 0; i < nSub; i += 1) {
          const x = this.xTe[i];
          const m = this.muM.forward([t, x, t * x]).out[0];
          const idx = (j * te.n + i) * 2;
          sm += this.epsM.forward([this.evalZm0[idx], this.evalZm0[idx + 1], t, x]).out[0];
          sy += this.epsY.forward([this.evalZy1[idx], this.evalZy1[idx + 1], t, x, m]).out[0];
          cnt += 1;
        }
      }
      this.epsMOffset[arm] = sm / cnt;
      this.epsYOffset[arm] = sy / cnt;
    }
  }

  genM(z1, z2, t, x) {
    const arm = t < 0 ? 0 : 1;
    return this.muM.forward([t, x, t * x]).out[0] + (this.epsM.forward([z1, z2, t, x]).out[0] - this.epsMOffset[arm]);
  }

  genY(z1, z2, t, x, m) {
    const arm = t < 0 ? 0 : 1;
    return this.muY.forward([t, x, m, t * m]).out[0] + (this.epsY.forward([z1, z2, t, x, m]).out[0] - this.epsYOffset[arm]);
  }

  trainOneStep() {
    const B = this.batchSize;
    const n = this.dataset.train.n;
    const prog = Math.min(1, this.step / Math.max(1, this.totalSteps));
    const decay = 0.14 + 0.86 * 0.5 * (1 + Math.cos(Math.PI * prog));
    const lrMu = 0.018 * decay;
    const lrD = 0.014 * decay;
    const lrEps = 0.014 * decay;

    // ---- ONLINE LINEAR SEM BENCHMARK STEP (both M and Y equations, converges to exact OLS) ----
    const gSemM = new Float64Array(3);
    const gSemY = new Float64Array(4);
    for (let b = 0; b < B; b += 1) {
      const i = Math.floor(this.rng() * n);
      const m = this.mTr[i];
      const t = this.tTr[i];
      const x = this.xTr[i];
      const predM = this.semMW[0] + this.semMW[1] * t + this.semMW[2] * x;
      const errM = predM - m;
      gSemM[0] += errM;
      gSemM[1] += errM * t;
      gSemM[2] += errM * x;

      const predY = this.semW[0] + this.semW[1] * m + this.semW[2] * t + this.semW[3] * x;
      const errY = predY - this.yTr[i];
      gSemY[0] += errY;
      gSemY[1] += errY * m;
      gSemY[2] += errY * t;
      gSemY[3] += errY * x;
    }
    this.semT += 1;
    const sbc1 = 1 - Math.pow(0.9, this.semT);
    const sbc2 = 1 - Math.pow(0.999, this.semT);
    for (let k = 0; k < 3; k += 1) {
      const g = gSemM[k] / B;
      this.semMM[k] = 0.9 * this.semMM[k] + 0.1 * g;
      this.semMV[k] = 0.999 * this.semMV[k] + 0.001 * g * g;
      this.semMW[k] -= 0.045 * (this.semMM[k] / sbc1) / (Math.sqrt(this.semMV[k] / sbc2) + 1e-8);
    }
    for (let k = 0; k < 4; k += 1) {
      const g = gSemY[k] / B;
      this.semM[k] = 0.9 * this.semM[k] + 0.1 * g;
      this.semV[k] = 0.999 * this.semV[k] + 0.001 * g * g;
      this.semW[k] -= 0.045 * (this.semM[k] / sbc1) / (Math.sqrt(this.semV[k] / sbc2) + 1e-8);
    }

    // ---- BLOCK 1: MEDIATOR CGAN (G_M = mu_M + eps_M, D_M) ----
    // 1a. Nonlinear conditional mean branch mu_M(T, X)
    this.muM.zeroGrad();
    const realResM = new Float64Array(B);
    const batchIdxM = new Int32Array(B);
    for (let b = 0; b < B; b += 1) {
      const i = Math.floor(this.rng() * n);
      batchIdxM[b] = i;
      const t = this.tTr[i];
      const x = this.xTr[i];
      const f = this.muM.forward([t, x, t * x]);
      realResM[b] = this.mTr[i] - f.out[0];
      this.muM.backward(f.acts, [f.out[0] - this.mTr[i]], true);
    }
    this.muM.stepAdam(lrMu, 1 / B, 0.9, 0.999, 0.0003);

    // 1b. Discriminator D_M(r_M, T, X) trained on conditional residuals
    this.DM.zeroGrad();
    for (let b = 0; b < B; b += 1) {
      const i = batchIdxM[b];
      const x = this.xTr[i];
      const t = this.tTr[i];
      const fR = this.DM.forward([realResM[b], t, x]);
      this.DM.backward(fR.acts, [sigmoid(fR.out[0]) - 0.96], true);

      const rFake = this.epsM.forward([this.normal(), this.normal(), t, x]).out[0];
      const fF = this.DM.forward([rFake, t, x]);
      this.DM.backward(fF.acts, [sigmoid(fF.out[0])], true);
    }
    this.DM.stepAdam(lrD, 1 / B, 0.5, 0.999, 0.0004);

    // 1c. Adversarial noise branch eps_M(Z_M, T, X) with zero-mean + conditional spread alignment
    this.epsM.zeroGrad();
    let mSum0 = 0, mCnt0 = 0, mSum1 = 0, mCnt1 = 0;
    let mRealVar = 0, mFakeVar = 0;
    const epsMCache = new Array(B);
    for (let b = 0; b < B; b += 1) {
      const i = batchIdxM[b];
      const x = this.xTr[i];
      const t = this.tTr[i];
      const fE = this.epsM.forward([this.normal(), this.normal(), t, x]);
      const v = fE.out[0];
      if (t < 0) { mSum0 += v; mCnt0 += 1; }
      else { mSum1 += v; mCnt1 += 1; }
      mRealVar += realResM[b] * realResM[b];
      epsMCache[b] = {x, t, fE};
    }
    const mMean0 = mCnt0 ? mSum0 / mCnt0 : 0;
    const mMean1 = mCnt1 ? mSum1 / mCnt1 : 0;
    for (let b = 0; b < B; b += 1) {
      const {t, fE} = epsMCache[b];
      const d = fE.out[0] - (t < 0 ? mMean0 : mMean1);
      mFakeVar += d * d;
    }
    const mSdReal = Math.sqrt(mRealVar / B + 1e-6);
    const mSdFake = Math.sqrt(mFakeVar / B + 1e-6);
    const mSpreadGrad = 1.6 * (mSdFake - mSdReal) / mSdFake;
    for (let b = 0; b < B; b += 1) {
      const {x, t, fE} = epsMCache[b];
      const fD = this.DM.forward([fE.out[0], t, x]);
      const pF = sigmoid(fD.out[0]);
      const dInD = this.DM.backward(fD.acts, [pF - 1], false);
      const armMean = t < 0 ? mMean0 : mMean1;
      const centered = fE.out[0] - armMean;
      this.epsM.backward(fE.acts, [dInD[0] + 2.0 * armMean + mSpreadGrad * centered], true);
    }
    this.epsM.stepAdam(lrEps, 1 / B, 0.5, 0.999, 0.0001);

    // ---- BLOCK 2: OUTCOME CGAN (G_Y = mu_Y + eps_Y, D_Y) ----
    // 2a. Nonlinear conditional mean branch mu_Y(T, X, M)
    this.muY.zeroGrad();
    const realResY = new Float64Array(B);
    const batchIdxY = new Int32Array(B);
    for (let b = 0; b < B; b += 1) {
      const i = Math.floor(this.rng() * n);
      batchIdxY[b] = i;
      const t = this.tTr[i];
      const x = this.xTr[i];
      const m = this.mTr[i];
      const f = this.muY.forward([t, x, m, t * m]);
      realResY[b] = this.yTr[i] - f.out[0];
      this.muY.backward(f.acts, [f.out[0] - this.yTr[i]], true);
    }
    this.muY.stepAdam(lrMu, 1 / B, 0.9, 0.999, 0.0003);

    // 2b. Discriminator D_Y(r_Y, M, T, X)
    this.DY.zeroGrad();
    for (let b = 0; b < B; b += 1) {
      const i = batchIdxY[b];
      const x = this.xTr[i];
      const t = this.tTr[i];
      const m = this.mTr[i];
      const fR = this.DY.forward([realResY[b], m, t, x]);
      this.DY.backward(fR.acts, [sigmoid(fR.out[0]) - 0.96], true);

      const rFake = this.epsY.forward([this.normal(), this.normal(), t, x, m]).out[0];
      const fF = this.DY.forward([rFake, m, t, x]);
      this.DY.backward(fF.acts, [sigmoid(fF.out[0])], true);
    }
    this.DY.stepAdam(lrD, 1 / B, 0.5, 0.999, 0.0004);

    // 2c. Adversarial noise branch eps_Y(Z_Y, T, X, M) with arm-specific spread alignment (heteroscedastic T=0 vs T=1)
    this.epsY.zeroGrad();
    let ySum0 = 0, yCnt0 = 0, ySum1 = 0, yCnt1 = 0;
    let yRealVar0 = 0, yRealVar1 = 0, yFakeVar0 = 0, yFakeVar1 = 0;
    const epsYCache = new Array(B);
    for (let b = 0; b < B; b += 1) {
      const i = batchIdxY[b];
      const x = this.xTr[i];
      const t = this.tTr[i];
      const m = this.mTr[i];
      const fE = this.epsY.forward([this.normal(), this.normal(), t, x, m]);
      if (t < 0) {
        ySum0 += fE.out[0];
        yRealVar0 += realResY[b] * realResY[b];
        yCnt0 += 1;
      } else {
        ySum1 += fE.out[0];
        yRealVar1 += realResY[b] * realResY[b];
        yCnt1 += 1;
      }
      epsYCache[b] = {x, t, m, fE};
    }
    const yMean0 = yCnt0 ? ySum0 / yCnt0 : 0;
    const yMean1 = yCnt1 ? ySum1 / yCnt1 : 0;
    for (let b = 0; b < B; b += 1) {
      const {t, fE} = epsYCache[b];
      if (t < 0) {
        const d = fE.out[0] - yMean0;
        yFakeVar0 += d * d;
      } else {
        const d = fE.out[0] - yMean1;
        yFakeVar1 += d * d;
      }
    }
    const ySdR0 = Math.sqrt(yRealVar0 / Math.max(1, yCnt0) + 1e-6);
    const ySdF0 = Math.sqrt(yFakeVar0 / Math.max(1, yCnt0) + 1e-6);
    const ySdR1 = Math.sqrt(yRealVar1 / Math.max(1, yCnt1) + 1e-6);
    const ySdF1 = Math.sqrt(yFakeVar1 / Math.max(1, yCnt1) + 1e-6);
    const ySpread0 = 1.8 * (ySdF0 - ySdR0) / ySdF0;
    const ySpread1 = 1.8 * (ySdF1 - ySdR1) / ySdF1;

    for (let b = 0; b < B; b += 1) {
      const {x, t, m, fE} = epsYCache[b];
      const fD = this.DY.forward([fE.out[0], m, t, x]);
      const pF = sigmoid(fD.out[0]);
      const dInD = this.DY.backward(fD.acts, [pF - 1], false);
      const armMean = t < 0 ? yMean0 : yMean1;
      const spreadG = t < 0 ? ySpread0 : ySpread1;
      const centered = fE.out[0] - armMean;
      this.epsY.backward(fE.acts, [dInD[0] + 2.0 * armMean + spreadG * centered], true);
    }
    this.epsY.stepAdam(lrEps, 1 / B, 0.5, 0.999, 0.0001);

    this.step += 1;
    if (this.step % 5 === 0 || this.step === this.totalSteps) {
      this.refreshNoiseOffsets();
    }
    this.recordFastMetrics();
  }

  trainSteps(count) {
    const target = Math.min(this.totalSteps, this.step + count);
    while (this.step < target) {
      this.trainOneStep();
    }
    this.refreshNoiseOffsets();
    if (!this.history.length || this.history[this.history.length - 1].step !== this.step) {
      this.recordFastMetrics();
    }
  }

  // Ultra-fast per-step MSE + running cumulative average effect tracking (~0.6 ms)
  recordFastMetrics() {
    const te = this.dataset.test;
    const yMean = this.yStats.mean;
    const ySd = this.yStats.sd;
    const mSd = this.mStats.sd;
    const nSub = Math.min(te.n, 100);
    let mseSum = 0;
    let semMseSum = 0;
    for (let i = 0; i < nSub; i += 1) {
      const x = this.xTe[i];
      const t = this.tTe[i];
      const m = this.mTe[i];
      const mu = this.muY.forward([t, x, m, t * m]).out[0];
      const diff = (yMean + ySd * mu) - te.Y[i];
      mseSum += diff * diff;

      const sPred = this.semW[0] + this.semW[1] * m + this.semW[2] * t + this.semW[3] * x;
      const sDiff = (yMean + ySd * sPred) - te.Y[i];
      semMseSum += sDiff * sDiff;
    }
    const testMse = mseSum / nSub;
    const semMse = semMseSum / nSub;

    // Accumulate step-by-step effect estimates for running cumulative averages (steps >= 1)
    if (this.step >= 1) {
      // Online Linear SEM effects converted from centered t in {-1, +1} back to original scale
      const aOrig = 2 * this.semMW[1] * mSd;
      const bOrig = this.semW[1] * (ySd / mSd);
      const semD = 2 * this.semW[2] * ySd;
      const semI = aOrig * bOrig;

      // Online GAMN conditional effects averaged over a 40-subject subset (uses mu + centered noise)
      const nEff = Math.min(te.n, 40);
      let gd = 0;
      let gi = 0;
      for (let i = 0; i < nEff; i += 1) {
        const x = this.xTe[i];
        const m0 = this.muM.forward([-1, x, -x]).out[0];
        const m1 = this.muM.forward([1, x, x]).out[0];
        const y00 = ySd * this.muY.forward([-1, x, m0, -m0]).out[0];
        const y10 = ySd * this.muY.forward([1, x, m0, m0]).out[0];
        const y11 = ySd * this.muY.forward([1, x, m1, m1]).out[0];
        gd += y10 - y00;
        gi += y11 - y10;
      }
      const gamnD = gd / nEff;
      const gamnI = gi / nEff;

      if (this.cumCount < this.step) {
        this.cumCount += 1;
        this.cumGamnD += gamnD;
        this.cumGamnI += gamnI;
        this.cumSemD += semD;
        this.cumSemI += semI;
        this.cumGamnD2 += gamnD * gamnD;
        this.cumGamnI2 += gamnI * gamnI;
        this.cumSemD2 += semD * semD;
        this.cumSemI2 += semI * semI;
      }
    }

    if (this.history.length && this.history[this.history.length - 1].step === this.step) {
      this.history[this.history.length - 1].testMse = testMse;
      this.history[this.history.length - 1].semMse = semMse;
    } else {
      this.history.push({step: this.step, testMse, semMse});
    }
  }

  getRunningEffectsSummary(gamnExactCI = null) {
    const k = this.cumCount;
    const semHalfD = 0.5 * (this.sem.directCI[1] - this.sem.directCI[0]);
    const semHalfI = 0.5 * (this.sem.indirectCI[1] - this.sem.indirectCI[0]);
    const semHalfT = 0.5 * (this.sem.totalCI[1] - this.sem.totalCI[0]);

    if (k === 0) {
      return {
        count: 0,
        sem: {
          direct: 0,
          directCI: [-semHalfD, semHalfD],
          indirect: 0,
          indirectCI: [-semHalfI, semHalfI],
          total: 0,
          totalCI: [-semHalfT, semHalfT]
        },
        gamn: {
          direct: 0,
          directCI: [-0.15, 0.15],
          indirect: 0,
          indirectCI: [-0.15, 0.15],
          total: 0,
          totalCI: [-0.20, 0.20]
        }
      };
    }

    const semD = this.cumSemD / k;
    const semI = this.cumSemI / k;
    const semT = semD + semI;

    const gamnD = this.cumGamnD / k;
    const gamnI = this.cumGamnI / k;
    const gamnT = gamnD + gamnI;

    // Width of 95% interval around running mean (uses MC noise draw half-widths when provided)
    const gHalfD = gamnExactCI ? 0.5 * (gamnExactCI.directCI[1] - gamnExactCI.directCI[0]) : 0.10;
    const gHalfI = gamnExactCI ? 0.5 * (gamnExactCI.indirectCI[1] - gamnExactCI.indirectCI[0]) : 0.10;
    const gHalfT = gamnExactCI ? 0.5 * (gamnExactCI.totalCI[1] - gamnExactCI.totalCI[0]) : 0.14;

    return {
      count: k,
      sem: {
        direct: semD,
        directCI: [semD - semHalfD, semD + semHalfD],
        indirect: semI,
        indirectCI: [semI - semHalfI, semI + semHalfI],
        total: semT,
        totalCI: [semT - semHalfT, semT + semHalfT]
      },
      gamn: {
        direct: gamnD,
        directCI: [gamnD - gHalfD, gamnD + gHalfD],
        indirect: gamnI,
        indirectCI: [gamnI - gHalfI, gamnI + gHalfI],
        total: gamnT,
        totalCI: [gamnT - gHalfT, gamnT + gHalfT]
      }
    };
  }

  recordMetrics() {
    this.recordFastMetrics();
  }

  // Lightweight live-frame snapshot (~1.5 ms) for silky 1-step-per-frame 60fps animation
  evaluateLiveFrame(nDraws = this.nNoiseDraws) {
    const Ng = Math.min(18, Math.max(10, nDraws));
    const te = this.dataset.test;
    const nSub = Math.min(te.n, 60);
    const yMean = this.yStats.mean;
    const ySd = this.yStats.sd;

    const dirDraws = new Float64Array(Ng);
    const indDraws = new Float64Array(Ng);
    const totDraws = new Float64Array(Ng);

    const densityDraws = 4;
    const y00Samples = new Float64Array(densityDraws * nSub);
    const y10Samples = new Float64Array(densityDraws * nSub);
    const y11Samples = new Float64Array(densityDraws * nSub);

    for (let j = 0; j < Ng; j += 1) {
      let dSum = 0;
      let iSum = 0;
      for (let i = 0; i < nSub; i += 1) {
        const x = this.xTe[i];
        const idx = (j * te.n + i) * 2;
        const m0 = this.genM(this.evalZm0[idx], this.evalZm0[idx + 1], -1, x);
        const m1 = this.genM(this.evalZm1[idx], this.evalZm1[idx + 1], 1, x);
        const y00 = yMean + ySd * this.genY(this.evalZy2[idx], this.evalZy2[idx + 1], -1, x, m0);
        const y10 = yMean + ySd * this.genY(this.evalZy1[idx], this.evalZy1[idx + 1], 1, x, m0);
        const y11 = yMean + ySd * this.genY(this.evalZy3[idx], this.evalZy3[idx + 1], 1, x, m1);
        dSum += y10 - y00;
        iSum += y11 - y10;
        if (j < densityDraws) {
          const outIdx = j * nSub + i;
          y00Samples[outIdx] = y00;
          y10Samples[outIdx] = y10;
          y11Samples[outIdx] = y11;
        }
      }
      dirDraws[j] = dSum / nSub;
      indDraws[j] = iSum / nSub;
      totDraws[j] = dirDraws[j] + indDraws[j];
    }

    const summarize = arr => {
      const sorted = Array.from(arr).sort((a, b) => a - b);
      const mean = sorted.reduce((s, v) => s + v, 0) / sorted.length;
      return {mean, ci: [quantile(sorted, 0.025), quantile(sorted, 0.975)]};
    };

    const dir = summarize(dirDraws);
    const ind = summarize(indDraws);
    const tot = summarize(totDraws);
    const lastHist = this.history[this.history.length - 1];
    const running = this.getRunningEffectsSummary({
      directCI: dir.ci,
      indirectCI: ind.ci,
      totalCI: tot.ci
    });

    return {
      step: this.step,
      totalSteps: this.totalSteps,
      kappa: this.kappa,
      nNoiseDraws: nDraws,
      testMse: lastHist.testMse,
      direct: dir.mean,
      directCI: dir.ci,
      indirect: ind.mean,
      indirectCI: ind.ci,
      total: tot.mean,
      totalCI: tot.ci,
      running,
      counterfactuals: {y00: y00Samples, y10: y10Samples, y11: y11Samples},
      truth: this.dataset.truth,
      trueCounterfactuals: this.dataset.trueCounterfactuals,
      sem: this.sem,
      history: this.history
    };
  }

  // Full GAMN Monte Carlo Counterfactual Estimation (Slides pp. 24-26) using N_g noise draws
  evaluateCounterfactuals(nDraws = this.nNoiseDraws) {
    const Ng = Math.max(20, Math.min(this.maxNg, nDraws));
    const te = this.dataset.test;
    const yMean = this.yStats.mean;
    const ySd = this.yStats.sd;

    const dirDraws = new Float64Array(Ng);
    const indDraws = new Float64Array(Ng);
    const totDraws = new Float64Array(Ng);

    // Collect generated counterfactual outcome samples for density comparison
    const densityDraws = Math.min(Ng, 8);
    const y00Samples = new Float64Array(densityDraws * te.n);
    const y10Samples = new Float64Array(densityDraws * te.n);
    const y11Samples = new Float64Array(densityDraws * te.n);

    for (let j = 0; j < Ng; j += 1) {
      let dSum = 0;
      let iSum = 0;
      for (let i = 0; i < te.n; i += 1) {
        const x = this.xTe[i];
        const idx = (j * te.n + i) * 2;
        const m0 = this.genM(this.evalZm0[idx], this.evalZm0[idx + 1], -1, x);
        const m1 = this.genM(this.evalZm1[idx], this.evalZm1[idx + 1], 1, x);
        const y00 = yMean + ySd * this.genY(this.evalZy2[idx], this.evalZy2[idx + 1], -1, x, m0);
        const y10 = yMean + ySd * this.genY(this.evalZy1[idx], this.evalZy1[idx + 1], 1, x, m0);
        const y11 = yMean + ySd * this.genY(this.evalZy3[idx], this.evalZy3[idx + 1], 1, x, m1);
        dSum += y10 - y00;
        iSum += y11 - y10;
        if (j < densityDraws) {
          const outIdx = j * te.n + i;
          y00Samples[outIdx] = y00;
          y10Samples[outIdx] = y10;
          y11Samples[outIdx] = y11;
        }
      }
      dirDraws[j] = dSum / te.n;
      indDraws[j] = iSum / te.n;
      totDraws[j] = dirDraws[j] + indDraws[j];
    }

    const summarize = arr => {
      const sorted = Array.from(arr).sort((a, b) => a - b);
      const mean = sorted.reduce((s, v) => s + v, 0) / sorted.length;
      return {mean, ci: [quantile(sorted, 0.025), quantile(sorted, 0.975)]};
    };

    const dir = summarize(dirDraws);
    const ind = summarize(indDraws);
    const tot = summarize(totDraws);
    const lastHist = this.history[this.history.length - 1];
    const running = this.getRunningEffectsSummary({
      directCI: dir.ci,
      indirectCI: ind.ci,
      totalCI: tot.ci
    });

    return {
      step: this.step,
      totalSteps: this.totalSteps,
      kappa: this.kappa,
      nNoiseDraws: Ng,
      testMse: lastHist.testMse,
      direct: dir.mean,
      directCI: dir.ci,
      indirect: ind.mean,
      indirectCI: ind.ci,
      total: tot.mean,
      totalCI: tot.ci,
      running,
      counterfactuals: {y00: y00Samples, y10: y10Samples, y11: y11Samples},
      truth: this.dataset.truth,
      trueCounterfactuals: this.dataset.trueCounterfactuals,
      sem: this.sem,
      history: this.history
    };
  }
}
