import {dot, logistic, softplus} from './core-math.mjs?v=07ed9183e98f';
import {choleskySolver} from './inference-math.mjs?v=07ed9183e98f';
import {calibrateLogisticIntercept} from './missing-math.mjs?v=07ed9183e98f';

export const SOI_DEFAULTS = Object.freeze({
  gridSize: 24,
  n: 400,
  k: 4,
  missingRate: 0.5,
  phi: 1.0,
  gamma: 3.0,
  sigma: 3.0,
  // True outcome effects β: active in Ventricles (-1) & Posterior gyrus (+1), zero in Frontal & Temporal
  trueBeta: Object.freeze([-1.0, 1.0, 0.0, 0.0]),
  // Imaging effects on missingness β̃ (STAT 6206 Eq. 5.14): shared eigenimages drive both outcome & dropout
  tildeBeta: Object.freeze([3.0, -3.0, 3.5, -3.5]),
  sweeps: 100,
  burnIn: 30,
  seed: 620901
});

export const SOI_BASIS_META = Object.freeze([
  {key: 'psi1', name: 'Upper-left patch', label: 'ψ₁ (Upper-left)', trueBeta: -1.0},
  {key: 'psi2', name: 'Lower-right patch', label: 'ψ₂ (Lower-right)', trueBeta: 1.0},
  {key: 'psi3', name: 'Upper-right (null)', label: 'ψ₃ (Upper-right · null)', trueBeta: 0.0},
  {key: 'psi4', name: 'Lower-left (null)', label: 'ψ₄ (Lower-left · null)', trueBeta: 0.0}
]);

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

function gauss2D(u, v, muU, muV, sU, sV) {
  const du = (u - muU) / sU;
  const dv = (v - muV) / sV;
  return Math.exp(-0.5 * (du * du + dv * dv));
}

/**
 * Build a 24x24 2D imaging grid (V = 576 pixels) and K = 4 orthonormal spatial eigenimages ψ_k(ν).
 * Satisfies sum_ν ψ_k(ν)^2 = 1 and sum_ν ψ_k(ν) ψ_l(ν) = 0 for k != l (STAT 6206 Ch5 §5.2).
 * Active signal lies on the main diagonal (upper-left < 0, lower-right > 0);
 * null regions sit on the anti-diagonal (upper-right = 0, lower-left = 0).
 */
export function buildBrainBasis(gridSize = SOI_DEFAULTS.gridSize) {
  const voxels = [];
  for (let row = 0; row < gridSize; row += 1) {
    const v = 1 - (2 * (row + 0.5)) / gridSize;
    for (let col = 0; col < gridSize; col += 1) {
      const u = (2 * (col + 0.5)) / gridSize - 1;
      voxels.push({row, col, u, v});
    }
  }

  const V = voxels.length;
  const rawTemplates = [
    // ψ_1: Upper-left active region (smooth diagonal ridge, β_1 = -1)
    ({u, v}) =>
      gauss2D(u, v, -0.44, 0.44, 0.24, 0.20) +
      0.55 * gauss2D(u, v, -0.22, 0.28, 0.18, 0.16),
    // ψ_2: Lower-right active region (smooth rounded band, β_2 = +1)
    ({u, v}) =>
      gauss2D(u, v, 0.42, -0.42, 0.25, 0.22) +
      0.55 * gauss2D(u, v, 0.20, -0.26, 0.18, 0.16),
    // ψ_3: Upper-right null region (β_3 = 0 in outcome, active in dropout)
    ({u, v}) =>
      gauss2D(u, v, 0.45, 0.45, 0.24, 0.22) +
      0.45 * gauss2D(u, v, 0.24, 0.30, 0.16, 0.16),
    // ψ_4: Lower-left null region (β_4 = 0 in outcome, active in dropout)
    ({u, v}) =>
      gauss2D(u, v, -0.45, -0.45, 0.24, 0.22) +
      0.45 * gauss2D(u, v, -0.24, -0.30, 0.16, 0.16)
  ];

  const eigenimages = [];
  for (let k = 0; k < rawTemplates.length; k += 1) {
    const vec = voxels.map(rawTemplates[k]);
    for (let j = 0; j < eigenimages.length; j += 1) {
      const proj = dot(vec, eigenimages[j]);
      for (let i = 0; i < V; i += 1) vec[i] -= proj * eigenimages[j][i];
    }
    const norm = Math.sqrt(dot(vec, vec));
    eigenimages.push(vec.map(val => val / norm));
  }

  return {gridSize, voxels, V, eigenimages};
}

export function reconstructBetaMap(basis, beta) {
  const {V, eigenimages} = basis;
  const map = new Array(V).fill(0);
  for (let k = 0; k < beta.length; k += 1) {
    const bk = beta[k];
    const psi = eigenimages[k];
    for (let i = 0; i < V; i += 1) map[i] += bk * psi[i];
  }
  return map;
}

export function voxelRmse(mapA, mapB) {
  let ss = 0;
  for (let i = 0; i < mapA.length; i += 1) {
    const diff = mapA[i] - mapB[i];
    ss += diff * diff;
  }
  return Math.sqrt(ss / mapA.length);
}

export function generateSoiDataset(options = {}) {
  const cfg = {...SOI_DEFAULTS, ...options};
  const rng = mulberry32(cfg.seed);
  const rows = [];
  for (let i = 0; i < cfg.n; i += 1) {
    const xi = Array.from({length: cfg.k}, () => sampleNormal(rng));
    const z = sampleNormal(rng); // Instrumental variable (affects Y, conditionally independent of R | ξ, Y)
    const eps = cfg.sigma * sampleNormal(rng);
    let signal = cfg.gamma * z;
    for (let k = 0; k < cfg.k; k += 1) signal += cfg.trueBeta[k] * xi[k];
    const y = signal + eps;
    rows.push({
      id: i,
      xi,
      z,
      y,
      w: [1, ...xi, z],
      uMis: rng()
    });
  }
  return {rows, config: cfg};
}

/**
 * Full Eq. (5.14) Exponential Tilting missingness:
 *   logit P(R_i = 0 | ξ_i, Y_i) = a_r + sum_k β̃_k ξ_{ik} - φ Y_i
 * At φ = 0, missingness depends strictly on observed ξ_i (exact MAR).
 * At φ > 0, joint dependence on ξ_i and Y_i induces severe MNAR collider bias in Ignorable SoI.
 */
export function applySoiMissingness(dataset, phi, missingRate = dataset.config.missingRate) {
  const {rows, config} = dataset;
  const linear = rows.map(row => dot(config.tildeBeta, row.xi) - phi * row.y);
  const aR = calibrateLogisticIntercept(linear, 1, missingRate);

  const r = new Int32Array(rows.length);
  const missingIdx = [];
  const observedIdx = [];
  for (let i = 0; i < rows.length; i += 1) {
    const pMis = logistic(aR + linear[i]);
    const isMis = rows[i].uMis < pMis;
    r[i] = isMis ? 0 : 1; // R_i = 1 observed, R_i = 0 missing
    if (isMis) missingIdx.push(i);
    else observedIdx.push(i);
  }
  return {
    r,
    missingIdx,
    observedIdx,
    nObserved: observedIdx.length,
    nMissing: missingIdx.length,
    observedRate: missingIdx.length / rows.length,
    trueAr: aR,
    truePhi: phi
  };
}

function choleskyLower(matrix) {
  const n = matrix.length;
  const L = Array.from({length: n}, () => new Array(n).fill(0));
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j <= i; j += 1) {
      let sum = matrix[i][j];
      for (let k = 0; k < j; k += 1) sum -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(Math.max(1e-12, sum)) : sum / L[j][j];
    }
  }
  return L;
}

function solveLower(L, b) {
  const n = L.length;
  const x = new Array(n).fill(0);
  for (let i = 0; i < n; i += 1) {
    let sum = b[i];
    for (let j = 0; j < i; j += 1) sum -= L[i][j] * x[j];
    x[i] = sum / L[i][i];
  }
  return x;
}

function solveUpperT(L, b) {
  const n = L.length;
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) {
    let sum = b[i];
    for (let j = i + 1; j < n; j += 1) sum -= L[j][i] * x[j];
    x[i] = sum / L[i][i];
  }
  return x;
}

function fitCompleteCaseRidge(rows, observedIdx, priorVar = 25) {
  const p = rows[0].w.length;
  const priorPrec = 1 / priorVar;
  const xtx = Array.from({length: p}, (_, i) =>
    Array.from({length: p}, (_, j) => (i === j ? priorPrec : 0))
  );
  const xty = new Array(p).fill(0);
  for (const idx of observedIdx) {
    const {w, y} = rows[idx];
    for (let a = 0; a < p; a += 1) {
      xty[a] += w[a] * y;
      for (let b = 0; b <= a; b += 1) xtx[a][b] += w[a] * w[b];
    }
  }
  for (let a = 0; a < p; a += 1) {
    for (let b = a + 1; b < p; b += 1) xtx[a][b] = xtx[b][a];
  }
  const {solve} = choleskySolver(xtx, 0);
  const theta = solve(xty);
  let rss = 0;
  for (const idx of observedIdx) {
    const err = rows[idx].y - dot(rows[idx].w, theta);
    rss += err * err;
  }
  const sigma2 = Math.max(0.5, rss / Math.max(1, observedIdx.length - p));
  return {theta, sigma2};
}

function sampleRegressionParams(rows, yFull, sigma2, rng, priorVar = 25, a0 = 2, b0 = 1) {
  const n = rows.length;
  const p = rows[0].w.length;
  const invSigma2 = 1 / sigma2;
  const priorPrec = 1 / priorVar;

  const prec = Array.from({length: p}, (_, i) =>
    Array.from({length: p}, (_, j) => (i === j ? priorPrec : 0))
  );
  const rhs = new Array(p).fill(0);
  for (let i = 0; i < n; i += 1) {
    const w = rows[i].w;
    const yi = yFull[i];
    for (let a = 0; a < p; a += 1) {
      rhs[a] += invSigma2 * w[a] * yi;
      for (let b = 0; b <= a; b += 1) prec[a][b] += invSigma2 * w[a] * w[b];
    }
  }
  for (let a = 0; a < p; a += 1) {
    for (let b = a + 1; b < p; b += 1) prec[a][b] = prec[b][a];
  }

  const L = choleskyLower(prec);
  const mean = solveUpperT(L, solveLower(L, rhs));
  const z = Array.from({length: p}, () => sampleNormal(rng));
  const noise = solveUpperT(L, z);
  const theta = mean.map((m, i) => m + noise[i]);

  let rss = 0;
  for (let i = 0; i < n; i += 1) {
    const err = yFull[i] - dot(rows[i].w, theta);
    rss += err * err;
  }
  const nextSigma2 = (b0 + 0.5 * rss) / sampleGamma(a0 + 0.5 * n, rng);
  return {theta, sigma2: nextSigma2};
}

// Exact 1D grid-approximated full-conditional draw:
//   p(y | R=0, ξ, W, θ) ∝ N(y; μ, σ²) · logistic(baseEta - φ y)
function sampleTiltedYMis(mu, sigma, baseEta, phi, rng) {
  if (Math.abs(phi) < 1e-8) return mu + sigma * sampleNormal(rng);
  const gridN = 41;
  const lo = mu - 5 * sigma;
  const hi = mu + 5 * sigma;
  const step = (hi - lo) / (gridN - 1);
  const logW = new Float64Array(gridN);
  let maxLog = -Infinity;
  for (let g = 0; g < gridN; g += 1) {
    const y = lo + g * step;
    const z = (y - mu) / sigma;
    const eta = baseEta - phi * y;
    const lw = -0.5 * z * z - softplus(-eta);
    logW[g] = lw;
    if (lw > maxLog) maxLog = lw;
  }
  let total = 0;
  const w = new Float64Array(gridN);
  for (let g = 0; g < gridN; g += 1) {
    w[g] = Math.exp(logW[g] - maxLog);
    total += w[g];
  }
  let u = rng() * total;
  let chosen = gridN - 1;
  for (let g = 0; g < gridN; g += 1) {
    u -= w[g];
    if (u <= 0) {
      chosen = g;
      break;
    }
  }
  const jitter = (rng() - 0.5) * step;
  return lo + chosen * step + jitter;
}

// Independence MH update for θ_r = (a_r, β̃_1..β̃_K, φ) using exact (K+2)-D Laplace proposal
function sampleMissingnessParams(rows, r, yFull, current, rng, priorVar = 25) {
  const n = rows.length;
  const dim = current.length;
  const priorPrec = 1 / priorVar;
  const xR = new Array(n);
  for (let i = 0; i < n; i += 1) {
    xR[i] = [1, ...rows[i].xi, -yFull[i]];
  }

  const logPost = v => {
    let lp = -0.5 * priorPrec * dot(v, v);
    for (let i = 0; i < n; i += 1) {
      const m = 1 - r[i];
      const eta = dot(xR[i], v);
      lp += m * eta - softplus(eta);
    }
    return lp;
  };

  let mode = current.slice();
  let H;
  for (let it = 0; it < 10; it += 1) {
    const g = mode.map(v => -priorPrec * v);
    H = Array.from({length: dim}, (_, a) =>
      Array.from({length: dim}, (_, b) => (a === b ? priorPrec : 0))
    );
    for (let i = 0; i < n; i += 1) {
      const xr = xR[i];
      const p0 = logistic(dot(xr, mode));
      const diff = (1 - r[i]) - p0;
      const wt = p0 * (1 - p0);
      for (let a = 0; a < dim; a += 1) {
        g[a] += diff * xr[a];
        for (let b = 0; b <= a; b += 1) H[a][b] += wt * xr[a] * xr[b];
      }
    }
    for (let a = 0; a < dim; a += 1) {
      for (let b = a + 1; b < dim; b += 1) H[a][b] = H[b][a];
    }
    const delta = choleskySolver(H, 0).solve(g);
    mode = mode.map((v, j) => v + Math.max(-2, Math.min(2, delta[j])));
    if (Math.sqrt(dot(delta, delta)) < 1e-5) break;
  }

  const inflate = 1.25;
  const scaledH = H.map(row => row.map(v => v / inflate));
  const L = choleskyLower(scaledH);
  const step = solveUpperT(L, Array.from({length: dim}, () => sampleNormal(rng)));
  const prop = mode.map((v, j) => v + step[j]);

  const logProp = v => {
    const d = v.map((val, j) => val - mode[j]);
    let quad = 0;
    for (let a = 0; a < dim; a += 1) {
      for (let b = 0; b < dim; b += 1) quad += d[a] * H[a][b] * d[b];
    }
    return -0.5 * (quad / inflate);
  };

  const logAlpha = logPost(prop) - logPost(current) + logProp(current) - logProp(prop);
  if (Math.log(Math.max(1e-12, rng())) < logAlpha) return prop;
  return current;
}

/**
 * Run both Ignorable (φ ≡ 0) and Nonignorable (Eq. 5.14 Exponential Tilting + IV) Bayesian Data Augmentation
 * starting from the exact same complete-case initialization.
 */
export function runSoiDataAugmentation(dataset, missingness, options = {}) {
  const sweeps = options.sweeps ?? dataset.config.sweeps;
  const burnIn = options.burnIn ?? dataset.config.burnIn;
  const seed = options.seed ?? 620699;
  const k = dataset.config.k;
  const {rows} = dataset;
  const {r, observedIdx, missingIdx} = missingness;

  const init = fitCompleteCaseRidge(rows, observedIdx);
  const initBeta = init.theta.slice(1, 1 + k);

  function runChain(nonignorable, chainSeed) {
    const rng = mulberry32(chainSeed);
    let theta = init.theta.slice();
    let sigma2 = init.sigma2;
    let thetaR = new Array(k + 2).fill(0);
    thetaR[0] = Math.log(missingness.observedRate / Math.max(1e-6, 1 - missingness.observedRate));
    const yFull = rows.map(row => row.y);

    const history = [{
      step: 0,
      beta: initBeta.slice(),
      meanBeta: initBeta.slice(),
      phi: 0,
      meanPhi: 0,
      sigma: Math.sqrt(sigma2)
    }];

    const betaAcc = new Array(k).fill(0);
    let phiAcc = 0;
    let accCount = 0;

    for (let s = 1; s <= sweeps; s += 1) {
      const sigma = Math.sqrt(sigma2);
      const curPhi = nonignorable ? thetaR[k + 1] : 0;
      const curTilde = thetaR.slice(1, 1 + k);

      // (a) Data augmentation: draw Y_mis | R = 0, ξ, Z, θ_y, σ², θ_r
      for (const idx of missingIdx) {
        const mu = dot(rows[idx].w, theta);
        if (nonignorable) {
          const baseEta = thetaR[0] + dot(curTilde, rows[idx].xi);
          yFull[idx] = sampleTiltedYMis(mu, sigma, baseEta, curPhi, rng);
        } else {
          yFull[idx] = mu + sigma * sampleNormal(rng);
        }
      }

      // (b) Conjugate Gibbs update for θ_y, σ²
      const reg = sampleRegressionParams(rows, yFull, sigma2, rng);
      theta = reg.theta;
      sigma2 = reg.sigma2;

      // (c) Independence MH update for full θ_r = (a_r, β̃_1..β̃_K, φ) under Eq. (5.14)
      if (nonignorable) {
        thetaR = sampleMissingnessParams(rows, r, yFull, thetaR, rng);
      }

      const curBeta = theta.slice(1, 1 + k);
      const sampledPhi = nonignorable ? thetaR[k + 1] : 0;

      if (s > burnIn) {
        if (s === burnIn + 1) {
          betaAcc.fill(0);
          phiAcc = 0;
          accCount = 0;
        }
        for (let j = 0; j < k; j += 1) betaAcc[j] += curBeta[j];
        phiAcc += sampledPhi;
        accCount += 1;
      } else {
        const w = 0.25;
        if (s === 1) {
          for (let j = 0; j < k; j += 1) betaAcc[j] = curBeta[j];
          phiAcc = sampledPhi;
        } else {
          for (let j = 0; j < k; j += 1) betaAcc[j] = (1 - w) * betaAcc[j] + w * curBeta[j];
          phiAcc = (1 - w) * phiAcc + w * sampledPhi;
        }
        accCount = 1;
      }

      history.push({
        step: s,
        beta: curBeta,
        meanBeta: betaAcc.map(v => v / accCount),
        phi: sampledPhi,
        meanPhi: phiAcc / accCount,
        sigma: Math.sqrt(sigma2)
      });
    }
    return history;
  }

  return {
    ignorable: runChain(false, seed),
    nonignorable: runChain(true, seed + 17),
    completeCaseBeta: initBeta
  };
}
