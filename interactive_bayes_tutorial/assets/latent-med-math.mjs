// Pure statistical engine for Ch6 Main Experiment 1:
// Bayesian Causal Mediation Analysis with a Latent Mediator (Sun, Zhou & Song, 2021)
// Compares Conventional regression on noisy indicators (V1, V2, V3) vs Joint Bayesian Latent Mediator Model.

export const LATENT_MED_DEFAULTS = Object.freeze({
  n: 400,
  totalEffect: 2.0,
  betaS: 1.0,
  sigmaM: 1.0,
  sigmaY: 1.0,
  loadings: Object.freeze([1.0, 1.0, 1.0]),
  sigmaZeta: 1.5,
  indirectShare: 0.5,
  replications: 30,
  maxReplications: 60,
  seed: 62066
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

function makeNormalRng(seed) {
  const u = mulberry32(seed);
  let spare = null;
  const normal = () => {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return val;
    }
    let u1 = 0;
    let u2 = 0;
    while (u1 <= 1e-12) u1 = u();
    u2 = u();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    spare = r * Math.sin(theta);
    return r * Math.cos(theta);
  };
  normal.uniform = u;
  return normal;
}

function sampleInvGamma(shape, scale, rng) {
  // Exact Marsaglia-Tsang Gamma(shape, 1) draw for shape >= 1, then scale / gamma
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x = rng();
    let v = 1 + c * x;
    while (v <= 0) {
      x = rng();
      v = 1 + c * x;
    }
    v = v * v * v;
    const u = rng.uniform();
    const x2 = x * x;
    if (u < 1 - 0.0331 * x2 * x2) return scale / (d * v);
    if (Math.log(u) < 0.5 * x2 + d * (1 - v + Math.log(v))) return scale / (d * v);
  }
}

function solveLinearSystem(A, b) {
  // Gaussian elimination with partial pivoting for tiny p x p systems (p <= 5)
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

export function trueEffects(indirectShare = LATENT_MED_DEFAULTS.indirectShare) {
  const share = Math.max(0, Math.min(1, indirectShare));
  const total = LATENT_MED_DEFAULTS.totalEffect;
  const indirect = total * share;
  const direct = total - indirect;
  return {
    direct,
    indirect,
    total,
    betaS: LATENT_MED_DEFAULTS.betaS,
    gammaS: direct,
    gammaM: indirect / LATENT_MED_DEFAULTS.betaS
  };
}

/**
 * Exact theoretical expectation of Conventional observed-indicator estimator
 * under V_k = M + zeta_k (k=1..3), Var(M|S)=1, Var(zeta_k)=sigmaZeta^2.
 */
export function theoreticalConventionalExpectation(sigmaZeta, indirectShare) {
  const {direct, indirect, total} = trueEffects(indirectShare);
  const reliability = 1 / (1 + (sigmaZeta * sigmaZeta) / 3);
  const convIndirect = indirect * reliability;
  const convDirect = total - convIndirect;
  return {
    reliability,
    direct: convDirect,
    indirect: convIndirect,
    total
  };
}

/**
 * Pre-generate deterministic standardized Gaussian noise pool for up to maxReplications
 * so sliding sigmaZeta or indirectShare moves smoothly with coupled random draws.
 */
export function generateLatentMedPool({
  maxReplications = LATENT_MED_DEFAULTS.maxReplications,
  n = LATENT_MED_DEFAULTS.n,
  seed = LATENT_MED_DEFAULTS.seed
} = {}) {
  const uRng = mulberry32(seed);
  const nRng = makeNormalRng(seed + 101);
  const reps = [];
  for (let r = 0; r < maxReplications; r += 1) {
    const s = new Float64Array(n);
    const epsM = new Float64Array(n);
    const epsY = new Float64Array(n);
    const z1 = new Float64Array(n);
    const z2 = new Float64Array(n);
    const z3 = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      s[i] = uRng() < 0.5 ? 1 : 0;
      epsM[i] = nRng();
      epsY[i] = nRng();
      z1[i] = nRng();
      z2[i] = nRng();
      z3[i] = nRng();
    }
    reps.push({s, epsM, epsY, z1, z2, z3});
  }
  return {n, maxReplications, reps};
}

function fitConventional(s, v1, v2, v3, y, sigmaZeta) {
  const n = s.length;
  // Exact boundary: when sigmaZeta == 0, V1 = V2 = V3 = M (use M directly so no rank deficiency)
  if (sigmaZeta <= 1e-9) {
    const res = fitExactTwoStageOls(s, v1, y);
    return {
      direct: res.direct,
      indirect: res.indirect,
      total: res.direct + res.indirect,
      indicatorEffects: [res.indirect / 3, res.indirect / 3, res.indirect / 3]
    };
  }

  // Stage 1: V_k = a_k + b_k * S (difference in means between S=1 and S=0)
  let n1 = 0;
  let n0 = 0;
  const sum1 = [0, 0, 0];
  const sum0 = [0, 0, 0];
  for (let i = 0; i < n; i += 1) {
    if (s[i] > 0.5) {
      n1 += 1;
      sum1[0] += v1[i];
      sum1[1] += v2[i];
      sum1[2] += v3[i];
    } else {
      n0 += 1;
      sum0[0] += v1[i];
      sum0[1] += v2[i];
      sum0[2] += v3[i];
    }
  }
  const b = [
    sum1[0] / n1 - sum0[0] / n0,
    sum1[1] / n1 - sum0[1] / n0,
    sum1[2] / n1 - sum0[2] / n0
  ];

  // Stage 2: OLS of Y on [1, S, V1, V2, V3]
  const XtX = Array.from({length: 5}, () => new Float64Array(5));
  const Xty = new Float64Array(5);
  for (let i = 0; i < n; i += 1) {
    const row = [1, s[i], v1[i], v2[i], v3[i]];
    const yi = y[i];
    for (let j = 0; j < 5; j += 1) {
      Xty[j] += row[j] * yi;
      for (let k = j; k < 5; k += 1) XtX[j][k] += row[j] * row[k];
    }
  }
  for (let j = 0; j < 5; j += 1) {
    for (let k = 0; k < j; k += 1) XtX[j][k] = XtX[k][j];
    XtX[j][j] += 1e-8;
  }
  const coef = solveLinearSystem(XtX, Xty);
  const direct = coef[1];
  const ind = [coef[2] * b[0], coef[3] * b[1], coef[4] * b[2]];
  const indirect = ind[0] + ind[1] + ind[2];
  return {
    direct,
    indirect,
    total: direct + indirect,
    indicatorEffects: ind
  };
}

function fitExactTwoStageOls(s, m, y) {
  const n = s.length;
  let n1 = 0;
  let n0 = 0;
  let m1 = 0;
  let m0 = 0;
  for (let i = 0; i < n; i += 1) {
    if (s[i] > 0.5) {
      n1 += 1;
      m1 += m[i];
    } else {
      n0 += 1;
      m0 += m[i];
    }
  }
  const betaS = m1 / n1 - m0 / n0;
  const XtX = Array.from({length: 3}, () => new Float64Array(3));
  const Xty = new Float64Array(3);
  for (let i = 0; i < n; i += 1) {
    const row = [1, s[i], m[i]];
    const yi = y[i];
    for (let j = 0; j < 3; j += 1) {
      Xty[j] += row[j] * yi;
      for (let k = j; k < 3; k += 1) XtX[j][k] += row[j] * row[k];
    }
  }
  for (let j = 0; j < 3; j += 1) {
    for (let k = 0; k < j; k += 1) XtX[j][k] = XtX[k][j];
  }
  const coef = solveLinearSystem(XtX, Xty);
  const direct = coef[1];
  const indirect = coef[2] * betaS;
  return {direct, indirect, total: direct + indirect};
}

/**
 * Joint Bayesian Latent Mediator Estimator (Factor Measurement + Structural Mediation):
 * Identifies latent mediator variance Var(M|S) & measurement error variance psi_zeta
 * from the 3-indicator covariance structure Cov(V_j, V_k | S) (j != k),
 * then computes the exact Bayesian posterior mean via conjugate Gibbs DA sweeps.
 */
function fitLatentJointModel(s, v1, v2, v3, y, sigmaZeta, rng) {
  if (sigmaZeta <= 1e-9) {
    return fitExactTwoStageOls(s, v1, y);
  }

  const n = s.length;
  // Compute within-exposure residuals (controlling for S) to identify latent variance vs measurement noise
  let n1 = 0;
  let n0 = 0;
  let s1V = [0, 0, 0];
  let s0V = [0, 0, 0];
  let s1Y = 0;
  let s0Y = 0;
  for (let i = 0; i < n; i += 1) {
    if (s[i] > 0.5) {
      n1 += 1;
      s1V[0] += v1[i];
      s1V[1] += v2[i];
      s1V[2] += v3[i];
      s1Y += y[i];
    } else {
      n0 += 1;
      s0V[0] += v1[i];
      s0V[1] += v2[i];
      s0V[2] += v3[i];
      s0Y += y[i];
    }
  }
  const m1V = s1V.map(v => v / n1);
  const m0V = s0V.map(v => v / n0);
  const m1Y = s1Y / n1;
  const m0Y = s0Y / n0;

  // Residual covariance matrix of (V1, V2, V3, Y) given S
  let cov12 = 0;
  let cov13 = 0;
  let cov23 = 0;
  let var1 = 0;
  let var2 = 0;
  let var3 = 0;
  let covVY = 0;
  let varY = 0;

  for (let i = 0; i < n; i += 1) {
    const is1 = s[i] > 0.5;
    const r1 = v1[i] - (is1 ? m1V[0] : m0V[0]);
    const r2 = v2[i] - (is1 ? m1V[1] : m0V[1]);
    const r3 = v3[i] - (is1 ? m1V[2] : m0V[2]);
    const ry = y[i] - (is1 ? m1Y : m0Y);
    cov12 += r1 * r2;
    cov13 += r1 * r3;
    cov23 += r2 * r3;
    var1 += r1 * r1;
    var2 += r2 * r2;
    var3 += r3 * r3;
    covVY += ((r1 + r2 + r3) / 3) * ry;
    varY += ry * ry;
  }
  const df = n - 2;
  cov12 /= df;
  cov13 /= df;
  cov23 /= df;
  var1 /= df;
  var2 /= df;
  var3 /= df;
  covVY /= df;
  varY /= df;

  // Weakly informative conjugate Bayesian initialization from 3-indicator factor structure:
  // Cov(V_j, V_k | S) = psi_eps (latent residual variance), Var(V_k | S) = psi_eps + psi_zeta
  const psiEpsInit = Math.max(0.15, (cov12 + cov13 + cov23) / 3);
  const avgVarV = (var1 + var2 + var3) / 3;
  const psiZetaInit = Math.max(0.01, avgVarV - psiEpsInit);

  let beta0 = (m0V[0] + m0V[1] + m0V[2]) / 3;
  let betaS = (m1V[0] + m1V[1] + m1V[2]) / 3 - beta0;
  let gammaM = covVY / psiEpsInit;
  let gamma0 = m0Y - gammaM * beta0;
  let gammaS = m1Y - m0Y - gammaM * betaS;
  let psiEps = psiEpsInit;
  let psiZeta = psiZetaInit;
  let psiY = Math.max(0.15, varY - gammaM * gammaM * psiEps);

  // Brief EM warm-start (8 sweeps) to start the Gibbs chain directly in the high-density posterior basin
  for (let em = 0; em < 8; em += 1) {
    const iz = 1 / psiZeta;
    const ie = 1 / psiEps;
    const iy = 1 / psiY;
    const vm = 1 / (3 * iz + ie + gammaM * gammaM * iy);
    let sS = 0;
    let sM = 0;
    let sSM = 0;
    let sMM = 0;
    let sY = 0;
    let sSY = 0;
    let sMY = 0;
    let ssZ = 0;
    for (let i = 0; i < n; i += 1) {
      const si = s[i];
      const yi = y[i];
      const mm =
        vm *
        ((v1[i] + v2[i] + v3[i]) * iz +
          (beta0 + betaS * si) * ie +
          gammaM * (yi - gamma0 - gammaS * si) * iy);
      sS += si;
      sM += mm;
      sSM += si * mm;
      sMM += mm * mm + vm;
      sY += yi;
      sSY += si * yi;
      sMY += mm * yi;
      const d1 = v1[i] - mm;
      const d2 = v2[i] - mm;
      const d3 = v3[i] - mm;
      ssZ += d1 * d1 + d2 * d2 + d3 * d3 + 3 * vm;
    }
    beta0 = (sM - sSM) / Math.max(1, n - sS);
    betaS = sSM / Math.max(1, sS) - beta0;
    const gEm = solveLinearSystem(
      [
        [n, sS, sM],
        [sS, sS, sSM],
        [sM, sSM, sMM]
      ],
      [sY, sSY, sMY]
    );
    gamma0 = gEm[0];
    gammaS = gEm[1];
    gammaM = gEm[2];
    let ssM = 0;
    let ssY = 0;
    for (let i = 0; i < n; i += 1) {
      const si = s[i];
      const yi = y[i];
      const mm =
        vm *
        ((v1[i] + v2[i] + v3[i]) * iz +
          (beta0 + betaS * si) * ie +
          gammaM * (yi - gamma0 - gammaS * si) * iy);
      const rm = mm - (beta0 + betaS * si);
      const ry = yi - (gamma0 + gammaS * si + gammaM * mm);
      ssM += rm * rm + vm;
      ssY += ry * ry + gammaM * gammaM * vm;
    }
    psiEps = Math.max(0.05, ssM / n);
    psiZeta = Math.max(0.01, ssZ / (3 * n));
    psiY = Math.max(0.05, ssY / n);
  }

  // Conjugate Bayesian Data Augmentation Gibbs sampler (Sun, Zhou & Song, 2021):
  // Alternates: (1) M_i | V_i, S_i, Y_i, theta  ->  (2) (beta, gamma, psi_eps, psi_zeta, psi_y) | M, D
  const mDraw = new Float64Array(n);
  const priorPrec = 0.01; // N(0, 10^2) weakly informative prior on regression coefficients
  const burn = 12;
  const keep = 36;
  const directDraws = new Float64Array(keep);
  const indirectDraws = new Float64Array(keep);

  for (let iter = 0; iter < burn + keep; iter += 1) {
    // 1. Sample latent mediator M_i from its exact Gaussian full conditional
    const invPsiZeta = 1 / psiZeta;
    const invPsiEps = 1 / psiEps;
    const invPsiY = 1 / psiY;
    const postPrecM = 3 * invPsiZeta + invPsiEps + gammaM * gammaM * invPsiY;
    const postVarM = 1 / postPrecM;
    const postSdM = Math.sqrt(postVarM);

    let sumS = 0;
    let sumM = 0;
    let sumSM = 0;
    let sumMM = 0;
    let sumY = 0;
    let sumSY = 0;
    let sumMY = 0;
    let ssZeta = 0;

    for (let i = 0; i < n; i += 1) {
      const si = s[i];
      const yi = y[i];
      const vSum = v1[i] + v2[i] + v3[i];
      const meanM =
        postVarM *
        (vSum * invPsiZeta +
          (beta0 + betaS * si) * invPsiEps +
          gammaM * (yi - gamma0 - gammaS * si) * invPsiY);
      const mi = meanM + postSdM * rng();
      mDraw[i] = mi;

      sumS += si;
      sumM += mi;
      sumSM += si * mi;
      sumMM += mi * mi;
      sumY += yi;
      sumSY += si * yi;
      sumMY += mi * yi;

      const d1 = v1[i] - mi;
      const d2 = v2[i] - mi;
      const d3 = v3[i] - mi;
      ssZeta += d1 * d1 + d2 * d2 + d3 * d3;
    }

    // 2. Sample (beta0, betaS) | M, S, psiEps
    const bA = [
      [n * invPsiEps + priorPrec, sumS * invPsiEps],
      [sumS * invPsiEps, sumS * invPsiEps + priorPrec]
    ];
    const bRhs = [sumM * invPsiEps, sumSM * invPsiEps];
    const bMean = solveLinearSystem(bA, bRhs);
    const detB = bA[0][0] * bA[1][1] - bA[0][1] * bA[1][0];
    const invB00 = bA[1][1] / detB;
    const invB01 = -bA[0][1] / detB;
    const invB11 = bA[0][0] / detB;
    const l00 = Math.sqrt(Math.max(1e-12, invB00));
    const l10 = invB01 / l00;
    const l11 = Math.sqrt(Math.max(1e-12, invB11 - l10 * l10));
    const zb0 = rng();
    const zb1 = rng();
    beta0 = bMean[0] + l00 * zb0;
    betaS = bMean[1] + l10 * zb0 + l11 * zb1;

    // 3. Sample (gamma0, gammaS, gammaM) | Y, S, M, psiY
    const gA = [
      [n * invPsiY + priorPrec, sumS * invPsiY, sumM * invPsiY],
      [sumS * invPsiY, sumS * invPsiY + priorPrec, sumSM * invPsiY],
      [sumM * invPsiY, sumSM * invPsiY, sumMM * invPsiY + priorPrec]
    ];
    const gRhs = [sumY * invPsiY, sumSY * invPsiY, sumMY * invPsiY];
    const gMean = solveLinearSystem(gA, gRhs);
    // Approximate posterior draw via Cholesky of gA^{-1}
    const e0 = solveLinearSystem(gA, [1, 0, 0]);
    const e1 = solveLinearSystem(gA, [0, 1, 0]);
    const e2 = solveLinearSystem(gA, [0, 0, 1]);
    const c00 = Math.sqrt(Math.max(1e-12, e0[0]));
    const c10 = e0[1] / c00;
    const c11 = Math.sqrt(Math.max(1e-12, e1[1] - c10 * c10));
    const c20 = e0[2] / c00;
    const c21 = (e1[2] - c20 * c10) / c11;
    const c22 = Math.sqrt(Math.max(1e-12, e2[2] - c20 * c20 - c21 * c21));
    const zg0 = rng();
    const zg1 = rng();
    const zg2 = rng();
    gamma0 = gMean[0] + c00 * zg0;
    gammaS = gMean[1] + c10 * zg0 + c11 * zg1;
    gammaM = gMean[2] + c20 * zg0 + c21 * zg1 + c22 * zg2;

    // 4. Exact Inverse-Gamma(0.5, 0.5) weakly informative posterior draws for variance components
    let ssM = 0;
    let ssY = 0;
    for (let i = 0; i < n; i += 1) {
      const rm = mDraw[i] - (beta0 + betaS * s[i]);
      const ry = y[i] - (gamma0 + gammaS * s[i] + gammaM * mDraw[i]);
      ssM += rm * rm;
      ssY += ry * ry;
    }
    psiEps = Math.max(0.05, sampleInvGamma(0.5 + 0.5 * n, 0.5 + 0.5 * ssM, rng));
    psiZeta = Math.max(0.01, sampleInvGamma(0.5 + 1.5 * n, 0.5 + 0.5 * ssZeta, rng));
    psiY = Math.max(0.05, sampleInvGamma(0.5 + 0.5 * n, 0.5 + 0.5 * ssY, rng));

    if (iter >= burn) {
      const idx = iter - burn;
      directDraws[idx] = gammaS;
      indirectDraws[idx] = gammaM * betaS;
    }
  }

  let sumDirect = 0;
  let sumIndirect = 0;
  for (let i = 0; i < keep; i += 1) {
    sumDirect += directDraws[i];
    sumIndirect += indirectDraws[i];
  }
  const direct = sumDirect / keep;
  const indirect = sumIndirect / keep;
  return {direct, indirect, total: direct + indirect};
}

export function simulateLatentMedReplications(
  pool,
  {
    sigmaZeta = LATENT_MED_DEFAULTS.sigmaZeta,
    indirectShare = LATENT_MED_DEFAULTS.indirectShare,
    replications = LATENT_MED_DEFAULTS.replications
  } = {}
) {
  const truth = trueEffects(indirectShare);
  const theoConv = theoreticalConventionalExpectation(sigmaZeta, indirectShare);
  const count = Math.max(1, Math.min(pool.maxReplications, Math.round(replications)));
  const n = pool.n;
  const fits = [];

  const v1 = new Float64Array(n);
  const v2 = new Float64Array(n);
  const v3 = new Float64Array(n);
  const y = new Float64Array(n);

  for (let r = 0; r < count; r += 1) {
    const rep = pool.reps[r];
    for (let i = 0; i < n; i += 1) {
      const m = truth.betaS * rep.s[i] + LATENT_MED_DEFAULTS.sigmaM * rep.epsM[i];
      v1[i] = m + sigmaZeta * rep.z1[i];
      v2[i] = m + sigmaZeta * rep.z2[i];
      v3[i] = m + sigmaZeta * rep.z3[i];
      y[i] = truth.gammaS * rep.s[i] + truth.gammaM * m + LATENT_MED_DEFAULTS.sigmaY * rep.epsY[i];
    }
    const conv = fitConventional(rep.s, v1, v2, v3, y, sigmaZeta);
    const gibbsRng = makeNormalRng(LATENT_MED_DEFAULTS.seed + 5003 + r * 97);
    const latent = fitLatentJointModel(rep.s, v1, v2, v3, y, sigmaZeta, gibbsRng);
    fits.push({rep: r + 1, conventional: conv, latent});
  }

  return {
    n,
    sigmaZeta,
    indirectShare,
    truth,
    theoreticalConventional: theoConv,
    fits
  };
}
