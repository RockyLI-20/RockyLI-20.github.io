// BART for Heterogeneous Mediation Analysis (STAT 6206 Ch 7 §7.3; Sun & Song, 2024)
// Compares Constant Linear Mediation against Two-Stage Bayesian Backfitting BART Mediation:
//   Mediator: M_i = u_M(X_i) + tau_M(X_i) A_i + eps_M
//   Outcome:  Y_i = u_Y(X_i) + gamma_m M_i + tau_Y(X_i) A_i + eps_Y
// yielding individualized conditional direct Omega_DE(x) = tau_Y(x) and
// conditional indirect Omega_IE(x) = gamma_m * tau_M(x).

export const BART_MED_DEFAULTS = Object.freeze({
  heterogeneity: 1.5,    // h in {0.0, 0.5, 1.0, 1.5}
  confounding: 1.0,      // c in {0.0, 0.5, 1.0, 1.5}
  replications: 30,
  maxReplications: 50,
  n: 300,                // n_training = 300 per cohort
  sigmaM: 0.5,
  sigmaY: 0.5,
  gammaM: 1.0,
  xMin: -2,
  xMax: 2,
  nBins: 36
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
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}

export function trueDirectEffect(x, h) {
  return 1.0 - 0.5 * h * Math.tanh(1.5 * x);
}

export function trueIndirectEffect(x, h) {
  return BART_MED_DEFAULTS.gammaM * (1.0 + h * Math.tanh(1.5 * x));
}

function trueBaselineM(x) {
  return 0.5 * x * x;
}

function trueBaselineY(x) {
  return 1.0 * Math.sin(x);
}

export function generateBartMedPool(maxReps = BART_MED_DEFAULTS.maxReplications, n = BART_MED_DEFAULTS.n) {
  const rng = mulberry32(20260703);
  const normal = makeNormal(rng);

  const gridX = new Float64Array(61);
  for (let i = 0; i < gridX.length; i += 1) {
    gridX[i] = BART_MED_DEFAULTS.xMin + ((BART_MED_DEFAULTS.xMax - BART_MED_DEFAULTS.xMin) * i) / (gridX.length - 1);
  }

  const cohorts = [];
  for (let r = 0; r < maxReps; r += 1) {
    const X = new Float64Array(n);
    const uA = new Float64Array(n);
    const eM = new Float64Array(n);
    const eY = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      X[i] = BART_MED_DEFAULTS.xMin + (BART_MED_DEFAULTS.xMax - BART_MED_DEFAULTS.xMin) * rng();
      uA[i] = rng();
      eM[i] = BART_MED_DEFAULTS.sigmaM * normal();
      eY[i] = BART_MED_DEFAULTS.sigmaY * normal();
    }
    cohorts.push({X, uA, eM, eY});
  }
  return {maxReps, n, gridX, cohorts};
}

// Fast 1D binned Bayesian Backfitting BART (two ensembles: baseline u(x) + modifier tau(x)*A)
function buildBinInfo(X, nBins, xMin, xMax) {
  const n = X.length;
  const binOf = new Int32Array(n);
  const invSpan = nBins / (xMax - xMin);
  for (let i = 0; i < n; i += 1) {
    let b = Math.floor((X[i] - xMin) * invSpan);
    if (b < 0) b = 0;
    else if (b >= nBins) b = nBins - 1;
    binOf[i] = b;
  }
  return binOf;
}

function makeStump() {
  return {leaf: true, depth: 0, mu: 0, cut: 0, left: null, right: null};
}

function evalTreeBin(node, b) {
  let cur = node;
  while (!cur.leaf) {
    cur = b <= cur.cut ? cur.left : cur.right;
  }
  return cur.mu;
}

function collectLeaves(node, lo, hi, out) {
  if (node.leaf) {
    out.push({node, lo, hi});
    return;
  }
  collectLeaves(node.left, lo, node.cut, out);
  collectLeaves(node.right, node.cut + 1, hi, out);
}

function collectPrunable(node, lo, hi, out) {
  if (node.leaf) return;
  if (node.left.leaf && node.right.leaf) {
    out.push({node, lo, hi});
    return;
  }
  collectPrunable(node.left, lo, node.cut, out);
  collectPrunable(node.right, node.cut + 1, hi, out);
}

function leafLogLik(count, sumR, sigma2, sigmaMu2) {
  if (count === 0) return 0;
  const denom = sigma2 + count * sigmaMu2;
  return 0.5 * Math.log(sigma2 / denom) + (sigmaMu2 * sumR * sumR) / (2 * sigma2 * denom);
}

function rangeSum(prefix, lo, hi) {
  return prefix[hi + 1] - prefix[lo];
}

function splitPriorProb(depth) {
  return 0.95 / Math.pow(1 + depth, 2);
}

// One MH grow/prune/change + conjugate leaf draw step on binned sufficient statistics
function updateBinnedTree(tree, nBins, prefCnt, prefSum, sigma2, sigmaMu2, rng, normal) {
  const leaves = [];
  collectLeaves(tree, 0, nBins - 1, leaves);
  const prunable = [];
  collectPrunable(tree, 0, nBins - 1, prunable);

  const uMove = rng();
  if (uMove < 0.45) {
    // GROW move
    const growable = leaves.filter(l => l.hi > l.lo && l.node.depth < 3);
    if (growable.length > 0) {
      const pick = growable[Math.floor(rng() * growable.length)];
      const cut = pick.lo + Math.floor(rng() * (pick.hi - pick.lo));
      const cAll = rangeSum(prefCnt, pick.lo, pick.hi);
      const sAll = rangeSum(prefSum, pick.lo, pick.hi);
      const cL = rangeSum(prefCnt, pick.lo, cut);
      const sL = rangeSum(prefSum, pick.lo, cut);
      const cR = cAll - cL;
      const sR = sAll - sL;
      if (cL >= 2 && cR >= 2) {
        const d = pick.node.depth;
        const pSplit = splitPriorProb(d);
        const pChild = splitPriorProb(d + 1);
        const logPriorRatio = Math.log(pSplit) + 2 * Math.log(1 - pChild) - Math.log(1 - pSplit);
        const logLikRatio =
          leafLogLik(cL, sL, sigma2, sigmaMu2) +
          leafLogLik(cR, sR, sigma2, sigmaMu2) -
          leafLogLik(cAll, sAll, sigma2, sigmaMu2);
        const logRatio = logPriorRatio + logLikRatio;
        if (Math.log(Math.max(1e-12, rng())) < logRatio) {
          pick.node.leaf = false;
          pick.node.cut = cut;
          pick.node.left = {leaf: true, depth: d + 1, mu: 0, cut: 0, left: null, right: null};
          pick.node.right = {leaf: true, depth: d + 1, mu: 0, cut: 0, left: null, right: null};
        }
      }
    }
  } else if (uMove < 0.85 && prunable.length > 0) {
    // PRUNE move
    const pick = prunable[Math.floor(rng() * prunable.length)];
    const cAll = rangeSum(prefCnt, pick.lo, pick.hi);
    const sAll = rangeSum(prefSum, pick.lo, pick.hi);
    const cL = rangeSum(prefCnt, pick.lo, pick.node.cut);
    const sL = rangeSum(prefSum, pick.lo, pick.node.cut);
    const cR = cAll - cL;
    const sR = sAll - sL;
    const d = pick.node.depth;
    const pSplit = splitPriorProb(d);
    const pChild = splitPriorProb(d + 1);
    const logPriorRatio = Math.log(1 - pSplit) - Math.log(pSplit) - 2 * Math.log(1 - pChild);
    const logLikRatio =
      leafLogLik(cAll, sAll, sigma2, sigmaMu2) -
      leafLogLik(cL, sL, sigma2, sigmaMu2) -
      leafLogLik(cR, sR, sigma2, sigmaMu2);
    if (Math.log(Math.max(1e-12, rng())) < logPriorRatio + logLikRatio) {
      pick.node.leaf = true;
      pick.node.left = null;
      pick.node.right = null;
    }
  } else if (prunable.length > 0) {
    // CHANGE split cut
    const pick = prunable[Math.floor(rng() * prunable.length)];
    if (pick.hi > pick.lo) {
      const newCut = pick.lo + Math.floor(rng() * (pick.hi - pick.lo));
      const cL0 = rangeSum(prefCnt, pick.lo, pick.node.cut);
      const sL0 = rangeSum(prefSum, pick.lo, pick.node.cut);
      const cR0 = rangeSum(prefCnt, pick.node.cut + 1, pick.hi);
      const sR0 = rangeSum(prefSum, pick.node.cut + 1, pick.hi);
      const cL1 = rangeSum(prefCnt, pick.lo, newCut);
      const sL1 = rangeSum(prefSum, pick.lo, newCut);
      const cR1 = rangeSum(prefCnt, newCut + 1, pick.hi);
      const sR1 = rangeSum(prefSum, newCut + 1, pick.hi);
      if (cL1 >= 2 && cR1 >= 2) {
        const ll0 = leafLogLik(cL0, sL0, sigma2, sigmaMu2) + leafLogLik(cR0, sR0, sigma2, sigmaMu2);
        const ll1 = leafLogLik(cL1, sL1, sigma2, sigmaMu2) + leafLogLik(cR1, sR1, sigma2, sigmaMu2);
        if (Math.log(Math.max(1e-12, rng())) < ll1 - ll0) {
          pick.node.cut = newCut;
        }
      }
    }
  }

  // Conjugate Gibbs leaf draw
  const finalLeaves = [];
  collectLeaves(tree, 0, nBins - 1, finalLeaves);
  for (let l = 0; l < finalLeaves.length; l += 1) {
    const lf = finalLeaves[l];
    const cnt = rangeSum(prefCnt, lf.lo, lf.hi);
    const sum = rangeSum(prefSum, lf.lo, lf.hi);
    const postVar = 1 / (cnt / sigma2 + 1 / sigmaMu2);
    const postMean = postVar * (sum / sigma2);
    lf.node.mu = postMean + Math.sqrt(postVar) * normal();
  }
}

// Fit Two-BART model: Z_i = intercept + u(X_i) + tau(X_i) * A_i + (optional gamma * M_i) + eps_i
function fitTwoBartStage(X, A, target, MOpt, gridBins, opts) {
  const n = X.length;
  const nBins = BART_MED_DEFAULTS.nBins;
  const binOf = buildBinInfo(X, nBins, BART_MED_DEFAULTS.xMin, BART_MED_DEFAULTS.xMax);

  const J = opts.numBaseTrees ?? 10;
  const H = opts.numTauTrees ?? 8;
  const burnIn = opts.burnIn ?? 22;
  const nSweeps = opts.nSweeps ?? 36;
  const rng = mulberry32(opts.seed ?? 7711);
  const normal = makeNormal(rng);

  // Center target
  let tMean = 0;
  for (let i = 0; i < n; i += 1) tMean += target[i];
  tMean /= n;
  const yC = new Float64Array(n);
  let yVar = 0;
  for (let i = 0; i < n; i += 1) {
    yC[i] = target[i] - tMean;
    yVar += yC[i] * yC[i];
  }
  const yRange = Math.max(1.0, 2.5 * Math.sqrt(yVar / n));
  const sigmaMuBase2 = Math.pow(yRange / (2 * 2.0 * Math.sqrt(J)), 2);
  const sigmaMuTau2 = Math.pow(yRange / (2 * 2.5 * Math.sqrt(H)), 2);

  // Bin counts for baseline (all obs) and treated (A == 1)
  const prefCntAll = new Float64Array(nBins + 1);
  const prefCntA1 = new Float64Array(nBins + 1);
  for (let i = 0; i < n; i += 1) {
    prefCntAll[binOf[i] + 1] += 1;
    if (A[i] === 1) prefCntA1[binOf[i] + 1] += 1;
  }
  for (let b = 1; b <= nBins; b += 1) {
    prefCntAll[b] += prefCntAll[b - 1];
    prefCntA1[b] += prefCntA1[b - 1];
  }

  const baseTrees = Array.from({length: J}, () => makeStump());
  const tauTrees = Array.from({length: H}, () => makeStump());
  const basePreds = Array.from({length: J}, () => new Float64Array(n));
  const tauPreds = Array.from({length: H}, () => new Float64Array(n));
  const sumBase = new Float64Array(n);
  const sumTau = new Float64Array(n);

  let gammaM = MOpt ? 1.0 : 0.0;
  let sigma2 = 0.35;

  const prefSum = new Float64Array(nBins + 1);
  const gridTauSum = new Float64Array(gridBins.length);
  const indivTauSum = new Float64Array(n);
  let gammaSum = 0;

  const totalIter = burnIn + nSweeps;
  for (let it = 0; it < totalIter; it += 1) {
    // 1. Update baseline trees u(x)
    for (let j = 0; j < J; j += 1) {
      prefSum.fill(0);
      const bp = basePreds[j];
      for (let i = 0; i < n; i += 1) {
        const res = yC[i] - (sumBase[i] - bp[i]) - A[i] * sumTau[i] - (MOpt ? gammaM * MOpt[i] : 0);
        prefSum[binOf[i] + 1] += res;
      }
      for (let b = 1; b <= nBins; b += 1) prefSum[b] += prefSum[b - 1];
      updateBinnedTree(baseTrees[j], nBins, prefCntAll, prefSum, sigma2, sigmaMuBase2, rng, normal);
      for (let i = 0; i < n; i += 1) {
        const nv = evalTreeBin(baseTrees[j], binOf[i]);
        sumBase[i] += nv - bp[i];
        bp[i] = nv;
      }
    }

    // 2. Update treatment-modifier trees tau(x) using A_i == 1 observations
    for (let h = 0; h < H; h += 1) {
      prefSum.fill(0);
      const tp = tauPreds[h];
      for (let i = 0; i < n; i += 1) {
        if (A[i] !== 1) continue;
        const res = yC[i] - sumBase[i] - (sumTau[i] - tp[i]) - (MOpt ? gammaM * MOpt[i] : 0);
        prefSum[binOf[i] + 1] += res;
      }
      for (let b = 1; b <= nBins; b += 1) prefSum[b] += prefSum[b - 1];
      updateBinnedTree(tauTrees[h], nBins, prefCntA1, prefSum, sigma2, sigmaMuTau2, rng, normal);
      for (let i = 0; i < n; i += 1) {
        const nv = evalTreeBin(tauTrees[h], binOf[i]);
        sumTau[i] += nv - tp[i];
        tp[i] = nv;
      }
    }

    // 3. Conjugate Gibbs update for mediator slope gamma_m (Stage 2 only)
    if (MOpt) {
      let m2 = 0;
      let mr = 0;
      for (let i = 0; i < n; i += 1) {
        const mi = MOpt[i];
        const res = yC[i] - sumBase[i] - A[i] * sumTau[i];
        m2 += mi * mi;
        mr += mi * res;
      }
      const postVar = 1 / (m2 / sigma2 + 0.01);
      const postMean = postVar * (mr / sigma2);
      gammaM = postMean + Math.sqrt(postVar) * normal();
    }

    // 4. Residual variance update (quick conjugate inverse-gamma approximation via normal)
    let rss = 0;
    for (let i = 0; i < n; i += 1) {
      const r = yC[i] - sumBase[i] - A[i] * sumTau[i] - (MOpt ? gammaM * MOpt[i] : 0);
      rss += r * r;
    }
    sigma2 = Math.max(0.08, (rss + 0.5) / (n + 2));

    // Accumulate posterior draws after burn-in
    if (it >= burnIn) {
      gammaSum += gammaM;
      for (let g = 0; g < gridBins.length; g += 1) {
        let s = 0;
        const gb = gridBins[g];
        for (let h = 0; h < H; h += 1) s += evalTreeBin(tauTrees[h], gb);
        gridTauSum[g] += s;
      }
      for (let i = 0; i < n; i += 1) {
        indivTauSum[i] += sumTau[i];
      }
    }
  }

  const gridTau = Float64Array.from(gridTauSum, v => v / nSweeps);
  const indivTau = Float64Array.from(indivTauSum, v => v / nSweeps);
  return {gridTau, indivTau, gammaHat: gammaSum / nSweeps};
}

// Constant Linear Mediation (Baron-Kenny OLS adjusting linearly for X)
function fitLinearMediation(X, A, M, Y) {
  const n = X.length;
  // OLS M ~ 1 + A + X  (3x3 normal equations)
  const solve3 = (a, b) => {
    const M3 = a.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < 3; c += 1) {
      let piv = c;
      for (let r = c + 1; r < 3; r += 1) if (Math.abs(M3[r][c]) > Math.abs(M3[piv][c])) piv = r;
      [M3[c], M3[piv]] = [M3[piv], M3[c]];
      const d = M3[c][c] || 1e-12;
      for (let k = c; k <= 3; k += 1) M3[c][k] /= d;
      for (let r = 0; r < 3; r += 1) {
        if (r === c) continue;
        const f = M3[r][c];
        for (let k = c; k <= 3; k += 1) M3[r][k] -= f * M3[c][k];
      }
    }
    return M3.map(r => r[3]);
  };
  const solve4 = (a, b) => {
    const M4 = a.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < 4; c += 1) {
      let piv = c;
      for (let r = c + 1; r < 4; r += 1) if (Math.abs(M4[r][c]) > Math.abs(M4[piv][c])) piv = r;
      [M4[c], M4[piv]] = [M4[piv], M4[c]];
      const d = M4[c][c] || 1e-12;
      for (let k = c; k <= 4; k += 1) M4[c][k] /= d;
      for (let r = 0; r < 4; r += 1) {
        if (r === c) continue;
        const f = M4[r][c];
        for (let k = c; k <= 4; k += 1) M4[r][k] -= f * M4[c][k];
      }
    }
    return M4.map(r => r[4]);
  };

  const Xm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const bm = [0, 0, 0];
  const Xy = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  const by = [0, 0, 0, 0];

  for (let i = 0; i < n; i += 1) {
    const rm = [1, A[i], X[i]];
    const ry = [1, A[i], M[i], X[i]];
    for (let r = 0; r < 3; r += 1) {
      bm[r] += rm[r] * M[i];
      for (let c = 0; c < 3; c += 1) Xm[r][c] += rm[r] * rm[c];
    }
    for (let r = 0; r < 4; r += 1) {
      by[r] += ry[r] * Y[i];
      for (let c = 0; c < 4; c += 1) Xy[r][c] += ry[r] * ry[c];
    }
  }
  const coefM = solve3(Xm, bm);
  const coefY = solve4(Xy, by);
  const direct = coefY[1];
  const indirect = coefM[1] * coefY[2];
  return {direct, indirect, total: direct + indirect};
}

export function fitBartMedReplication(pool, repIndex, opts = {}) {
  const h = opts.heterogeneity ?? BART_MED_DEFAULTS.heterogeneity;
  const c = opts.confounding ?? BART_MED_DEFAULTS.confounding;
  const cohort = pool.cohorts[repIndex % pool.cohorts.length];
  const n = pool.n;

  const A = new Uint8Array(n);
  const M = new Float64Array(n);
  const Y = new Float64Array(n);

  for (let i = 0; i < n; i += 1) {
    const x = cohort.X[i];
    const a = cohort.uA[i] < sigmoid(c * x) ? 1 : 0;
    const m = trueBaselineM(x) + (1.0 + h * Math.tanh(1.5 * x)) * a + cohort.eM[i];
    const y = trueBaselineY(x) + BART_MED_DEFAULTS.gammaM * m + trueDirectEffect(x, h) * a + cohort.eY[i];
    A[i] = a;
    M[i] = m;
    Y[i] = y;
  }

  const gridBins = buildBinInfo(pool.gridX, BART_MED_DEFAULTS.nBins, BART_MED_DEFAULTS.xMin, BART_MED_DEFAULTS.xMax);
  const linear = fitLinearMediation(cohort.X, A, M, Y);

  const isRep0 = repIndex === 0;
  const mFit = fitTwoBartStage(cohort.X, A, M, null, gridBins, {
    burnIn: isRep0 ? 30 : 18,
    nSweeps: isRep0 ? 60 : 28,
    seed: 11000 + repIndex * 31
  });
  const yFit = fitTwoBartStage(cohort.X, A, Y, M, gridBins, {
    burnIn: isRep0 ? 30 : 18,
    nSweeps: isRep0 ? 60 : 28,
    seed: 22000 + repIndex * 37
  });

  const gridDirect = yFit.gridTau;
  const gridIndirect = Float64Array.from(mFit.gridTau, v => yFit.gammaHat * v);
  const indivDirect = yFit.indivTau;
  const indivIndirect = Float64Array.from(mFit.indivTau, v => yFit.gammaHat * v);

  // Curve RMSE on gridX for both Direct & Indirect effects
  let sqLinD = 0;
  let sqLinI = 0;
  let sqBartD = 0;
  let sqBartI = 0;
  for (let g = 0; g < pool.gridX.length; g += 1) {
    const x = pool.gridX[g];
    const td = trueDirectEffect(x, h);
    const ti = trueIndirectEffect(x, h);
    sqLinD += (linear.direct - td) ** 2;
    sqLinI += (linear.indirect - ti) ** 2;
    sqBartD += (gridDirect[g] - td) ** 2;
    sqBartI += (gridIndirect[g] - ti) ** 2;
  }
  const G = pool.gridX.length;

  return {
    repIndex,
    linear,
    bart: {
      gridDirect,
      gridIndirect,
      indivDirect,
      indivIndirect,
      gammaHat: yFit.gammaHat,
      directRmse: Math.sqrt(sqBartD / G),
      indirectRmse: Math.sqrt(sqBartI / G)
    },
    linearDirectRmse: Math.sqrt(sqLinD / G),
    linearIndirectRmse: Math.sqrt(sqLinI / G)
  };
}
