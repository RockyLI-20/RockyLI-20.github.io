// Pure statistical engine for Ch7 Main Experiment 2:
// BART for Heterogeneous Treatment Effects (Hahn et al., 2020; Henderson et al., 2020; Sun & Song, 2023)
// Two-BART model: Y_i = mu(X_i) + tau(X_i) * A_i + eps_i
// Compares Constant ATE vs BART CATE(x), plus Sorted Individual Effects & Heterogeneity Evidence D_i*.

export const HTE_DEFAULTS = Object.freeze({
  n: 300,
  xMin: -2.0,
  xMax: 2.0,
  sigmaTrue: 0.5,
  ateTrue: 1.0,
  heterogeneity: 1.5, // h: 0.0..2.0 (h = 0 => homogeneous constant ATE = 1.0)
  confounding: 1.0,   // c: 0.0..1.5 (propensity logit(P(A=1|X)) = c * X)
  jMu: 12,            // prognostic BART trees
  hTau: 8,            // treatment-effect BART trees
  kMu: 2.0,
  kTau: 3.0,          // stronger BCF-style shrinkage on tau(x)
  burnIn: 24,
  nSweeps: 30,
  staticBurnIn: 35,
  staticSweeps: 100,
  replications: 30,
  maxReplications: 60,
  seed: 62072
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
    const th = 2 * Math.PI * u2;
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
  normal.uniform = u;
  return normal;
}

function sampleInvGamma(shape, scale, rng) {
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

function sigmoid(z) {
  return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
}

export function truePrognostic(x) {
  return 1.5 * Math.sin(x) + 0.5 * x * x;
}

export function trueCate(x, heterogeneity = HTE_DEFAULTS.heterogeneity) {
  return HTE_DEFAULTS.ateTrue + heterogeneity * Math.tanh(1.5 * x);
}

/**
 * Pre-generate deterministic uniforms/normals so sliding heterogeneity or confounding
 * updates the exact same cohort smoothly without random flicker.
 */
export function generateHtePool({
  n = HTE_DEFAULTS.n,
  xMin = HTE_DEFAULTS.xMin,
  xMax = HTE_DEFAULTS.xMax,
  maxReplications = HTE_DEFAULTS.maxReplications,
  seed = HTE_DEFAULTS.seed
} = {}) {
  const rng = makeRng(seed);
  const nCuts = 25;
  const cutpoints = [];
  for (let c = 1; c <= nCuts; c += 1) {
    cutpoints.push(xMin + ((xMax - xMin) * c) / (nCuts + 1));
  }
  const nBins = nCuts + 1;
  const binMid = new Float64Array(nBins);
  for (let b = 0; b < nBins; b += 1) {
    const lo = b === 0 ? xMin : cutpoints[b - 1];
    const hi = b === nBins - 1 ? xMax : cutpoints[b];
    binMid[b] = 0.5 * (lo + hi);
  }
  const binOfX = x => {
    const idx = Math.floor(((x - xMin) / (xMax - xMin)) * nBins);
    return Math.max(0, Math.min(nBins - 1, idx));
  };

  const cohorts = [];
  for (let r = 0; r < maxReplications; r += 1) {
    const units = [];
    for (let i = 0; i < n; i += 1) {
      const x = xMin + (xMax - xMin) * rng.uniform();
      units.push({
        id: i + 1,
        x,
        bin: binOfX(x),
        uTreat: rng.uniform(),
        eps: rng()
      });
    }
    units.sort((a, b) => a.x - b.x);
    cohorts.push(units);
  }

  const nGrid = 101;
  const grid = new Float64Array(nGrid);
  for (let i = 0; i < nGrid; i += 1) {
    grid[i] = xMin + ((xMax - xMin) * i) / (nGrid - 1);
  }

  return {n, xMin, xMax, maxReplications, cohorts, units: cohorts[0], grid, cutpoints, nBins, binMid};
}

// ===== Lightweight 1D BART tree helpers (reusing exact bin sufficient statistics) =====
function evalTree(node, x) {
  let cur = node;
  while (!cur.leaf) cur = x <= cur.cut ? cur.left : cur.right;
  return cur.mu;
}

function cloneTree(node) {
  if (node.leaf) return {leaf: true, mu: node.mu, depth: node.depth};
  return {
    leaf: false,
    cut: node.cut,
    depth: node.depth,
    left: cloneTree(node.left),
    right: cloneTree(node.right)
  };
}

function collectNodes(node, out = {leaves: [], internal: [], nog: []}) {
  if (node.leaf) out.leaves.push(node);
  else {
    out.internal.push(node);
    if (node.left.leaf && node.right.leaf) out.nog.push(node);
    collectNodes(node.left, out);
    collectNodes(node.right, out);
  }
  return out;
}

function logTreePrior(node, alpha = 0.95, beta = 2.0) {
  const p = alpha * Math.pow(1 + node.depth, -beta);
  if (node.leaf) return Math.log(Math.max(1e-12, 1 - p));
  return Math.log(Math.max(1e-12, p)) + logTreePrior(node.left, alpha, beta) + logTreePrior(node.right, alpha, beta);
}

function leafStatsFromBins(tree, binMid, binN, binSum) {
  const stats = new Map();
  const stack = [tree];
  while (stack.length) {
    const nd = stack.pop();
    if (nd.leaf) stats.set(nd, {n: 0, sum: 0});
    else stack.push(nd.left, nd.right);
  }
  for (let b = 0; b < binMid.length; b += 1) {
    if (binN[b] === 0) continue;
    let cur = tree;
    const xm = binMid[b];
    while (!cur.leaf) cur = xm <= cur.cut ? cur.left : cur.right;
    const st = stats.get(cur);
    st.n += binN[b];
    st.sum += binSum[b];
  }
  return stats;
}

function logMargLik(stats, sigma2, sigmaMu2) {
  let ll = 0;
  for (const {n, sum} of stats.values()) {
    if (n === 0) return -Infinity;
    const denom = sigma2 + n * sigmaMu2;
    ll += 0.5 * Math.log(sigma2 / denom) + (sigmaMu2 * sum * sum) / (2 * sigma2 * denom);
  }
  return ll;
}

function getBounds(root, target, lo, hi) {
  if (root === target) return [lo, hi];
  if (root.leaf) return null;
  const L = getBounds(root.left, target, lo, Math.min(hi, root.cut));
  if (L) return L;
  return getBounds(root.right, target, Math.max(lo, root.cut), hi);
}

function validCutsInRange(cutpoints, lo, hi) {
  const out = [];
  for (let i = 0; i < cutpoints.length; i += 1) {
    const c = cutpoints[i];
    if (c > lo + 1e-6 && c < hi - 1e-6) out.push(c);
  }
  return out;
}

function proposeTreeMove(tree, cutpoints, xMin, xMax, maxDepth, rng) {
  const copy = cloneTree(tree);
  const info = collectNodes(copy);
  const growable = info.leaves.filter(nd => nd.depth < maxDepth);
  const canGrow = growable.length > 0;
  const canPrune = info.nog.length > 0;
  const canChange = info.internal.length > 0;

  const moves = [];
  if (canGrow) moves.push({type: 'grow', w: 0.3});
  if (canPrune) moves.push({type: 'prune', w: 0.3});
  if (canChange) moves.push({type: 'change', w: 0.4});
  if (!moves.length) return null;

  const wSum = moves.reduce((s, m) => s + m.w, 0);
  let r = rng.uniform() * wSum;
  let chosen = moves[moves.length - 1].type;
  for (const m of moves) {
    r -= m.w;
    if (r <= 0) {
      chosen = m.type;
      break;
    }
  }

  if (chosen === 'grow') {
    const leaf = growable[Math.floor(rng.uniform() * growable.length)];
    const [lo, hi] = getBounds(copy, leaf, xMin, xMax);
    const cuts = validCutsInRange(cutpoints, lo, hi);
    if (!cuts.length) return null;
    leaf.leaf = false;
    leaf.cut = cuts[Math.floor(rng.uniform() * cuts.length)];
    leaf.left = {leaf: true, mu: 0, depth: leaf.depth + 1};
    leaf.right = {leaf: true, mu: 0, depth: leaf.depth + 1};

    const newInfo = collectNodes(copy);
    const qFwd = (0.3 / wSum) * (1 / growable.length) * (1 / cuts.length);
    const revW = (newInfo.leaves.some(n => n.depth < maxDepth) ? 0.3 : 0) + 0.3 + 0.4;
    const qRev = (0.3 / revW) * (1 / newInfo.nog.length);
    return {tree: copy, logProposalRatio: Math.log(qRev / qFwd)};
  }

  if (chosen === 'prune') {
    const parent = info.nog[Math.floor(rng.uniform() * info.nog.length)];
    const [lo, hi] = getBounds(copy, parent, xMin, xMax);
    const cuts = validCutsInRange(cutpoints, lo, hi);
    if (!cuts.length) return null;

    parent.leaf = true;
    parent.mu = 0;
    delete parent.cut;
    delete parent.left;
    delete parent.right;

    const newInfo = collectNodes(copy);
    const newGrowable = newInfo.leaves.filter(n => n.depth < maxDepth);
    const qFwd = (0.3 / wSum) * (1 / info.nog.length);
    const revW = 0.3 + (newInfo.nog.length > 0 ? 0.3 : 0) + (newInfo.internal.length > 0 ? 0.4 : 0);
    const qRev = (0.3 / revW) * (1 / newGrowable.length) * (1 / cuts.length);
    return {tree: copy, logProposalRatio: Math.log(qRev / qFwd)};
  }

  const internal = info.internal[Math.floor(rng.uniform() * info.internal.length)];
  const [lo, hi] = getBounds(copy, internal, xMin, xMax);
  let minAllowed = lo;
  let maxAllowed = hi;
  if (!internal.left.leaf) minAllowed = Math.max(minAllowed, ...collectNodes(internal.left).internal.map(n => n.cut));
  if (!internal.right.leaf) maxAllowed = Math.min(maxAllowed, ...collectNodes(internal.right).internal.map(n => n.cut));
  const cuts = validCutsInRange(cutpoints, minAllowed, maxAllowed);
  if (cuts.length <= 1) return null;
  internal.cut = cuts[Math.floor(rng.uniform() * cuts.length)];
  return {tree: copy, logProposalRatio: 0};
}

function updateOneTree(tree, binMid, binN, partialBinSum, cutpoints, xMin, xMax, sigma2, sigmaMu2, rng, alpha, beta) {
  const curStats = leafStatsFromBins(tree, binMid, binN, partialBinSum);
  const curScore = logMargLik(curStats, sigma2, sigmaMu2) + logTreePrior(tree, alpha, beta);
  const prop = proposeTreeMove(tree, cutpoints, xMin, xMax, 2, rng);
  let nextTree = tree;
  let activeStats = curStats;
  if (prop) {
    const propStats = leafStatsFromBins(prop.tree, binMid, binN, partialBinSum);
    const propLl = logMargLik(propStats, sigma2, sigmaMu2);
    if (Number.isFinite(propLl)) {
      const propScore = propLl + logTreePrior(prop.tree, alpha, beta);
      if (Math.log(Math.max(1e-12, rng.uniform())) < propScore - curScore + prop.logProposalRatio) {
        nextTree = prop.tree;
        activeStats = propStats;
      }
    }
  }
  for (const [leaf, {n: nl, sum}] of activeStats.entries()) {
    const denom = sigma2 + nl * sigmaMu2;
    const postMean = (sigmaMu2 * sum) / denom;
    const postSd = Math.sqrt((sigma2 * sigmaMu2) / denom);
    leaf.mu = postMean + postSd * rng();
  }
  return nextTree;
}

/**
 * Fits the Two-BART HTE model: Y_i = mu(X_i) + tau(X_i) * A_i + eps_i
 * and compares it against a Constant ATE baseline (Y_i = mu(X_i) + tau_ATE * A_i + eps_i).
 */
export function fitHteReplication(
  pool,
  repIndex,
  {
    heterogeneity = HTE_DEFAULTS.heterogeneity,
    confounding = HTE_DEFAULTS.confounding
  } = {}
) {
  const n = pool.n;
  const nBins = pool.nBins;
  const binMid = pool.binMid;
  const units = pool.cohorts[repIndex];
  const isDetailed = repIndex === 0;
  const rng = makeRng(
    HTE_DEFAULTS.seed + 709 + repIndex * 131 + Math.round(heterogeneity * 100) + Math.round(confounding * 1000)
  );

  // Generate realized cohort (X_i, A_i, Y_i)
  const A = new Uint8Array(n);
  const Y = new Float64Array(n);
  const binN0 = new Int32Array(nBins);
  const binN1 = new Int32Array(nBins);
  const binNAll = new Int32Array(nBins);
  const binY0 = new Float64Array(nBins);
  const binY1 = new Float64Array(nBins);

  let y0Sum = 0;
  let n0Tot = 0;
  let y1Sum = 0;
  let n1Tot = 0;

  for (let i = 0; i < n; i += 1) {
    const u = units[i];
    const pTreat = sigmoid(confounding * u.x);
    const a = u.uTreat < pTreat ? 1 : 0;
    const y = truePrognostic(u.x) + trueCate(u.x, heterogeneity) * a + HTE_DEFAULTS.sigmaTrue * u.eps;
    A[i] = a;
    Y[i] = y;
    const b = u.bin;
    binNAll[b] += 1;
    if (a === 1) {
      binN1[b] += 1;
      binY1[b] += y;
      y1Sum += y;
      n1Tot += 1;
    } else {
      binN0[b] += 1;
      binY0[b] += y;
      y0Sum += y;
      n0Tot += 1;
    }
  }

  const naiveDiff = y1Sum / Math.max(1, n1Tot) - y0Sum / Math.max(1, n0Tot);

  const yCenter = y0Sum / Math.max(1, n0Tot);
  const binY0c = new Float64Array(nBins);
  const binY1c = new Float64Array(nBins);
  for (let b = 0; b < nBins; b += 1) {
    binY0c[b] = binY0[b] - binN0[b] * yCenter;
    binY1c[b] = binY1[b] - binN1[b] * yCenter;
  }

  const J = HTE_DEFAULTS.jMu;
  const H = HTE_DEFAULTS.hTau;
  const sigmaMu2 = (1.5 / (HTE_DEFAULTS.kMu * Math.sqrt(J))) ** 2;
  const sigmaTau2 = (1.8 / (HTE_DEFAULTS.kTau * Math.sqrt(H))) ** 2;

  const muTrees = Array.from({length: J}, () => ({leaf: true, mu: 0, depth: 0}));
  const muBinFit = Array.from({length: J}, () => new Float64Array(nBins));
  const muSum = new Float64Array(nBins);

  const tauTrees = Array.from({length: H}, () => ({leaf: true, mu: naiveDiff / H, depth: 0}));
  const tauBinFit = Array.from({length: H}, () => new Float64Array(nBins).fill(naiveDiff / H));
  const tauSum = new Float64Array(nBins).fill(naiveDiff);

  const partialMu = new Float64Array(nBins);
  const partialTau = new Float64Array(nBins);

  let sigma2 = 0.35;
  const nu0 = 3.0;
  const scale0 = 0.5 * nu0 * 0.25;

  const nGrid = pool.grid.length;
  const burnIn = isDetailed ? HTE_DEFAULTS.staticBurnIn : HTE_DEFAULTS.burnIn;
  const nSweeps = isDetailed ? HTE_DEFAULTS.staticSweeps : HTE_DEFAULTS.nSweeps;

  const repIdx = [];
  const nPat = 50;
  for (let k = 0; k < nPat; k += 1) {
    repIdx.push(Math.round((k * (n - 1)) / (nPat - 1)));
  }

  const gridTauDraws = Array.from({length: nSweeps}, () => new Float64Array(nGrid));
  const patTauDraws = isDetailed ? Array.from({length: nSweeps}, () => new Float64Array(nPat)) : null;
  const ateDraws = new Float64Array(nSweeps);

  for (let iter = 0; iter < burnIn + nSweeps; iter += 1) {
    for (let j = 0; j < J; j += 1) {
      const oldFit = muBinFit[j];
      for (let b = 0; b < nBins; b += 1) {
        const muRest = muSum[b] - oldFit[b];
        partialMu[b] =
          (binY0c[b] - binN0[b] * muRest) + (binY1c[b] - binN1[b] * (muRest + tauSum[b]));
      }
      muTrees[j] = updateOneTree(
        muTrees[j],
        binMid,
        binNAll,
        partialMu,
        pool.cutpoints,
        pool.xMin,
        pool.xMax,
        sigma2,
        sigmaMu2,
        rng,
        0.95,
        2.0
      );
      for (let b = 0; b < nBins; b += 1) {
        const p = evalTree(muTrees[j], binMid[b]);
        muSum[b] = muSum[b] - oldFit[b] + p;
        oldFit[b] = p;
      }
    }

    for (let h = 0; h < H; h += 1) {
      const oldFit = tauBinFit[h];
      for (let b = 0; b < nBins; b += 1) {
        const tauRest = tauSum[b] - oldFit[b];
        partialTau[b] = binY1c[b] - binN1[b] * (muSum[b] + tauRest);
      }
      tauTrees[h] = updateOneTree(
        tauTrees[h],
        binMid,
        binN1,
        partialTau,
        pool.cutpoints,
        pool.xMin,
        pool.xMax,
        sigma2,
        sigmaTau2,
        rng,
        0.75,
        2.5
      );
      for (let b = 0; b < nBins; b += 1) {
        const p = evalTree(tauTrees[h], binMid[b]);
        tauSum[b] = tauSum[b] - oldFit[b] + p;
        oldFit[b] = p;
      }
    }

    let sse = 0;
    for (let i = 0; i < n; i += 1) {
      const b = units[i].bin;
      const pred = yCenter + muSum[b] + (A[i] ? tauSum[b] : 0);
      const e = Y[i] - pred;
      sse += e * e;
    }
    sigma2 = Math.max(0.03, sampleInvGamma(0.5 * (nu0 + n), scale0 + 0.5 * sse, rng));

    if (iter >= burnIn) {
      const s = iter - burnIn;
      const gRow = gridTauDraws[s];
      let sumGrid = 0;
      for (let i = 0; i < nGrid; i += 1) {
        let val = 0;
        const x = pool.grid[i];
        for (let h = 0; h < H; h += 1) val += evalTree(tauTrees[h], x);
        gRow[i] = val;
        sumGrid += val;
      }
      if (isDetailed) {
        const pRow = patTauDraws[s];
        let sumPat = 0;
        for (let k = 0; k < nPat; k += 1) {
          const x = units[repIdx[k]].x;
          let val = 0;
          for (let h = 0; h < H; h += 1) val += evalTree(tauTrees[h], x);
          pRow[k] = val;
          sumPat += val;
        }
        ateDraws[s] = sumPat / nPat;
      } else {
        ateDraws[s] = sumGrid / nGrid;
      }
    }
  }

  const gridTruth = new Float64Array(nGrid);
  const gridMean = new Float64Array(nGrid);
  const gridLo = new Float64Array(nGrid);
  const gridHi = new Float64Array(nGrid);
  const col = new Float64Array(nSweeps);
  let ssBart = 0;
  let ssConst = 0;

  let ateHat = 0;
  for (let s = 0; s < nSweeps; s += 1) ateHat += ateDraws[s];
  ateHat /= nSweeps;
  const sortedAte = Float64Array.from(ateDraws).sort();
  const ateLo = sortedAte[Math.floor(0.025 * (nSweeps - 1))];
  const ateHi = sortedAte[Math.ceil(0.975 * (nSweeps - 1))];

  for (let i = 0; i < nGrid; i += 1) {
    gridTruth[i] = trueCate(pool.grid[i], heterogeneity);
    let sum = 0;
    for (let s = 0; s < nSweeps; s += 1) {
      const v = gridTauDraws[s][i];
      col[s] = v;
      sum += v;
    }
    gridMean[i] = sum / nSweeps;
    col.sort();
    gridLo[i] = col[Math.floor(0.025 * (nSweeps - 1))];
    gridHi[i] = col[Math.ceil(0.975 * (nSweeps - 1))];

    ssBart += (gridMean[i] - gridTruth[i]) ** 2;
    ssConst += (ateHat - gridTruth[i]) ** 2;
  }

  let patients = [];
  let fracMildHet = 0;
  let fracStrongHet = 0;

  if (isDetailed) {
    let countMild = 0;
    let countStrong = 0;
    for (let k = 0; k < nPat; k += 1) {
      const unit = units[repIdx[k]];
      let sum = 0;
      let aboveAte = 0;
      for (let s = 0; s < nSweeps; s += 1) {
        const v = patTauDraws[s][k];
        col[s] = v;
        sum += v;
        if (v > ateDraws[s]) aboveAte += 1;
      }
      const meanVal = sum / nSweeps;
      col.sort();
      const lo = col[Math.floor(0.025 * (nSweeps - 1))];
      const hi = col[Math.ceil(0.975 * (nSweeps - 1))];
      const dProb = aboveAte / nSweeps;
      const dStar = Math.max(1 - 2 * dProb, 2 * dProb - 1);
      if (dStar > 0.8) countMild += 1;
      if (dStar > 0.95) countStrong += 1;

      patients.push({
        id: unit.id,
        x: unit.x,
        trueTau: trueCate(unit.x, heterogeneity),
        mean: meanVal,
        lo,
        hi,
        dStar
      });
    }
    patients.sort((a, b) => a.mean - b.mean);
    fracMildHet = countMild / nPat;
    fracStrongHet = countStrong / nPat;
  }

  return {
    rep: repIndex + 1,
    n,
    heterogeneity,
    confounding,
    ateTrue: HTE_DEFAULTS.ateTrue,
    ateHat,
    ateLo,
    ateHi,
    naiveDiff,
    cateRmseBart: Math.sqrt(ssBart / nGrid),
    cateRmseConst: Math.sqrt(ssConst / nGrid),
    fracMildHet,
    fracStrongHet,
    grid: pool.grid,
    gridTruth,
    gridMean,
    gridLo,
    gridHi,
    patients
  };
}

export function runBartHte(pool, opts = {}) {
  return fitHteReplication(pool, 0, opts);
}
