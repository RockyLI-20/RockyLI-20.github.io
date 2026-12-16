// Pure statistical engine for Ch7 Main Experiment 1:
// Bayesian Additive Regression Trees (BART) — Chipman, George & McCulloch (2010)
// Multi-replication comparison on a shared held-out test set:
// Single Deep Regression Tree (CART) vs BART (Bayesian Backfitting MCMC sum of J shallow trees).

export const BART_DEFAULTS = Object.freeze({
  nTrain: 400,
  nTest: 200,
  xMin: -2.0,
  xMax: 2.0,
  sigmaTrue: 0.5,
  numTrees: 15,      // J: 1..30 (J = 1 degenerates to a single Bayesian tree)
  kPrior: 2.0,       // k: 0.5..4.0 (leaf prior SD = c_mu / (k * sqrt(J)))
  alphaPrior: 0.95,  // tree split prob = alpha * (1 + d)^(-beta)
  betaPrior: 2.0,
  burnIn: 24,
  nSweeps: 30,       // post-burn-in sweeps averaged per replication
  maxDepth: 2,       // shallow BART trees (depth <= 2 => 1..4 leaves)
  replications: 30,
  maxReplications: 100,
  seed: 62071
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

export function trueBartFunction(x) {
  return 2.0 * Math.sin(1.5 * x) + 0.5 * x * x - 0.5;
}

/**
 * Generates one shared held-out test set + deterministic pool of independent training sets.
 */
export function generateBartPool({
  nTrain = BART_DEFAULTS.nTrain,
  nTest = BART_DEFAULTS.nTest,
  xMin = BART_DEFAULTS.xMin,
  xMax = BART_DEFAULTS.xMax,
  sigmaTrue = BART_DEFAULTS.sigmaTrue,
  maxReplications = BART_DEFAULTS.maxReplications,
  seed = BART_DEFAULTS.seed
} = {}) {
  const rng = makeRng(seed);

  const test = [];
  for (let i = 0; i < nTest; i += 1) {
    const x = xMin + (xMax - xMin) * rng.uniform();
    const fx = trueBartFunction(x);
    test.push({x, y: fx + sigmaTrue * rng(), fx});
  }
  test.sort((a, b) => a.x - b.x);

  const nCuts = 39;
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

  const trainSets = [];
  for (let r = 0; r < maxReplications; r += 1) {
    const train = [];
    for (let i = 0; i < nTrain; i += 1) {
      const x = xMin + (xMax - xMin) * rng.uniform();
      const fx = trueBartFunction(x);
      train.push({x, y: fx + sigmaTrue * rng(), fx, bin: binOfX(x)});
    }
    train.sort((a, b) => a.x - b.x);
    trainSets.push(train);
  }

  const nGrid = 121;
  const grid = new Float64Array(nGrid);
  const gridTruth = new Float64Array(nGrid);
  for (let i = 0; i < nGrid; i += 1) {
    const x = xMin + ((xMax - xMin) * i) / (nGrid - 1);
    grid[i] = x;
    gridTruth[i] = trueBartFunction(x);
  }

  return {
    nTrain,
    nTest,
    xMin,
    xMax,
    sigmaTrue,
    maxReplications,
    test,
    trainSets,
    grid,
    gridTruth,
    cutpoints,
    nBins,
    binMid
  };
}

// ===== Baseline: Single Deep Regression Tree (CART) =====
function buildCartNode(pts, depth, maxDepth, minLeaf) {
  const n = pts.length;
  let sum = 0;
  for (let i = 0; i < n; i += 1) sum += pts[i].y;
  const mean = sum / Math.max(1, n);
  if (depth >= maxDepth || n < 2 * minLeaf) {
    return {leaf: true, mu: mean, depth, count: n};
  }

  let bestGain = 1e-9;
  let bestSplitIdx = -1;
  const parentScore = (sum * sum) / n;
  let leftSum = 0;
  for (let i = 0; i < n - 1; i += 1) {
    leftSum += pts[i].y;
    const nL = i + 1;
    const nR = n - nL;
    if (nL < minLeaf || nR < minLeaf) continue;
    if (pts[i + 1].x - pts[i].x < 1e-9) continue;
    const rightSum = sum - leftSum;
    const gain = (leftSum * leftSum) / nL + (rightSum * rightSum) / nR - parentScore;
    if (gain > bestGain) {
      bestGain = gain;
      bestSplitIdx = i;
    }
  }
  if (bestSplitIdx < 0) return {leaf: true, mu: mean, depth, count: n};

  const cut = 0.5 * (pts[bestSplitIdx].x + pts[bestSplitIdx + 1].x);
  return {
    leaf: false,
    cut,
    depth,
    left: buildCartNode(pts.slice(0, bestSplitIdx + 1), depth + 1, maxDepth, minLeaf),
    right: buildCartNode(pts.slice(bestSplitIdx + 1), depth + 1, maxDepth, minLeaf)
  };
}

function evalTree(node, x) {
  let cur = node;
  while (!cur.leaf) {
    cur = x <= cur.cut ? cur.left : cur.right;
  }
  return cur.mu;
}

function treeMetrics(node) {
  if (node.leaf) return {leaves: 1, depth: node.depth};
  const L = treeMetrics(node.left);
  const R = treeMetrics(node.right);
  return {leaves: L.leaves + R.leaves, depth: Math.max(L.depth, R.depth)};
}

function fitSingleCartOnSample(train, pool, {maxDepth = 8, minLeaf = 1} = {}) {
  const tree = buildCartNode(train, 0, maxDepth, minLeaf);
  const {leaves, depth} = treeMetrics(tree);
  const gridPred = new Float64Array(pool.grid.length);
  for (let i = 0; i < pool.grid.length; i += 1) {
    gridPred[i] = evalTree(tree, pool.grid[i]);
  }
  let ssTest = 0;
  let ssSignal = 0;
  for (let i = 0; i < pool.test.length; i += 1) {
    const p = evalTree(tree, pool.test[i].x);
    const eY = p - pool.test[i].y;
    const eF = p - pool.test[i].fx;
    ssTest += eY * eY;
    ssSignal += eF * eF;
  }
  return {
    tree,
    leaves,
    depth,
    gridPred,
    testRmse: Math.sqrt(ssTest / pool.test.length),
    signalRmse: Math.sqrt(ssSignal / pool.test.length)
  };
}

// ===== BART: Exact 1D Bayesian Backfitting MCMC (Chipman et al., 2010) =====
// Uses exact sufficient statistics over the 26 cutpoint intervals (bit-for-bit exact, ~10x faster).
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
  if (node.leaf) {
    out.leaves.push(node);
  } else {
    out.internal.push(node);
    if (node.left.leaf && node.right.leaf) out.nog.push(node);
    collectNodes(node.left, out);
    collectNodes(node.right, out);
  }
  return out;
}

function splitPriorProb(depth, alpha, beta) {
  return alpha * Math.pow(1 + depth, -beta);
}

function logTreePrior(node, alpha, beta) {
  const p = splitPriorProb(node.depth, alpha, beta);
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
    const cut = cuts[Math.floor(rng.uniform() * cuts.length)];
    leaf.leaf = false;
    leaf.cut = cut;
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
  if (!internal.left.leaf) {
    const leftCuts = collectNodes(internal.left).internal.map(n => n.cut);
    minAllowed = Math.max(minAllowed, ...leftCuts);
  }
  if (!internal.right.leaf) {
    const rightCuts = collectNodes(internal.right).internal.map(n => n.cut);
    maxAllowed = Math.min(maxAllowed, ...rightCuts);
  }
  const cuts = validCutsInRange(cutpoints, minAllowed, maxAllowed);
  if (cuts.length <= 1) return null;
  internal.cut = cuts[Math.floor(rng.uniform() * cuts.length)];
  return {tree: copy, logProposalRatio: 0};
}

function fitBartOnSample(train, pool, repIndex, {numTrees, kPrior, nSweeps = BART_DEFAULTS.nSweeps}) {
  const J = Math.max(1, Math.min(30, Math.round(numTrees)));
  const k = Math.max(0.5, Math.min(4.0, kPrior));
  const rng = makeRng(BART_DEFAULTS.seed + 503 + repIndex * 97 + J * 17 + Math.round(k * 100));

  const n = train.length;
  const nBins = pool.nBins;
  const binMid = pool.binMid;
  const binN = new Int32Array(nBins);
  const binYSum = new Float64Array(nBins);
  const binY2Sum = new Float64Array(nBins);

  let yMin = Infinity;
  let yMax = -Infinity;
  let ySum = 0;
  for (let i = 0; i < n; i += 1) {
    const yi = train[i].y;
    ySum += yi;
    if (yi < yMin) yMin = yi;
    if (yi > yMax) yMax = yi;
  }
  const yMean = ySum / n;

  for (let i = 0; i < n; i += 1) {
    const b = train[i].bin;
    const yc = train[i].y - yMean;
    binN[b] += 1;
    binYSum[b] += yc;
    binY2Sum[b] += yc * yc;
  }

  const cMu = 0.5 * (yMax - yMin);
  const sigmaMu = cMu / (k * Math.sqrt(J));
  const sigmaMu2 = sigmaMu * sigmaMu;

  const nu0 = 3.0;
  const scale0 = 0.5 * nu0 * 0.25;
  let sigma2 = 0.3;

  const trees = Array.from({length: J}, () => ({leaf: true, mu: 0, depth: 0}));
  const treeBinFit = Array.from({length: J}, () => new Float64Array(nBins));
  const sumBinFit = new Float64Array(nBins);
  const partialBinSum = new Float64Array(nBins);

  const nGrid = pool.grid.length;
  const nTest = pool.test.length;
  const gridSum = new Float64Array(nGrid);
  const testSum = new Float64Array(nTest);

  const burnIn = BART_DEFAULTS.burnIn;
  const sigmaTrace = new Float64Array(burnIn + nSweeps);
  let avgLeavesLast = 1;

  for (let iter = 0; iter < burnIn + nSweeps; iter += 1) {
    let totalLeaves = 0;
    for (let j = 0; j < J; j += 1) {
      const oldFit = treeBinFit[j];
      for (let b = 0; b < nBins; b += 1) {
        partialBinSum[b] = binYSum[b] - binN[b] * (sumBinFit[b] - oldFit[b]);
      }

      const curStats = leafStatsFromBins(trees[j], binMid, binN, partialBinSum);
      const curScore =
        logMargLik(curStats, sigma2, sigmaMu2) +
        logTreePrior(trees[j], BART_DEFAULTS.alphaPrior, BART_DEFAULTS.betaPrior);
      const prop = proposeTreeMove(
        trees[j],
        pool.cutpoints,
        pool.xMin,
        pool.xMax,
        BART_DEFAULTS.maxDepth,
        rng
      );
      let activeStats = curStats;
      if (prop) {
        const propStats = leafStatsFromBins(prop.tree, binMid, binN, partialBinSum);
        const propLl = logMargLik(propStats, sigma2, sigmaMu2);
        if (Number.isFinite(propLl)) {
          const propScore =
            propLl + logTreePrior(prop.tree, BART_DEFAULTS.alphaPrior, BART_DEFAULTS.betaPrior);
          if (Math.log(Math.max(1e-12, rng.uniform())) < propScore - curScore + prop.logProposalRatio) {
            trees[j] = prop.tree;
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
      totalLeaves += activeStats.size;

      for (let b = 0; b < nBins; b += 1) {
        const pred = evalTree(trees[j], binMid[b]);
        sumBinFit[b] = sumBinFit[b] - oldFit[b] + pred;
        oldFit[b] = pred;
      }
    }

    // Exact SSE via bin sufficient statistics: sum (yc_i - f_b)^2 = sum yc_i^2 - 2 f_b sum yc_i + n_b f_b^2
    let sse = 0;
    for (let b = 0; b < nBins; b += 1) {
      const fb = sumBinFit[b];
      sse += binY2Sum[b] - 2 * fb * binYSum[b] + binN[b] * fb * fb;
    }
    sigma2 = Math.max(0.02, sampleInvGamma(0.5 * (nu0 + n), scale0 + 0.5 * sse, rng));
    sigmaTrace[iter] = Math.sqrt(sigma2);

    if (iter >= burnIn) {
      avgLeavesLast = totalLeaves / J;
      for (let i = 0; i < nGrid; i += 1) {
        let s = yMean;
        const x = pool.grid[i];
        for (let j = 0; j < J; j += 1) s += evalTree(trees[j], x);
        gridSum[i] += s;
      }
      for (let i = 0; i < nTest; i += 1) {
        let s = yMean;
        const x = pool.test[i].x;
        for (let j = 0; j < J; j += 1) s += evalTree(trees[j], x);
        testSum[i] += s;
      }
    }
  }

  const gridPred = new Float64Array(nGrid);
  for (let i = 0; i < nGrid; i += 1) gridPred[i] = gridSum[i] / nSweeps;

  let ssTest = 0;
  let ssSignal = 0;
  for (let i = 0; i < nTest; i += 1) {
    const p = testSum[i] / nSweeps;
    const eY = p - pool.test[i].y;
    const eF = p - pool.test[i].fx;
    ssTest += eY * eY;
    ssSignal += eF * eF;
  }

  // Keep first min(2, J) shallow binary tree structures for clean non-overlapping SVG diagram
  const sampleTrees = trees.slice(0, Math.min(2, J)).map(cloneTree);

  return {
    numTrees: J,
    kPrior: k,
    sigmaMu,
    sigmaHat: Math.sqrt(sigma2),
    sigmaTrace,
    burnIn,
    avgLeaves: avgLeavesLast,
    gridPred,
    sampleTrees,
    testRmse: Math.sqrt(ssTest / nTest),
    signalRmse: Math.sqrt(ssSignal / nTest)
  };
}

/**
 * Fits both Single CART and BART on replication `repIndex` (0-based) using the exact same training set.
 */
export function fitBartReplication(
  pool,
  repIndex,
  {numTrees = BART_DEFAULTS.numTrees, kPrior = BART_DEFAULTS.kPrior} = {}
) {
  const train = pool.trainSets[repIndex];
  const cart = fitSingleCartOnSample(train, pool);
  // Use 126 post-burn-in sweeps on Rep 1 (total = 150, burn-in = 24 -> 16% of x-axis) for clean MCMC trace display
  const nSweeps = repIndex === 0 ? 126 : BART_DEFAULTS.nSweeps;
  const bart = fitBartOnSample(train, pool, repIndex, {numTrees, kPrior, nSweeps});
  return {rep: repIndex + 1, cart, bart};
}

/**
 * Evaluates mean held-out Test RMSE across tree counts J in [1..30] (cached per kPrior in UI)
 * to show rapid error drop from J=1 -> 10 and flat no-overfitting plateau for large J.
 */
export function computeBartRmseCurve(
  pool,
  {
    kPrior = BART_DEFAULTS.kPrior,
    jGrid = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 21, 24, 27, 30],
    nReps = 5
  } = {}
) {
  const reps = Math.max(1, Math.min(pool.maxReplications, nReps));
  let cartSum = 0;
  for (let r = 0; r < reps; r += 1) {
    cartSum += fitSingleCartOnSample(pool.trainSets[r], pool).testRmse;
  }
  const cartRmse = cartSum / reps;

  const points = jGrid.map(J => {
    let sTest = 0;
    let sSig = 0;
    for (let r = 0; r < reps; r += 1) {
      const fit = fitBartOnSample(pool.trainSets[r], pool, r, {numTrees: J, kPrior});
      sTest += fit.testRmse;
      sSig += fit.signalRmse;
    }
    return {
      J,
      testRmse: sTest / reps,
      signalRmse: sSig / reps
    };
  });

  return {kPrior, cartRmse, noiseFloor: pool.sigmaTrue, points};
}
