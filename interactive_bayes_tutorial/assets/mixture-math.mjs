const SQRT_2PI = Math.sqrt(2 * Math.PI);
const LOG_2PI = Math.log(2 * Math.PI);

export const mixtureDomain = [1.5, 12.5];
export const mixtureCenter = 6.5;

const presets = {
  2: {
    weights: [0.42, 0.58],
    offsets: [-2.0, 1.9],
    sd: 0.68
  },
  3: {
    weights: [0.24, 0.44, 0.32],
    offsets: [-2.8, -0.2, 2.65],
    sd: 0.56
  }
};

export function trueMixtureSpec(k, separation = 1) {
  const base = presets[k] ?? presets[3];
  return {
    k: base.weights.length,
    weights: base.weights.slice(),
    means: base.offsets.map(d => mixtureCenter + separation * d),
    sds: base.weights.map(() => base.sd)
  };
}

export function normalPdf(y, mean, sd) {
  const z = (y - mean) / sd;
  return Math.exp(-0.5 * z * z) / (SQRT_2PI * sd);
}

export function mixtureComponentDensity(y, spec, index) {
  return spec.weights[index] * normalPdf(y, spec.means[index], spec.sds[index]);
}

export function mixtureDensity(y, spec) {
  let total = 0;
  for (let k = 0; k < spec.weights.length; k += 1) {
    total += spec.weights[k] * normalPdf(y, spec.means[k], spec.sds[k]);
  }
  return total;
}

export function mixtureLogLikelihood(data, spec) {
  let sum = 0;
  for (let i = 0; i < data.length; i += 1) {
    sum += Math.log(Math.max(1e-300, mixtureDensity(data[i], spec)));
  }
  return sum;
}

export function fitSingleNormal(data) {
  const n = data.length;
  let mean = 0;
  for (let i = 0; i < n; i += 1) mean += data[i];
  mean /= n;
  let ss = 0;
  for (let i = 0; i < n; i += 1) ss += (data[i] - mean) ** 2;
  // Posterior predictive mean parameters under weak conjugate prior (mu0=6.5, tau0=3, a0=2.5, b0=1.5).
  const sd = Math.sqrt((ss + 3) / (n + 3));
  return {weights: [1], means: [mean], sds: [sd]};
}

// Box-Muller normal and Marsaglia-Tsang Gamma(shape, 1) samplers driven by an injected uniform RNG [0, 1).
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

export function sampleDirichlet(alphas, rng) {
  const draws = alphas.map(a => sampleGamma(a, rng));
  const total = draws.reduce((s, v) => s + v, 0);
  return draws.map(v => v / total);
}

export function initialMixtureState(k, data, {mode = 'neutral'} = {}) {
  const sorted = data.slice().sort((a, b) => a - b);
  if (mode === 'quantile') {
    const means = Array.from({length: k}, (_, j) => {
      const idx = Math.floor(((j + 0.5) / k) * sorted.length);
      return sorted[Math.min(sorted.length - 1, idx)];
    });
    return {k, weights: Array(k).fill(1 / k), means, sds: Array(k).fill(0.9)};
  }
  const mean = data.reduce((s, v) => s + v, 0) / data.length;
  const offsets = k === 1 ? [-0.6] : k === 2 ? [-0.65, 0.65] : [-0.95, 0, 0.95];
  return {
    k,
    weights: Array(k).fill(1 / k),
    means: offsets.map(d => mean + d),
    sds: Array(k).fill(1.6)
  };
}

function sortComponents(state) {
  const order = state.means.map((m, i) => ({m, i})).sort((a, b) => a.m - b.m).map(d => d.i);
  return {
    k: state.k,
    weights: order.map(i => state.weights[i]),
    means: order.map(i => state.means[i]),
    sds: order.map(i => state.sds[i])
  };
}

// One exact conjugate Gibbs sweep (STAT 6206 Ch4 §4.1):
// (a) allocations S_i | Y, theta; (b1) weights pi | S; (b2) means mu_k | Y, S, sigma_k^2; (b3) sigma_k^2 | Y, S, mu_k.
export function gibbsMixtureStep(data, state, rng, {ordered = true, prior = {}} = {}) {
  const k = state.weights.length;
  const n = data.length;
  const alpha0 = prior.alpha ?? 2;
  const mu0 = prior.mu0 ?? mixtureCenter;
  const invTau02 = 1 / ((prior.tau0 ?? 3) ** 2);
  const a0 = prior.a0 ?? 2.5;
  const b0 = prior.b0 ?? 1.2;

  const counts = new Int32Array(k);
  const sums = new Float64Array(k);
  const allocations = new Int32Array(n);
  const probs = new Float64Array(k);

  // (a) Sample allocations S_i
  for (let i = 0; i < n; i += 1) {
    const y = data[i];
    let maxLog = -Infinity;
    for (let j = 0; j < k; j += 1) {
      const sd = state.sds[j];
      const z = (y - state.means[j]) / sd;
      const lp = Math.log(Math.max(1e-15, state.weights[j])) - 0.5 * (LOG_2PI + 2 * Math.log(sd) + z * z);
      probs[j] = lp;
      if (lp > maxLog) maxLog = lp;
    }
    let total = 0;
    for (let j = 0; j < k; j += 1) {
      probs[j] = Math.exp(probs[j] - maxLog);
      total += probs[j];
    }
    let u = rng() * total;
    let chosen = k - 1;
    for (let j = 0; j < k; j += 1) {
      u -= probs[j];
      if (u <= 0) {
        chosen = j;
        break;
      }
    }
    allocations[i] = chosen;
    counts[chosen] += 1;
    sums[chosen] += y;
  }

  // (b1) Sample weights pi | S ~ Dirichlet(alpha0 + n_k)
  const weights = sampleDirichlet(Array.from(counts, c => alpha0 + c), rng);

  // (b2) Sample component means mu_k | Y, S, sigma_k^2
  const means = new Array(k);
  for (let j = 0; j < k; j += 1) {
    const invSig2 = 1 / (state.sds[j] ** 2);
    const postVar = 1 / (invTau02 + counts[j] * invSig2);
    const postMean = postVar * (mu0 * invTau02 + sums[j] * invSig2);
    means[j] = postMean + Math.sqrt(postVar) * sampleNormal(rng);
  }

  // (b3) Sample component variances sigma_k^2 | Y, S, mu_k ~ Inv-Gamma(a0 + n_k/2, b0 + ss_k/2)
  const ss = new Float64Array(k);
  for (let i = 0; i < n; i += 1) {
    const j = allocations[i];
    const diff = data[i] - means[j];
    ss[j] += diff * diff;
  }
  const sds = new Array(k);
  for (let j = 0; j < k; j += 1) {
    const shape = a0 + 0.5 * counts[j];
    const rate = b0 + 0.5 * ss[j];
    const precisionDraw = sampleGamma(shape, rng) / rate;
    sds[j] = Math.max(0.22, Math.min(3.5, 1 / Math.sqrt(Math.max(1e-6, precisionDraw))));
  }

  const next = {k, weights, means, sds};
  return ordered ? sortComponents(next) : next;
}

export function runGibbsMixture(data, k, iterations, rng, {ordered = true, initMode = 'neutral'} = {}) {
  const states = [initialMixtureState(k, data, {mode: initMode})];
  let current = states[0];
  for (let step = 0; step < iterations; step += 1) {
    current = gibbsMixtureStep(data, current, rng, {ordered});
    states.push(current);
  }
  return states;
}

export function posteriorMeanMixture(states, burnIn) {
  const kept = states.slice(burnIn);
  const k = kept[0].weights.length;
  const weights = new Array(k).fill(0);
  const means = new Array(k).fill(0);
  const sds = new Array(k).fill(0);
  for (const s of kept) {
    for (let j = 0; j < k; j += 1) {
      weights[j] += s.weights[j];
      means[j] += s.means[j];
      sds[j] += s.sds[j];
    }
  }
  const n = kept.length;
  return {
    k,
    weights: weights.map(v => v / n),
    means: means.map(v => v / n),
    sds: sds.map(v => v / n)
  };
}

export function drawMixtureFromRaw(raw, spec) {
  return raw.map(({u, z}) => {
    let acc = 0;
    let chosen = spec.weights.length - 1;
    for (let j = 0; j < spec.weights.length; j += 1) {
      acc += spec.weights[j];
      if (u < acc) {
        chosen = j;
        break;
      }
    }
    return spec.means[chosen] + spec.sds[chosen] * z;
  });
}

export function swapTwoComponents(spec) {
  return {
    k: 2,
    weights: [spec.weights[1], spec.weights[0]],
    means: [spec.means[1], spec.means[0]],
    sds: [spec.sds[1], spec.sds[0]]
  };
}

// Random Permutation Sampler (Frühwirth-Schnatter, 2001, STAT 6206 Ch4 pp. 16-18):
// Stage I (ordered = false) randomly swaps labels with probability 0.5 at each Gibbs draw
// to explore both symmetric labeling subspaces; Stage II (ordered = true) enforces mu_1 < mu_2.
export function runPermutationSampler2D(data, iterations, rng, {ordered = false, prior = {}} = {}) {
  let current = {k: 2, weights: [0.35, 0.65], means: [-2, 2], sds: [0.75, 0.75]};
  const draws = [];
  // Short burn-in so draws reflect posterior exploration right away
  for (let b = 0; b < 15; b += 1) {
    current = gibbsMixtureStep(data, current, rng, {ordered: true, prior});
  }
  for (let t = 0; t < iterations; t += 1) {
    current = gibbsMixtureStep(data, current, rng, {ordered: false, prior});
    if (ordered) {
      if (current.means[0] > current.means[1]) current = swapTwoComponents(current);
    } else if (rng() < 0.5) {
      current = swapTwoComponents(current);
    }
    draws.push({
      iter: t + 1,
      mu1: current.means[0],
      mu2: current.means[1],
      pi1: current.weights[0],
      pi2: current.weights[1]
    });
  }
  return draws;
}
