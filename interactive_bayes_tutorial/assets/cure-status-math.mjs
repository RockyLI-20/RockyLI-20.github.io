// Pure statistical engine for Ch6 Explore Further:
// Partially Latent Cure Status G_i & Standard Cox PH vs Mixture Cox PH Cure Fit
// Unified Chapter 6 convention: G_i = 1 (cured, prior pi), G_i = 0 (uncured, prior 1 - pi).
// - Event observed (delta_i = 1) => P(G_i = 1 | T_i, delta_i = 1) = 0  (known uncured)
// - Right-censored (delta_i = 0) => P(G_i = 1 | T_i, delta_i = 0) = pi / (pi + (1 - pi) * S_u(T_i))

export const CURE_STATUS_DEFAULTS = Object.freeze({
  pi: 0.35,       // true cure fraction P(G = 1)
  lambda: 0.5,    // true uncured hazard rate: S_u(t) = exp(-lambda * t)
  tInspect: 4.0,  // inspection time T_0 (snaps to clicked subject T_i)
  tMax: 12.0,     // follow-up window [0, 12]
  nSubjects: 120, // simulated cohort size for Cox PH vs Mixture Cure fitting
  displayCount: 24,
  seed: 62069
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

export function uncuredSurvExp(t, lambda) {
  if (t <= 0) return 1;
  return Math.exp(-lambda * t);
}

/**
 * Exact Bayesian posterior cure probability P(G_i = 1 | T_i, delta_i).
 * G_i = 1 denotes cured, G_i = 0 denotes uncured.
 */
export function posteriorCureProb(t, delta, pi, lambda) {
  if (delta === 1) return 0;
  if (pi <= 1e-9) return 0;
  if (pi >= 1 - 1e-9) return 1;
  const su = uncuredSurvExp(t, lambda);
  return pi / (pi + (1 - pi) * su);
}

export function generateCureCohortPool({
  nSubjects = CURE_STATUS_DEFAULTS.nSubjects,
  tMax = CURE_STATUS_DEFAULTS.tMax,
  seed = CURE_STATUS_DEFAULTS.seed
} = {}) {
  const rng = mulberry32(seed);
  const raw = [];
  for (let i = 0; i < nSubjects; i += 1) {
    const uCure = rng();
    const uEvent = Math.max(1e-6, rng());
    const censorTime = 1.2 + (tMax - 1.2) * rng();
    raw.push({id: i + 1, uCure, uEvent, censorTime});
  }
  return {nSubjects, tMax, raw};
}

function computeKaplanMeier(subjects, tMax) {
  const sorted = [...subjects].sort((a, b) => a.obsTime - b.obsTime);
  const pts = [{t: 0, s: 1}];
  let atRisk = sorted.length;
  let surv = 1;
  for (let i = 0; i < sorted.length; i += 1) {
    const cur = sorted[i];
    if (cur.delta === 1) {
      pts.push({t: cur.obsTime, s: surv});
      surv *= (atRisk - 1) / Math.max(1, atRisk);
      pts.push({t: cur.obsTime, s: surv});
    }
    atRisk -= 1;
  }
  const lastT = sorted.length ? sorted[sorted.length - 1].obsTime : tMax;
  pts.push({t: Math.min(tMax, lastT), s: surv});
  return pts;
}

function pickEvenly(arr, k) {
  if (arr.length <= k) return arr;
  if (k <= 1) return [arr[Math.floor(arr.length / 2)]];
  const out = [];
  for (let i = 0; i < k; i += 1) {
    const idx = Math.round((i * (arr.length - 1)) / (k - 1));
    out.push(arr[idx]);
  }
  return out;
}

/**
 * Fits Standard Cox PH (ignoring cure, pi = 0) and Mixture Cox PH Cure (EM) on the same
 * simulated cohort, and computes posterior cure probabilities P(G_i = 1 | T_i, delta_i).
 */
export function evaluateCureStatus(pool, rawParams = {}) {
  const params = {...CURE_STATUS_DEFAULTS, ...rawParams};
  const {pi, lambda, tMax} = params;
  const tInspect = Math.max(0, Math.min(tMax, params.tInspect));

  // 1. Simulate observed survival cohort (T_i, delta_i)
  const subjects = pool.raw.map(item => {
    const trueG = item.uCure < pi ? 1 : 0; // 1 = cured, 0 = uncured
    const eventTime = -Math.log(item.uEvent) / Math.max(1e-6, lambda);
    const hasEvent = trueG === 0 && eventTime <= item.censorTime;
    const obsTime = hasEvent ? eventTime : item.censorTime;
    const delta = hasEvent ? 1 : 0;
    return {
      id: item.id,
      trueG,
      obsTime,
      delta,
      postCure: posteriorCureProb(obsTime, delta, pi, lambda),
      postCureHat: 0
    };
  });

  const n = subjects.length;
  let sumDelta = 0;
  let sumTime = 0;
  for (let i = 0; i < n; i += 1) {
    sumDelta += subjects[i].delta;
    sumTime += subjects[i].obsTime;
  }

  // 2. Standard Cox PH fit (exponential PH ignoring cure fraction: pi = 0)
  const lambdaCox = sumDelta / Math.max(1e-6, sumTime);

  // 3. Mixture Cox PH Cure EM fit (G_i = 1 cured, G_i = 0 uncured with hazard lambda_cure)
  let piHat = sumDelta === n ? 0 : Math.min(0.85, Math.max(0.05, 1 - sumDelta / n));
  let lambdaCure = Math.max(0.05, lambdaCox * 1.4);
  if (sumDelta === 0) {
    piHat = 1;
    lambdaCure = 0;
  } else {
    for (let it = 0; it < 80; it += 1) {
      let sumW = 0;
      let sumUncuredT = 0;
      for (let i = 0; i < n; i += 1) {
        const s = subjects[i];
        let w = 0;
        if (s.delta === 0) {
          const su = Math.exp(-lambdaCure * s.obsTime);
          w = piHat / Math.max(1e-12, piHat + (1 - piHat) * su);
        }
        sumW += w;
        sumUncuredT += (1 - w) * s.obsTime;
      }
      piHat = sumW / n;
      lambdaCure = sumDelta / Math.max(1e-6, sumUncuredT);
    }
  }

  // Attach fitted posterior cure probabilities to every subject
  for (let i = 0; i < n; i += 1) {
    subjects[i].postCureHat = posteriorCureProb(subjects[i].obsTime, subjects[i].delta, piHat, lambdaCure);
  }

  // 4. Curves on [0, tMax] & survival RMSE vs true mixture curve
  const nGrid = 101;
  const curve = [];
  let ssCox = 0;
  let ssCure = 0;
  for (let i = 0; i < nGrid; i += 1) {
    const t = (tMax * i) / (nGrid - 1);
    const suTrue = uncuredSurvExp(t, lambda);
    const sTrue = pi + (1 - pi) * suTrue;
    const sCox = uncuredSurvExp(t, lambdaCox);
    const suHat = uncuredSurvExp(t, lambdaCure);
    const sCure = piHat + (1 - piHat) * suHat;
    const postCure = posteriorCureProb(t, 0, piHat, lambdaCure);
    const postCureTrue = posteriorCureProb(t, 0, pi, lambda);
    ssCox += (sCox - sTrue) * (sCox - sTrue);
    ssCure += (sCure - sTrue) * (sCure - sTrue);
    curve.push({t, sTrue, sCox, sCure, suHat, postCure, postCureTrue});
  }

  const kmCurve = computeKaplanMeier(subjects, tMax);

  const atInspect = {
    t: tInspect,
    suHat: uncuredSurvExp(tInspect, lambdaCure),
    postCure: posteriorCureProb(tInspect, 0, piHat, lambdaCure),
    postCureTrue: posteriorCureProb(tInspect, 0, pi, lambda)
  };

  // Curated clickable display subset (up to 24 subjects: events sorted by T_i on top, censored sorted by T_i below)
  const eventsSorted = subjects.filter(s => s.delta === 1).sort((a, b) => a.obsTime - b.obsTime);
  const censoredSorted = subjects.filter(s => s.delta === 0).sort((a, b) => a.obsTime - b.obsTime);
  const targetCens = Math.min(censoredSorted.length, Math.max(12, Math.round(params.displayCount * 0.6)));
  const targetEv = Math.min(eventsSorted.length, params.displayCount - targetCens);
  const displaySubjects = [
    ...pickEvenly(eventsSorted, targetEv),
    ...pickEvenly(censoredSorted, targetCens)
  ];

  const nEvents = eventsSorted.length;
  const nCensored = censoredSorted.length;
  const meanCensoredPost =
    nCensored > 0 ? censoredSorted.reduce((acc, s) => acc + s.postCureHat, 0) / nCensored : 0;

  return {
    params: {...params, tInspect},
    fit: {
      lambdaCox,
      piHat,
      lambdaCure,
      rmseCox: Math.sqrt(ssCox / nGrid),
      rmseCure: Math.sqrt(ssCure / nGrid)
    },
    curve,
    kmCurve,
    atInspect,
    subjects,
    displaySubjects,
    summary: {n, nEvents, nCensored, meanCensoredPost}
  };
}

/**
 * One Bayesian Data Augmentation Gibbs draw of latent G_i for displayed subjects:
 * - delta_i = 1 => G_i = 0 (deterministic)
 * - delta_i = 0 => G_i ~ Bern(P(G_i = 1 | T_i, delta_i = 0))
 */
export function sampleLatentCureDraws(subjects, drawSeed) {
  const rng = mulberry32(drawSeed);
  return subjects.map(s => (s.delta === 1 ? 0 : rng() < s.postCureHat ? 1 : 0));
}
