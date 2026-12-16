// Standard Cox PH vs Mixture Cox PH Cure Model (Incidence + Latency)
// Compares exponential Cox PH (pi == 0) against Mixture Cox PH Cure (EM)
// across repeated simulated cohorts with administrative + random censoring.

export const CURE_DEFAULTS = Object.freeze({
  pi0: 0.20,          // Control cure fraction (0.00 - 0.40)
  deltaPi: 0.30,      // Treated cure gain pi1 - pi0 (0.00 - 0.40)
  beta: -0.5,         // Uncured log hazard ratio (-1.0 - 0.0)
  lambda0: 0.5,       // Control uncured baseline hazard
  replications: 30,
  maxReplications: 60,
  nPerArm: 150,       // n_training = 300 total (150 control + 150 treated)
  tMax: 10.0,
  censorMin: 6.0,
  censorMax: 10.0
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

export function normalizeCureParams(raw = {}) {
  const pi0 = Math.max(0, Math.min(0.4, raw.pi0 ?? CURE_DEFAULTS.pi0));
  const deltaPi = Math.max(0, Math.min(0.4, raw.deltaPi ?? CURE_DEFAULTS.deltaPi));
  const pi1 = Math.min(0.8, pi0 + deltaPi);
  const beta = Math.max(-1.0, Math.min(0.0, raw.beta ?? CURE_DEFAULTS.beta));
  const lambda0 = CURE_DEFAULTS.lambda0;
  const lambda1 = lambda0 * Math.exp(beta);
  return {pi0, deltaPi, pi1, beta, lambda0, lambda1};
}

export function survivalAt(t, pi, lambda) {
  return pi + (1 - pi) * Math.exp(-lambda * t);
}

export function uncuredSurvivalAt(t, lambda) {
  return Math.exp(-lambda * t);
}

export function rmstAt(tStar, pi, lambda) {
  if (lambda <= 1e-10) return tStar;
  return pi * tStar + (1 - pi) * (1 - Math.exp(-lambda * tStar)) / lambda;
}

export function trueCureSummary(params) {
  const {pi0, pi1, lambda0, lambda1} = normalizeCureParams(params);
  const tGrid = [];
  for (let i = 0; i <= 80; i += 1) {
    tGrid.push((CURE_DEFAULTS.tMax * i) / 80);
  }
  const s0 = tGrid.map(t => survivalAt(t, pi0, lambda0));
  const s1 = tGrid.map(t => survivalAt(t, pi1, lambda1));
  const su0 = tGrid.map(t => uncuredSurvivalAt(t, lambda0));
  const su1 = tGrid.map(t => uncuredSurvivalAt(t, lambda1));

  const tMax = CURE_DEFAULTS.tMax;
  const rmst0 = rmstAt(tMax, pi0, lambda0);
  const rmst1 = rmstAt(tMax, pi1, lambda1);

  return {
    pi0,
    pi1,
    lambda0,
    lambda1,
    tGrid,
    s0,
    s1,
    su0,
    su1,
    tail0: survivalAt(tMax, pi0, lambda0),
    tail1: survivalAt(tMax, pi1, lambda1),
    rmst0,
    rmst1,
    deltaRmst: rmst1 - rmst0
  };
}

// Pre-generate deterministic uniform draws for up to 60 replications so moving sliders
// preserves smooth paired cohorts (common random numbers).
export function generateCurePool(maxReps = CURE_DEFAULTS.maxReplications, nPerArm = CURE_DEFAULTS.nPerArm) {
  const rng = mulberry32(20260602);
  const cohorts = [];
  for (let r = 0; r < maxReps; r += 1) {
    const uCure0 = new Float64Array(nPerArm);
    const uTime0 = new Float64Array(nPerArm);
    const uCens0 = new Float64Array(nPerArm);
    const uCure1 = new Float64Array(nPerArm);
    const uTime1 = new Float64Array(nPerArm);
    const uCens1 = new Float64Array(nPerArm);
    for (let i = 0; i < nPerArm; i += 1) {
      uCure0[i] = rng();
      uTime0[i] = Math.max(1e-12, rng());
      uCens0[i] = rng();
      uCure1[i] = rng();
      uTime1[i] = Math.max(1e-12, rng());
      uCens1[i] = rng();
    }
    cohorts.push({uCure0, uTime0, uCens0, uCure1, uTime1, uCens1});
  }
  return {maxReps, nPerArm, cohorts};
}

function realizeArm(uCure, uTime, uCens, pi, lambda) {
  const n = uCure.length;
  const T = new Float64Array(n);
  const delta = new Uint8Array(n);
  const cLo = CURE_DEFAULTS.censorMin;
  const cSpan = CURE_DEFAULTS.censorMax - cLo;
  for (let i = 0; i < n; i += 1) {
    const cured = uCure[i] < pi;
    const c = cLo + cSpan * uCens[i];
    if (cured) {
      T[i] = c;
      delta[i] = 0;
    } else {
      const tStar = -Math.log(uTime[i]) / lambda;
      if (tStar <= c) {
        T[i] = tStar;
        delta[i] = 1;
      } else {
        T[i] = c;
        delta[i] = 0;
      }
    }
  }
  return {T, delta};
}

// Exact MLE for exponential Cox PH arm (pi == 0): lambda_hat = sum(delta) / sum(T)
function fitCoxArm(T, delta) {
  let ev = 0;
  let py = 0;
  for (let i = 0; i < T.length; i += 1) {
    ev += delta[i];
    py += T[i];
  }
  const lambda = Math.max(1e-4, ev / Math.max(1e-6, py));
  return {pi: 0, lambda};
}

// Exact EM for exponential Mixture Cox PH Cure arm: S(t) = pi + (1 - pi) exp(-lambda t)
function fitCureArmEM(T, delta, maxIter = 35) {
  const n = T.length;
  let ev = 0;
  let py = 0;
  for (let i = 0; i < n; i += 1) {
    ev += delta[i];
    py += T[i];
  }
  if (ev === 0) return {pi: 1, lambda: 0.25};
  if (ev === n) return {pi: 0, lambda: ev / Math.max(1e-6, py)};

  let pi = Math.max(0.02, Math.min(0.95, 1 - ev / n - 0.05));
  let lambda = Math.max(0.05, ev / Math.max(1e-6, py * (1 - pi)));

  for (let it = 0; it < maxIter; it += 1) {
    let wSum = 0;
    let uncuredPy = 0;
    for (let i = 0; i < n; i += 1) {
      if (delta[i] === 1) {
        uncuredPy += T[i];
      } else {
        const su = Math.exp(-lambda * T[i]);
        const denom = pi + (1 - pi) * su;
        const w = denom > 1e-12 ? pi / denom : 0;
        wSum += w;
        uncuredPy += (1 - w) * T[i];
      }
    }
    const nextPi = Math.max(0, Math.min(0.98, wSum / n));
    const nextLambda = Math.max(1e-4, ev / Math.max(1e-6, uncuredPy));
    if (Math.abs(nextPi - pi) < 1e-6 && Math.abs(nextLambda - lambda) < 1e-6) {
      pi = nextPi;
      lambda = nextLambda;
      break;
    }
    pi = nextPi;
    lambda = nextLambda;
  }
  return {pi, lambda};
}

function curveRmse(tGrid, truthS0, truthS1, fit0, fit1) {
  let sq = 0;
  for (let i = 0; i < tGrid.length; i += 1) {
    const t = tGrid[i];
    const e0 = survivalAt(t, fit0.pi, fit0.lambda) - truthS0[i];
    const e1 = survivalAt(t, fit1.pi, fit1.lambda) - truthS1[i];
    sq += 0.5 * (e0 * e0 + e1 * e1);
  }
  return Math.sqrt(sq / tGrid.length);
}

export function fitCureReplication(pool, repIndex, rawParams = {}) {
  const params = normalizeCureParams(rawParams);
  const truth = trueCureSummary(params);
  const cohort = pool.cohorts[repIndex % pool.cohorts.length];

  const arm0 = realizeArm(cohort.uCure0, cohort.uTime0, cohort.uCens0, params.pi0, params.lambda0);
  const arm1 = realizeArm(cohort.uCure1, cohort.uTime1, cohort.uCens1, params.pi1, params.lambda1);

  const cox0 = fitCoxArm(arm0.T, arm0.delta);
  const cox1 = fitCoxArm(arm1.T, arm1.delta);

  const cure0 = fitCureArmEM(arm0.T, arm0.delta);
  const cure1 = fitCureArmEM(arm1.T, arm1.delta);

  const tMax = CURE_DEFAULTS.tMax;
  const coxRmse = curveRmse(truth.tGrid, truth.s0, truth.s1, cox0, cox1);
  const cureRmse = curveRmse(truth.tGrid, truth.s0, truth.s1, cure0, cure1);

  const coxRmst0 = rmstAt(tMax, 0, cox0.lambda);
  const coxRmst1 = rmstAt(tMax, 0, cox1.lambda);
  const cureRmst0 = rmstAt(tMax, cure0.pi, cure0.lambda);
  const cureRmst1 = rmstAt(tMax, cure1.pi, cure1.lambda);

  return {
    repIndex,
    cox: {
      arm0: cox0,
      arm1: cox1,
      s0: truth.tGrid.map(t => survivalAt(t, 0, cox0.lambda)),
      s1: truth.tGrid.map(t => survivalAt(t, 0, cox1.lambda)),
      tail0: survivalAt(tMax, 0, cox0.lambda),
      tail1: survivalAt(tMax, 0, cox1.lambda),
      deltaRmst: coxRmst1 - coxRmst0,
      rmse: coxRmse
    },
    cure: {
      arm0: cure0,
      arm1: cure1,
      s0: truth.tGrid.map(t => survivalAt(t, cure0.pi, cure0.lambda)),
      s1: truth.tGrid.map(t => survivalAt(t, cure1.pi, cure1.lambda)),
      tail0: survivalAt(tMax, cure0.pi, cure0.lambda),
      tail1: survivalAt(tMax, cure1.pi, cure1.lambda),
      deltaRmst: cureRmst1 - cureRmst0,
      rmse: cureRmse
    }
  };
}
