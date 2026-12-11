import {normalPdf} from './mixture-math.mjs?v=b2dea509b014';

export const hmmMeans = [0, 2]; // State 0: Remission, State 1: Relapse
export const hmmSteps = 60;

// Generate coupled (state, observation) sequence from pre-drawn uniform u_t and N(0,1) z_t.
export function simulateHmmSequence(rawSteps, pStay, sigma, means = hmmMeans) {
  const states = new Array(rawSteps.length);
  const obs = new Array(rawSteps.length);
  let state = rawSteps[0].u < 0.5 ? 0 : 1;
  for (let t = 0; t < rawSteps.length; t += 1) {
    if (t > 0) {
      if (rawSteps[t].u > pStay) state = 1 - state;
    }
    states[t] = state;
    obs[t] = means[state] + sigma * rawSteps[t].z;
  }
  return {states, obs};
}

// Exact Forward-Backward inference for a symmetric 2-state homogeneous Gaussian HMM.
// At pStay = 0.5, filtering, smoothing, and i.i.d. finite mixture are algebraically identical.
export function inferTwoStateHmm(obs, pStay, sigma, means = hmmMeans) {
  const T = obs.length;
  const pSwitch = 1 - pStay;
  const emit = obs.map(y => [
    Math.max(1e-300, normalPdf(y, means[0], sigma)),
    Math.max(1e-300, normalPdf(y, means[1], sigma))
  ]);

  // i.i.d. finite mixture (pStay = 0.5, uniform prior weights 0.5 / 0.5)
  const mixProb = new Array(T);
  const mixCumLL = new Array(T);
  let mixLL = 0;
  for (let t = 0; t < T; t += 1) {
    const num1 = 0.5 * emit[t][1];
    const den = 0.5 * emit[t][0] + num1;
    mixProb[t] = num1 / den;
    mixLL += Math.log(den);
    mixCumLL[t] = mixLL;
  }

  // Forward pass (scaled): alpha[t] = P(Z_t | Y_{1:t})
  const alpha0 = new Array(T);
  const alpha1 = new Array(T);
  const scale = new Array(T);
  const hmmCumLL = new Array(T);
  let hmmLL = 0;
  for (let t = 0; t < T; t += 1) {
    const pred0 = t === 0 ? 0.5 : alpha0[t - 1] * pStay + alpha1[t - 1] * pSwitch;
    const pred1 = t === 0 ? 0.5 : alpha0[t - 1] * pSwitch + alpha1[t - 1] * pStay;
    const u0 = pred0 * emit[t][0];
    const u1 = pred1 * emit[t][1];
    const c = u0 + u1;
    scale[t] = c;
    alpha0[t] = u0 / c;
    alpha1[t] = u1 / c;
    hmmLL += Math.log(c);
    hmmCumLL[t] = hmmLL;
  }

  // Backward pass (scaled): beta[t] proportional to P(Y_{t+1:T} | Z_t)
  const beta0 = new Array(T);
  const beta1 = new Array(T);
  beta0[T - 1] = 1;
  beta1[T - 1] = 1;
  for (let t = T - 2; t >= 0; t -= 1) {
    const b0 = pStay * emit[t + 1][0] * beta0[t + 1] + pSwitch * emit[t + 1][1] * beta1[t + 1];
    const b1 = pSwitch * emit[t + 1][0] * beta0[t + 1] + pStay * emit[t + 1][1] * beta1[t + 1];
    const norm = Math.max(1e-300, scale[t + 1]);
    beta0[t] = b0 / norm;
    beta1[t] = b1 / norm;
  }

  // Smoothed state posteriors gamma[t] = P(Z_t = 1 | Y_{1:T})
  const smoothProb = new Array(T);
  for (let t = 0; t < T; t += 1) {
    const g0 = alpha0[t] * beta0[t];
    const g1 = alpha1[t] * beta1[t];
    smoothProb[t] = g1 / (g0 + g1);
  }

  return {
    filterProb: alpha1,
    smoothProb,
    mixProb,
    hmmCumLL,
    mixCumLL,
    hmmLL,
    mixLL
  };
}

export function classificationAccuracy(states, probs, count = states.length) {
  if (!count) return 0;
  let correct = 0;
  for (let t = 0; t < count; t += 1) {
    const pred = probs[t] >= 0.5 ? 1 : 0;
    if (pred === states[t]) correct += 1;
  }
  return correct / count;
}
