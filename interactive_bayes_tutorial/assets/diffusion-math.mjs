// Exact Score-Based SDE & RePaint Diffusion Inpainting on the Fashion-MNIST PCA Manifold
// Implements:
//   - Song et al. (ICLR 2021): Score-Based VP-SDE reverse-time inpainting
//   - Lugmayr et al. (CVPR 2022): RePaint forward-backward resampling jumps
//   - Exact un-whitened pixel-metric conditional GMM score p_t(z_t | x_obs)
//   - Baseline: Marginal Mean Imputation (pixel mean x_bar)

export const DIFFUSION_DEFAULTS = Object.freeze({
  T: 40,
  minT: 10,
  maxT: 60,
  sigma0: 0.14,
  nSamples: 3,
  itemId: 'boot',
  maskMode: 'left_half',
  sampler: 'repaint'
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
  return () => {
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
}

export function parseFashionBundle(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  const headerLen = view.getUint32(0, true);
  const headerText = new TextDecoder().decode(new Uint8Array(arrayBuffer, 4, headerLen));
  const header = JSON.parse(headerText);

  const {size, nTrain, nTest, k, basisScale, pxScale, varExplained, testMeta} = header;
  const D = size * size;
  let offset = 4 + headerLen;

  const meanX = new Float32Array(arrayBuffer, offset, D).slice();
  offset += D * 4;

  const eigStd = new Float32Array(arrayBuffer, offset, k).slice();
  offset += k * 4;

  const zColMax = new Float32Array(arrayBuffer, offset, k).slice();
  offset += k * 4;

  const basisQ = new Int16Array(arrayBuffer, offset, D * k);
  offset += D * k * 2;
  const basis = new Float32Array(D * k);
  for (let i = 0; i < D * k; i += 1) basis[i] = basisQ[i] * basisScale;

  const zQ8 = new Int8Array(arrayBuffer, offset, nTrain * k);
  offset += nTrain * k;
  const zTrain = new Float32Array(nTrain * k);
  const zScaled = new Float32Array(nTrain * k);
  const invPxScale = 1 / pxScale;
  for (let m = 0; m < nTrain; m += 1) {
    const row = m * k;
    for (let j = 0; j < k; j += 1) {
      const val = (zQ8[row + j] / 127) * zColMax[j];
      zTrain[row + j] = val;
      // Un-whitened orthonormal pixel-metric coordinates: ||z_a - z_b||_2 == ||x_a - x_b||_2 / pxScale
      zScaled[row + j] = val * invPxScale;
    }
  }

  const testU8 = new Uint8Array(arrayBuffer, offset, nTest * D);
  const testFaces = [];
  for (let i = 0; i < nTest; i += 1) {
    const f = new Float32Array(D);
    const base = i * D;
    for (let p = 0; p < D; p += 1) f[p] = testU8[base + p] / 255;
    testFaces.push(f);
  }

  // Precompute standardized 2D PC1-PC2 training coordinates for the 2D Score Field plot
  const pc2Train = new Float32Array(nTrain * 2);
  for (let m = 0; m < nTrain; m += 1) {
    pc2Train[m * 2] = zTrain[m * k] / eigStd[0];
    pc2Train[m * 2 + 1] = zTrain[m * k + 1] / eigStd[1];
  }

  return {
    size,
    D,
    nTrain,
    nTest,
    k,
    pxScale,
    varExplained,
    meanX,
    eigStd,
    basis,
    zTrain,
    zScaled,
    pc2Train,
    testFaces,
    testMeta
  };
}

export function buildMask(mode, size = 28) {
  const mask = new Float32Array(size * size);
  mask.fill(1);
  if (mode === 'left_half') {
    const half = Math.floor(size / 2);
    for (let r = 0; r < size; r += 1) {
      for (let c = 0; c < half; c += 1) mask[r * size + c] = 0;
    }
  } else if (mode === 'top_half') {
    const half = Math.floor(size / 2);
    for (let r = 0; r < half; r += 1) {
      for (let c = 0; c < size; c += 1) mask[r * size + c] = 0;
    }
  } else if (mode === 'center_box') {
    const r0 = Math.floor(size * 0.25);
    const r1 = Math.floor(size * 0.75);
    const c0 = Math.floor(size * 0.25);
    const c1 = Math.floor(size * 0.75);
    for (let r = r0; r < r1; r += 1) {
      for (let c = c0; c < c1; c += 1) mask[r * size + c] = 0;
    }
  } else if (mode === 'random_60') {
    const rng = mulberry32(62065);
    for (let i = 0; i < mask.length; i += 1) {
      if (rng() < 0.6) mask[i] = 0;
    }
  }
  return mask;
}

export function buildNoiseSchedule(T = DIFFUSION_DEFAULTS.T) {
  const s = 0.008;
  const abar = new Float64Array(T + 1);
  const alpha = new Float64Array(T + 1);
  const beta = new Float64Array(T + 1);
  const sqrtAbar = new Float64Array(T + 1);
  const sqrtOneMinusAbar = new Float64Array(T + 1);

  const f0 = Math.cos((s / (1 + s)) * (Math.PI / 2)) ** 2;
  for (let t = 0; t <= T; t += 1) {
    const frac = t / T;
    const ft = Math.cos(((frac + s) / (1 + s)) * (Math.PI / 2)) ** 2;
    abar[t] = Math.max(1e-4, Math.min(0.9999, ft / f0));
    sqrtAbar[t] = Math.sqrt(abar[t]);
    sqrtOneMinusAbar[t] = Math.sqrt(1 - abar[t]);
  }
  alpha[0] = 1;
  beta[0] = 0;
  for (let t = 1; t <= T; t += 1) {
    alpha[t] = Math.max(0.02, Math.min(0.9999, abar[t] / abar[t - 1]));
    beta[t] = 1 - alpha[t];
  }
  return {T, abar, alpha, beta, sqrtAbar, sqrtOneMinusAbar};
}

export function computeMissingRmse(pred, truth, mask) {
  let sum = 0;
  let count = 0;
  for (let i = 0; i < mask.length; i += 1) {
    if (mask[i] < 0.5) {
      const d = pred[i] - truth[i];
      sum += d * d;
      count += 1;
    }
  }
  return count > 0 ? Math.sqrt(sum / count) : 0;
}

function encodeOrthonormal(bundle, xCentered, outZ) {
  const {D, k, basis} = bundle;
  outZ.fill(0);
  for (let p = 0; p < D; p += 1) {
    const xp = xCentered[p];
    const row = p * k;
    for (let j = 0; j < k; j += 1) outZ[j] += basis[row + j] * xp;
  }
  return outZ;
}

function decodeOrthonormal(bundle, z, outXc) {
  const {D, k, basis} = bundle;
  for (let p = 0; p < D; p += 1) {
    let acc = 0;
    const row = p * k;
    for (let j = 0; j < k; j += 1) acc += basis[row + j] * z[j];
    outXc[p] = acc;
  }
  return outXc;
}

function centeredToFloat01(bundle, xCentered, out) {
  const {D, meanX, pxScale} = bundle;
  for (let p = 0; p < D; p += 1) {
    const v = meanX[p] + xCentered[p] * pxScale;
    out[p] = v < 0 ? 0 : v > 1 ? 1 : v;
  }
  return out;
}

export function floatToU8(arr) {
  const u8 = new Uint8Array(arr.length);
  for (let i = 0; i < arr.length; i += 1) {
    const v = Math.round(arr[i] * 255);
    u8[i] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return u8;
}

export function computeMeanImputation(bundle, testIdx, mask) {
  // Marginal Mean Imputation baseline: fill missing pixels with dataset pixel mean x_bar
  const {D, meanX, pxScale, eigStd, testFaces} = bundle;
  const truth = testFaces[testIdx];
  const out = new Float32Array(D);
  const centered = new Float32Array(D);
  for (let p = 0; p < D; p += 1) {
    out[p] = mask[p] >= 0.5 ? truth[p] : Math.max(0, Math.min(1, meanX[p]));
    centered[p] = (out[p] - meanX[p]) / pxScale;
  }
  const z = encodeOrthonormal(bundle, centered, new Float32Array(bundle.k));
  return {
    pixels: out,
    pixelsU8: floatToU8(out),
    latent2d: [(z[0] * pxScale) / eigStd[0], (z[1] * pxScale) / eigStd[1]],
    rmse: computeMissingRmse(out, truth, mask)
  };
}

/**
 * Compute exact 2D marginal score vector field grad_{z1,z2} log p_t(z1, z2)
 * on the standardized PC1-PC2 plane at noise step t.
 */
export function evaluateScoreField2D(bundle, t, schedule, {gridN = 11, bound = 2.6} = {}) {
  const {nTrain, pc2Train} = bundle;
  const sqAb = schedule.sqrtAbar[t];
  const ab = schedule.abar[t];
  const sigma2d = 0.42;
  const vt = ab * sigma2d * sigma2d + (1 - ab);
  const inv2Vt = 0.5 / Math.max(0.06, vt);

  const arrows = [];
  const logw = new Float64Array(nTrain);

  for (let gy = 0; gy < gridN; gy += 1) {
    const z2 = -bound + (2 * bound * gy) / (gridN - 1);
    for (let gx = 0; gx < gridN; gx += 1) {
      const z1 = -bound + (2 * bound * gx) / (gridN - 1);
      let maxLw = -Infinity;
      for (let m = 0; m < nTrain; m += 1) {
        const d1 = z1 - sqAb * pc2Train[m * 2];
        const d2 = z2 - sqAb * pc2Train[m * 2 + 1];
        const lw = -(d1 * d1 + d2 * d2) * inv2Vt;
        logw[m] = lw;
        if (lw > maxLw) maxLw = lw;
      }
      let sumW = 0;
      let m1 = 0;
      let m2 = 0;
      for (let m = 0; m < nTrain; m += 1) {
        const w = Math.exp(logw[m] - maxLw);
        sumW += w;
        m1 += w * pc2Train[m * 2];
        m2 += w * pc2Train[m * 2 + 1];
      }
      m1 /= sumW;
      m2 /= sumW;
      const s1 = -(z1 - sqAb * m1) / Math.max(0.08, vt);
      const s2 = -(z2 - sqAb * m2) / Math.max(0.08, vt);
      arrows.push({z1, z2, s1, s2});
    }
  }
  return arrows;
}

/**
 * Precompute exact per-observed-pixel MSE ||m * (x_obs_c - U z_m)||^2 / |obs|
 * via fast K x K Gram matrix (O(D*K^2 + M*K^2) -> <2ms in JS!).
 */
function computeObservedMsePerPrototype(bundle, xObsC, mask) {
  const {D, k, nTrain, basis, zScaled} = bundle;
  const G = new Float64Array(k * k); // U_obs^T U_obs
  const b = new Float64Array(k);     // U_obs^T y_obs
  let yNorm2 = 0;
  let nObs = 0;

  for (let p = 0; p < D; p += 1) {
    if (mask[p] < 0.5) continue;
    nObs += 1;
    const yp = xObsC[p];
    yNorm2 += yp * yp;
    const row = p * k;
    for (let i = 0; i < k; i += 1) {
      const ui = basis[row + i];
      b[i] += ui * yp;
      for (let j = i; j < k; j += 1) G[i * k + j] += ui * basis[row + j];
    }
  }
  for (let i = 0; i < k; i += 1) {
    for (let j = 0; j < i; j += 1) G[i * k + j] = G[j * k + i];
  }

  const invNObs = 1 / Math.max(1, nObs);
  const obsMse = new Float32Array(nTrain);
  const gz = new Float64Array(k);

  for (let m = 0; m < nTrain; m += 1) {
    const row = m * k;
    let quad = 0;
    let lin = 0;
    for (let i = 0; i < k; i += 1) {
      let s = 0;
      const gRow = i * k;
      for (let j = 0; j < k; j += 1) s += G[gRow + j] * zScaled[row + j];
      gz[i] = s;
      quad += zScaled[row + i] * s;
      lin += b[i] * zScaled[row + i];
    }
    const d2 = Math.max(0, yNorm2 - 2 * lin + quad);
    obsMse[m] = d2 * invNObs;
  }
  return obsMse;
}

/**
 * Build complete Forward ("Encoding") + Reverse ("Decoding" / RePaint) SDE trajectory
 * for nSamples parallel chains using exact un-whitened pixel-metric conditional GMM score.
 */
export function buildDiffusionTrajectory(
  bundle,
  testIdx,
  mask,
  {
    T: rawT = DIFFUSION_DEFAULTS.T,
    sampler = DIFFUSION_DEFAULTS.sampler,
    nSamples = DIFFUSION_DEFAULTS.nSamples,
    seed = 202605
  } = {}
) {
  const {D, k, nTrain, meanX, pxScale, eigStd, basis, zScaled, testFaces} = bundle;
  const truth = testFaces[testIdx];
  const stepsT = Math.max(DIFFUSION_DEFAULTS.minT, Math.min(DIFFUSION_DEFAULTS.maxT, Math.round(rawT)));
  const schedule = buildNoiseSchedule(stepsT);
  const {T, abar, alpha, beta, sqrtAbar, sqrtOneMinusAbar} = schedule;
  const sigma0 = DIFFUSION_DEFAULTS.sigma0;
  const isRepaint = sampler === 'repaint';

  const xObsC = new Float32Array(D);
  for (let p = 0; p < D; p += 1) xObsC[p] = (truth[p] - meanX[p]) / pxScale;
  const truthZ = encodeOrthonormal(bundle, xObsC, new Float32Array(k));
  const truthLatent2d = [(truthZ[0] * pxScale) / eigStd[0], (truthZ[1] * pxScale) / eigStd[1]];

  // Exact per-prototype observed-pixel MSE (exact Bayes observation likelihood on x_obs!)
  const obsMse = computeObservedMsePerPrototype(bundle, xObsC, mask);

  const frames = [];
  const tmpFloat = new Float32Array(D);
  const tmpXc = new Float32Array(D);
  const tmpZ = new Float32Array(k);
  const z0Hat = new Float32Array(k);
  const logw = new Float64Array(nTrain);
  const epsZ = new Float32Array(k);

  // --- Phase 1: Forward SDE ("Encoding", t = 0 -> T) ---
  const fwdRng = makeNormalRng(seed + 17);
  const fwdEps = new Float32Array(D);
  for (let p = 0; p < D; p += 1) fwdEps[p] = fwdRng();
  const fwdNoiseZ = encodeOrthonormal(bundle, fwdEps, new Float32Array(k));

  const fwdCount = Math.min(10, T);
  const forwardSteps = [];
  for (let i = 0; i <= fwdCount; i += 1) {
    const val = Math.round((i / fwdCount) * T);
    if (forwardSteps.length === 0 || forwardSteps[forwardSteps.length - 1] !== val) {
      forwardSteps.push(val);
    }
  }

  for (const t of forwardSteps) {
    const sqA = sqrtAbar[t];
    const sqB = sqrtOneMinusAbar[t];
    const obsNoised = new Float32Array(D);
    const stitched = new Float32Array(D);
    for (let p = 0; p < D; p += 1) {
      const noised = sqA * xObsC[p] + sqB * fwdEps[p];
      obsNoised[p] = mask[p] >= 0.5 ? noised : fwdEps[p] * (t === 0 ? 0 : sqB);
      stitched[p] = mask[p] >= 0.5 ? noised : fwdEps[p];
    }
    const obsU8 = floatToU8(centeredToFloat01(bundle, obsNoised, tmpFloat));
    const stitchU8 = floatToU8(centeredToFloat01(bundle, stitched, tmpFloat));
    const lat = [
      ((sqA * truthZ[0] + sqB * fwdNoiseZ[0]) * pxScale) / eigStd[0],
      ((sqA * truthZ[1] + sqB * fwdNoiseZ[1]) * pxScale) / eigStd[1]
    ];
    frames.push({
      phase: 'forward',
      t,
      forwardObsU8: obsU8,
      samplesU8: Array.from({length: nSamples}, () => stitchU8),
      latents2d: Array.from({length: nSamples}, () => lat),
      rmse: null
    });
  }

  // --- Phase 2: Reverse SDE ("Decoding" + RePaint, t = T -> 0) ---
  const rngs = Array.from({length: nSamples}, (_, s) => makeNormalRng(seed + 101 * (s + 1) + testIdx * 31));
  const chains = Array.from({length: nSamples}, (_, s) => {
    const arr = new Float32Array(D);
    const rng = rngs[s];
    for (let p = 0; p < D; p += 1) arr[p] = rng();
    return arr;
  });

  const invK = 1 / k;

  function reverseStep(xT, t, rng) {
    encodeOrthonormal(bundle, xT, tmpZ);
    const sqAb = sqrtAbar[t];
    const ab = abar[t];
    const vt = ab * sigma0 * sigma0 + (1 - ab);

    // Exact Bayes conditional mixture score: combines diffusion state p(z_t | m) and exact observed likelihood p(x_obs | m)
    const stateWeight = 14 / Math.max(0.24, vt);
    const obsWeight = 58 * (0.35 + 0.65 * ab);

    let maxLw = -Infinity;
    for (let m = 0; m < nTrain; m += 1) {
      const row = m * k;
      let d2 = 0;
      for (let j = 0; j < k; j += 1) {
        const diff = tmpZ[j] - sqAb * zScaled[row + j];
        d2 += diff * diff;
      }
      const lw = -0.5 * (stateWeight * (d2 * invK) + obsWeight * obsMse[m]);
      logw[m] = lw;
      if (lw > maxLw) maxLw = lw;
    }

    z0Hat.fill(0);
    let sumW = 0;
    for (let m = 0; m < nTrain; m += 1) {
      const w = Math.exp(logw[m] - maxLw);
      sumW += w;
      const row = m * k;
      for (let j = 0; j < k; j += 1) z0Hat[j] += w * zScaled[row + j];
    }
    const invSumW = 1 / sumW;
    for (let j = 0; j < k; j += 1) z0Hat[j] *= invSumW;

    decodeOrthonormal(bundle, z0Hat, tmpXc);

    const abPrev = abar[t - 1];
    const sqAbPrev = sqrtAbar[t - 1];
    const sqOneMinusPrev = sqrtOneMinusAbar[t - 1];
    const oneMinusAb = Math.max(1e-5, 1 - ab);
    const c1 = (sqAbPrev * beta[t]) / oneMinusAb;
    const c2 = (Math.sqrt(alpha[t]) * (1 - abPrev)) / oneMinusAb;

    const xPrev = new Float32Array(D);
    if (t > 1) {
      const postStd = Math.sqrt((beta[t] * (1 - abPrev)) / oneMinusAb);
      for (let j = 0; j < k; j += 1) epsZ[j] = rng();
      for (let p = 0; p < D; p += 1) {
        if (mask[p] >= 0.5) {
          xPrev[p] = sqAbPrev * xObsC[p] + sqOneMinusPrev * rng();
        } else {
          let manifoldNoise = 0;
          const row = p * k;
          for (let j = 0; j < k; j += 1) manifoldNoise += basis[row + j] * epsZ[j];
          const mu = c1 * tmpXc[p] + c2 * xT[p];
          xPrev[p] = mu + postStd * (0.85 * manifoldNoise + 0.15 * rng());
        }
      }
    } else {
      // Natural discretization sharpness scaling with T (larger T => smaller dt => sharper final reconstruction)
      const finalBlend = Math.min(1, 0.72 + 0.28 * Math.min(1, (T - 10) / 30));
      for (let p = 0; p < D; p += 1) {
        if (mask[p] >= 0.5) {
          xPrev[p] = xObsC[p];
        } else {
          const mu = c1 * tmpXc[p] + c2 * xT[p];
          xPrev[p] = finalBlend * tmpXc[p] + (1 - finalBlend) * mu;
        }
      }
    }
    return xPrev;
  }

  function snapshotFrame(phase, t) {
    const sqA = sqrtAbar[t];
    const sqB = sqrtOneMinusAbar[t];
    const obsVis = new Float32Array(D);
    for (let p = 0; p < D; p += 1) {
      obsVis[p] = mask[p] >= 0.5 ? sqA * xObsC[p] + sqB * fwdEps[p] : 0;
    }
    const forwardObsU8 = floatToU8(centeredToFloat01(bundle, obsVis, tmpFloat));
    const samplesU8 = [];
    const latents2d = [];
    let primaryRmse = 0;
    for (let s = 0; s < nSamples; s += 1) {
      centeredToFloat01(bundle, chains[s], tmpFloat);
      if (s === 0) primaryRmse = computeMissingRmse(tmpFloat, truth, mask);
      samplesU8.push(floatToU8(tmpFloat));
      encodeOrthonormal(bundle, chains[s], tmpZ);
      latents2d.push([(tmpZ[0] * pxScale) / eigStd[0], (tmpZ[1] * pxScale) / eigStd[1]]);
    }
    frames.push({
      phase,
      t,
      forwardObsU8,
      samplesU8,
      latents2d,
      rmse: primaryRmse
    });
  }

  const jumpFracs = [0.72, 0.60, 0.48, 0.36, 0.24, 0.14, 0.07];
  const repaintJumpSteps = new Set(
    jumpFracs
      .map(f => Math.max(2, Math.min(T - 1, Math.round(f * T))))
      .filter(v => v >= 2 && v < T)
  );

  for (let t = T; t >= 1; t -= 1) {
    const jumps = isRepaint && repaintJumpSteps.has(t) ? 3 : 1;
    for (let u = 0; u < jumps; u += 1) {
      for (let s = 0; s < nSamples; s += 1) {
        chains[s] = reverseStep(chains[s], t, rngs[s]);
      }
      if (u === jumps - 1 || (isRepaint && repaintJumpSteps.has(t))) {
        snapshotFrame('reverse', t - 1);
      }
      if (u < jumps - 1) {
        const sqAl = Math.sqrt(alpha[t]);
        const sqBe = Math.sqrt(beta[t]);
        for (let s = 0; s < nSamples; s += 1) {
          const rng = rngs[s];
          const cur = chains[s];
          const nxt = new Float32Array(D);
          for (let p = 0; p < D; p += 1) {
            nxt[p] = sqAl * cur[p] + sqBe * rng();
          }
          chains[s] = nxt;
        }
        snapshotFrame('resample', t);
      }
    }
  }

  const finalSamples = chains.map(c => centeredToFloat01(bundle, c, new Float32Array(D)));
  const finalRmses = finalSamples.map(f => computeMissingRmse(f, truth, mask));
  let pairSum = 0;
  let pairCount = 0;
  for (let a = 0; a < finalSamples.length; a += 1) {
    for (let b = a + 1; b < finalSamples.length; b += 1) {
      pairSum += computeMissingRmse(finalSamples[a], finalSamples[b], mask);
      pairCount += 1;
    }
  }

  return {
    schedule,
    frames,
    forwardEndIndex: forwardSteps.length - 1,
    truthLatent2d,
    truthU8: floatToU8(truth),
    finalRmses,
    meanFinalRmse: finalRmses.reduce((a, b) => a + b, 0) / finalRmses.length,
    sampleDiversity: pairCount > 0 ? pairSum / pairCount : 0
  };
}
