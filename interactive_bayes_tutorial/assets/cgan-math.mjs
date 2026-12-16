// Conditional GAN (CGAN) vs Vanilla GAN live inference engine on MNIST 0–4 (14x14)
// Loads 19 dense Int8-quantized checkpoints across 500 epochs trained on 5,000 real MNIST digits
// and supports continuous smooth epoch interpolation for 60fps replay.

export const CGAN_DEFAULTS = Object.freeze({
  targetDigit: 4,
  batchSize: 9,
  defaultSeed: 20260802,
  defaultEpoch: 500,
  stepChunk: 10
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

export function sampleNoiseBatch(seed, n = CGAN_DEFAULTS.batchSize, zDim = 10) {
  const rng = mulberry32(seed);
  const normal = makeNormal(rng);
  const batch = new Array(n);
  for (let i = 0; i < n; i += 1) {
    const z = new Float32Array(zDim);
    for (let j = 0; j < zDim; j += 1) {
      z[j] = normal();
    }
    batch[i] = z;
  }
  return batch;
}

function unpackLayers(layerSpecs, dataView, baseOffset) {
  return layerSpecs.map(spec => {
    const [wOff, wLen] = spec.w;
    const [bOff, bLen] = spec.b;
    const qW = new Int8Array(dataView.buffer, baseOffset + wOff, wLen);
    const bBytes = new Uint8Array(dataView.buffer, baseOffset + bOff, bLen);
    const bCopy = new Uint8Array(bLen);
    bCopy.set(bBytes);
    const bias = new Float32Array(bCopy.buffer);
    return {
      inDim: spec.in,
      outDim: spec.out,
      scale: spec.scale,
      qW,
      bias
    };
  });
}

export function parseCganBundle(arrayBuffer) {
  const dv = new DataView(arrayBuffer);
  const headerLen = dv.getUint32(0, true);
  const headerBytes = new Uint8Array(arrayBuffer, 4, headerLen);
  const header = JSON.parse(new TextDecoder('utf-8').decode(headerBytes));
  const payloadBase = 4 + headerLen;

  return {
    version: header.version,
    zDim: header.zDim,
    nClasses: header.nClasses,
    imgSide: header.imgSide,
    epochs: header.epochs,
    maxEpoch: header.maxEpoch || header.epochs[header.epochs.length - 1],
    classifierAcc: header.classifierAcc,
    dMatrix: header.dMatrix,
    cganHistory: header.cganHistory,
    vanillaHistory: header.vanillaHistory,
    cganCheckpoints: header.cganCheckpoints.map(cp => ({
      epoch: cp.epoch,
      layers: unpackLayers(cp.layers, dv, payloadBase)
    })),
    vanillaCheckpoints: header.vanillaCheckpoints.map(cp => ({
      epoch: cp.epoch,
      layers: unpackLayers(cp.layers, dv, payloadBase)
    })),
    classifier: unpackLayers(header.classifier, dv, payloadBase)
  };
}

export function forwardQuantMLP(layers, input, outAct = 'linear', alpha = 0.2) {
  let cur = input;
  const nL = layers.length;
  for (let l = 0; l < nL; l += 1) {
    const {inDim, outDim, scale, qW, bias} = layers[l];
    const next = new Float32Array(outDim);
    const isLast = l === nL - 1;
    for (let o = 0; o < outDim; o += 1) {
      next[o] = bias[o];
    }
    for (let i = 0; i < inDim; i += 1) {
      const xi = cur[i];
      if (xi === 0) continue;
      const rowBase = i * outDim;
      const scaledX = xi * scale;
      for (let o = 0; o < outDim; o += 1) {
        next[o] += scaledX * qW[rowBase + o];
      }
    }
    if (!isLast) {
      for (let o = 0; o < outDim; o += 1) {
        if (next[o] < 0) next[o] *= alpha;
      }
    } else if (outAct === 'tanh') {
      for (let o = 0; o < outDim; o += 1) {
        next[o] = Math.tanh(next[o]);
      }
    }
    cur = next;
  }
  return cur;
}

export function classifyDigit(bundle, pixels01) {
  const logits = forwardQuantMLP(bundle.classifier, pixels01, 'linear', 0.0);
  let maxLogit = -Infinity;
  let pred = 0;
  for (let c = 0; c < logits.length; c += 1) {
    if (logits[c] > maxLogit) {
      maxLogit = logits[c];
      pred = c;
    }
  }
  let denom = 0;
  for (let c = 0; c < logits.length; c += 1) {
    denom += Math.exp(logits[c] - maxLogit);
  }
  return {pred, prob: 1 / denom};
}

function findBracket(epochs, epochVal) {
  const maxEp = epochs[epochs.length - 1];
  const e = Math.max(0, Math.min(maxEp, epochVal));
  if (e <= epochs[0]) return {i0: 0, i1: 0, t: 0};
  if (e >= maxEp) return {i0: epochs.length - 1, i1: epochs.length - 1, t: 0};
  let lo = 0;
  while (lo + 1 < epochs.length && epochs[lo + 1] < e) {
    lo += 1;
  }
  const e0 = epochs[lo];
  const e1 = epochs[lo + 1];
  const t = e1 > e0 ? (e - e0) / (e1 - e0) : 0;
  return {i0: lo, i1: lo + 1, t};
}

function evalBlendedPixels(checkpoints, bracket, input) {
  const out0 = forwardQuantMLP(checkpoints[bracket.i0].layers, input, 'tanh', 0.2);
  const px = new Float32Array(out0.length);
  if (bracket.t <= 1e-4 || bracket.i0 === bracket.i1) {
    for (let p = 0; p < out0.length; p += 1) {
      px[p] = Math.max(0, Math.min(1, (out0[p] + 1) * 0.5));
    }
    return px;
  }
  const out1 = forwardQuantMLP(checkpoints[bracket.i1].layers, input, 'tanh', 0.2);
  const w1 = bracket.t;
  const w0 = 1 - w1;
  for (let p = 0; p < out0.length; p += 1) {
    const v0 = (out0[p] + 1) * 0.5;
    const v1 = (out1[p] + 1) * 0.5;
    px[p] = Math.max(0, Math.min(1, w0 * v0 + w1 * v1));
  }
  return px;
}

export function interpolateHistory(history, epochVal) {
  if (!history.length) return {epoch: 0, match: 0};
  if (epochVal <= history[0].epoch) return history[0];
  const last = history[history.length - 1];
  if (epochVal >= last.epoch) return last;
  let lo = 0;
  while (lo + 1 < history.length && history[lo + 1].epoch < epochVal) {
    lo += 1;
  }
  const h0 = history[lo];
  const h1 = history[lo + 1];
  const span = h1.epoch - h0.epoch;
  const t = span > 0 ? (epochVal - h0.epoch) / span : 0;
  return {
    epoch: epochVal,
    match: h0.match + (h1.match - h0.match) * t
  };
}

export function generateComparisonAtEpoch(bundle, epochVal, targetDigit, zBatch) {
  const clamped = Math.max(0, Math.min(bundle.maxEpoch, epochVal));
  const bracket = findBracket(bundle.epochs, clamped);
  const nClasses = bundle.nClasses;
  const zDim = bundle.zDim;

  const vanilla = [];
  const cgan = [];
  let vanMatches = 0;
  let cganMatches = 0;

  for (let i = 0; i < zBatch.length; i += 1) {
    const z = zBatch[i];

    // 1. Vanilla GAN G(z)
    const vanPx = evalBlendedPixels(bundle.vanillaCheckpoints, bracket, z);
    const vanCls = classifyDigit(bundle, vanPx);
    const vanOk = vanCls.pred === targetDigit;
    if (vanOk) vanMatches += 1;
    vanilla.push({
      pixels: vanPx,
      pred: vanCls.pred,
      prob: vanCls.prob,
      matches: vanOk
    });

    // 2. Conditional GAN G(z | y)
    const condIn = new Float32Array(zDim + nClasses);
    condIn.set(z, 0);
    condIn[zDim + targetDigit] = 1.0;
    const cganPx = evalBlendedPixels(bundle.cganCheckpoints, bracket, condIn);
    const cganCls = classifyDigit(bundle, cganPx);
    const cganOk = cganCls.pred === targetDigit;
    if (cganOk) cganMatches += 1;
    cgan.push({
      pixels: cganPx,
      pred: cganCls.pred,
      prob: cganCls.prob,
      matches: cganOk
    });
  }

  return {
    epoch: clamped,
    targetDigit,
    vanilla,
    cgan,
    vanillaMatches: vanMatches,
    cganMatches: cganMatches,
    vanillaMatchRate: vanMatches / zBatch.length,
    cganMatchRate: cganMatches / zBatch.length
  };
}

export function summarizeDMatrix(dMatrix) {
  let diagSum = 0;
  let offSum = 0;
  let offCount = 0;
  const K = dMatrix.length;
  for (let i = 0; i < K; i += 1) {
    for (let j = 0; j < K; j += 1) {
      if (i === j) diagSum += dMatrix[i][j];
      else {
        offSum += dMatrix[i][j];
        offCount += 1;
      }
    }
  }
  return {
    diagMean: diagSum / K,
    offDiagMean: offSum / Math.max(1, offCount)
  };
}
