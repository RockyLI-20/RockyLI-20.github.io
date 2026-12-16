// Real-time 2D Generative Adversarial Network (GAN) engine with Adam backprop
// Goodfellow et al. (2014): min_G max_D E[ln D(x)] + E[ln(1 - D(G(z)))]

export const GAN_DEFAULTS = Object.freeze({
  target: 'two-moons',
  regime: 'balanced',
  dSteps: 2,
  totalSteps: 1000,
  minSteps: 400,
  maxSteps: 2000,
  stepChunk: 50,
  batchSize: 48,
  nRealDisplay: 180,
  nFakeDisplay: 160,
  gridLines: 9,
  gridSamples: 33,
  heatmapRes: 28,
  domain: [-3.2, 3.2]
});

export const GAN_TARGETS = Object.freeze({
  'two-modes': {
    label: 'Two Modes',
    modes: [[-1.5, -1.0], [1.5, 1.0]],
    sd: 0.5,
    modeRadius: 1.15
  },
  'four-ring': {
    label: '4-Mode Ring',
    modes: [[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -2.0]],
    sd: 0.4,
    modeRadius: 0.95
  },
  'two-moons': {
    label: 'Two Moons',
    modes: [[-0.5, 0.85], [0.5, -0.85]],
    sd: 0.2,
    modeRadius: 0.85
  }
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
    let v = 0;
    while (u <= 1e-12) u = rng();
    v = rng();
    const r = Math.sqrt(-2 * Math.log(u));
    const th = 2 * Math.PI * v;
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
}

function sigmoid(x) {
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1 / (1 + e);
  }
  const e = Math.exp(x);
  return e / (1 + e);
}

export function sampleRealPoint(targetKey, rng, normal) {
  const spec = GAN_TARGETS[targetKey] || GAN_TARGETS['two-modes'];
  if (targetKey === 'two-moons') {
    const upper = rng() < 0.5;
    const th = rng() * Math.PI;
    const x = upper ? -0.5 + 1.5 * Math.cos(th) : 0.5 + 1.5 * Math.cos(th + Math.PI);
    const y = upper ? -0.35 + 1.5 * Math.sin(th) : 0.35 + 1.5 * Math.sin(th + Math.PI);
    return [x + spec.sd * normal(), y + spec.sd * normal()];
  }
  const modes = spec.modes;
  const idx = Math.floor(rng() * modes.length);
  const [mx, my] = modes[idx];
  return [mx + spec.sd * normal(), my + spec.sd * normal()];
}

// Compact 2-hidden-layer MLP with tanh activations + Adam optimizer
class MLP {
  constructor(dims, rng, initScale = 1.0) {
    this.dims = dims;
    this.nLayers = dims.length - 1;
    this.W = [];
    this.b = [];
    this.gW = [];
    this.gb = [];
    this.mW = [];
    this.vW = [];
    this.mb = [];
    this.vb = [];
    this.adamT = 0;

    for (let l = 0; l < this.nLayers; l += 1) {
      const fanIn = dims[l];
      const fanOut = dims[l + 1];
      const scale = initScale * Math.sqrt(2 / (fanIn + fanOut));
      const w = new Float64Array(fanOut * fanIn);
      const b = new Float64Array(fanOut);
      for (let i = 0; i < w.length; i += 1) {
        // Uniform Xavier-like init
        w[i] = (rng() * 2 - 1) * Math.sqrt(3) * scale;
      }
      this.W.push(w);
      this.b.push(b);
      this.gW.push(new Float64Array(w.length));
      this.gb.push(new Float64Array(fanOut));
      this.mW.push(new Float64Array(w.length));
      this.vW.push(new Float64Array(w.length));
      this.mb.push(new Float64Array(fanOut));
      this.vb.push(new Float64Array(fanOut));
    }
  }

  zeroGrad() {
    for (let l = 0; l < this.nLayers; l += 1) {
      this.gW[l].fill(0);
      this.gb[l].fill(0);
    }
  }

  // Forward a single vector x (length dims[0]), returns {out, acts}
  forward(x) {
    const acts = [x];
    let cur = x;
    for (let l = 0; l < this.nLayers; l += 1) {
      const fanIn = this.dims[l];
      const fanOut = this.dims[l + 1];
      const W = this.W[l];
      const b = this.b[l];
      const next = new Float64Array(fanOut);
      const isLast = l === this.nLayers - 1;
      for (let o = 0; o < fanOut; o += 1) {
        let s = b[o];
        const row = o * fanIn;
        for (let i = 0; i < fanIn; i += 1) {
          s += W[row + i] * cur[i];
        }
        next[o] = isLast ? s : Math.tanh(s);
      }
      acts.push(next);
      cur = next;
    }
    return {out: cur, acts};
  }

  // Backward from dOut (length dims[last]), optionally accumulate parameter grads, return dInput
  backward(acts, dOut, accumParams = true) {
    let delta = dOut;
    for (let l = this.nLayers - 1; l >= 0; l -= 1) {
      const fanIn = this.dims[l];
      const fanOut = this.dims[l + 1];
      const prev = acts[l];
      const W = this.W[l];
      const gW = this.gW[l];
      const gb = this.gb[l];
      const nextDelta = new Float64Array(fanIn);

      for (let o = 0; o < fanOut; o += 1) {
        const d = delta[o];
        if (accumParams) gb[o] += d;
        const row = o * fanIn;
        for (let i = 0; i < fanIn; i += 1) {
          if (accumParams) gW[row + i] += d * prev[i];
          nextDelta[i] += W[row + i] * d;
        }
      }

      if (l > 0) {
        for (let i = 0; i < fanIn; i += 1) {
          const a = prev[i];
          nextDelta[i] *= 1 - a * a;
        }
      }
      delta = nextDelta;
    }
    return delta;
  }

  stepAdam(lr, scale = 1, beta1 = 0.5, beta2 = 0.999, weightDecay = 0, gradClip = 5.0) {
    this.adamT += 1;
    const bc1 = 1 - Math.pow(beta1, this.adamT);
    const bc2 = 1 - Math.pow(beta2, this.adamT);
    const eps = 1e-8;

    for (let l = 0; l < this.nLayers; l += 1) {
      const W = this.W[l];
      const b = this.b[l];
      const gW = this.gW[l];
      const gb = this.gb[l];
      const mW = this.mW[l];
      const vW = this.vW[l];
      const mb = this.mb[l];
      const vb = this.vb[l];

      for (let i = 0; i < W.length; i += 1) {
        let g = gW[i] * scale + weightDecay * W[i];
        if (g > gradClip) g = gradClip;
        else if (g < -gradClip) g = -gradClip;
        mW[i] = beta1 * mW[i] + (1 - beta1) * g;
        vW[i] = beta2 * vW[i] + (1 - beta2) * g * g;
        const mHat = mW[i] / bc1;
        const vHat = vW[i] / bc2;
        W[i] -= lr * mHat / (Math.sqrt(vHat) + eps);
      }

      for (let i = 0; i < b.length; i += 1) {
        let g = gb[i] * scale;
        if (g > gradClip) g = gradClip;
        else if (g < -gradClip) g = -gradClip;
        mb[i] = beta1 * mb[i] + (1 - beta1) * g;
        vb[i] = beta2 * vb[i] + (1 - beta2) * g * g;
        const mHat = mb[i] / bc1;
        const vHat = vb[i] / bc2;
        b[i] -= lr * mHat / (Math.sqrt(vHat) + eps);
      }
    }
  }
}

export class GanSession {
  constructor(opts = {}) {
    this.target = opts.target || GAN_DEFAULTS.target;
    this.regime = opts.regime || GAN_DEFAULTS.regime;
    this.dSteps = opts.dSteps ?? GAN_DEFAULTS.dSteps;
    this.totalSteps = opts.totalSteps ?? GAN_DEFAULTS.totalSteps;
    this.batchSize = opts.batchSize ?? GAN_DEFAULTS.batchSize;

    const targetOffset = this.target === 'two-modes' ? 101 : this.target === 'four-ring' ? 202 : 303;
    const regimeOffset = this.regime === 'collapse' ? 700 : 0;
    this.rng = mulberry32(20260801 + targetOffset + regimeOffset);
    this.normal = makeNormal(this.rng);

    // Fixed real dataset for display & evaluation
    this.realPoints = [];
    for (let i = 0; i < GAN_DEFAULTS.nRealDisplay; i += 1) {
      this.realPoints.push(sampleRealPoint(this.target, this.rng, this.normal));
    }

    // Fixed latent noise points for smooth animation across steps
    const zRng = mulberry32(990011);
    const zNorm = makeNormal(zRng);
    this.fixedZ = [];
    for (let i = 0; i < GAN_DEFAULTS.nFakeDisplay; i += 1) {
      this.fixedZ.push([zNorm(), zNorm()]);
    }

    // Track 6 prominent latent particles (on a clean circle in z-space)
    this.trackedZ = [
      [-1.2, -1.0],
      [0.0, -1.2],
      [1.2, -1.0],
      [-1.2, 1.0],
      [0.0, 1.2],
      [1.2, 1.0]
    ];

    // Regular latent coordinate grid z in [-2, 2]^2 for generation warp visualization
    this.latentGridH = [];
    this.latentGridV = [];
    const nLines = GAN_DEFAULTS.gridLines;
    const nSamp = GAN_DEFAULTS.gridSamples;
    for (let li = 0; li < nLines; li += 1) {
      const c = -2 + (4 * li) / (nLines - 1);
      const hLine = [];
      const vLine = [];
      for (let si = 0; si < nSamp; si += 1) {
        const t = -2 + (4 * si) / (nSamp - 1);
        hLine.push([t, c]);
        vLine.push([c, t]);
      }
      this.latentGridH.push(hLine);
      this.latentGridV.push(vLine);
    }

    // Build Generator G: R^2 -> R^2 and Discriminator D: R^2 -> R^1 (logit)
    // Under collapse regime, an over-aggressive G with a narrow/under-trained D triggers genuine mode collapse
    if (this.regime === 'collapse') {
      this.G = new MLP([2, 16, 16, 2], this.rng, 0.25);
      this.D = new MLP([2, 12, 12, 1], this.rng, 0.9);
      // Slight initial offset breaks symmetry so G locks onto one mode
      this.G.b[this.G.nLayers - 1][0] = 0.35;
      this.G.b[this.G.nLayers - 1][1] = 0.25;
      this.warmupDiscriminator(10);
    } else {
      this.G = new MLP([2, 32, 32, 2], this.rng, 0.5);
      this.D = new MLP([2, 32, 32, 1], this.rng, 0.9);
      this.warmupDiscriminator(18);
    }

    this.step = 0;
    this.history = [];
    this.trackedTrails = this.trackedZ.map(z => {
      const gx = this.G.forward(z).out;
      return [[gx[0], gx[1]]];
    });
    this.recordMetrics();
  }

  warmupDiscriminator(nIter) {
    const B = this.batchSize;
    for (let k = 0; k < nIter; k += 1) {
      this.D.zeroGrad();
      const realBatch = this.sampleBatchReal(B);
      const zBatch = this.sampleBatchZ(B);
      for (let i = 0; i < B; i += 1) {
        const fR = this.D.forward(realBatch[i]);
        const pR = sigmoid(fR.out[0]);
        this.D.backward(fR.acts, [pR - 1], true);

        const gx = this.G.forward(zBatch[i]).out;
        const fF = this.D.forward(gx);
        const pF = sigmoid(fF.out[0]);
        this.D.backward(fF.acts, [pF], true);
      }
      this.D.stepAdam(0.02, 1 / B, 0.5, 0.999, 0.0005);
    }
  }

  sampleBatchReal(B) {
    const out = new Array(B);
    for (let i = 0; i < B; i += 1) {
      out[i] = sampleRealPoint(this.target, this.rng, this.normal);
    }
    return out;
  }

  sampleBatchZ(B) {
    const out = new Array(B);
    for (let i = 0; i < B; i += 1) {
      out[i] = [this.normal(), this.normal()];
    }
    return out;
  }

  trainOneStep() {
    const B = this.batchSize;
    const isCollapse = this.regime === 'collapse';
    const progress = Math.min(1, this.step / Math.max(1, this.totalSteps));
    // Smooth cosine decay in balanced mode lets G and D lock tightly onto Nash equilibrium
    const decay = isCollapse ? 1.0 : 0.12 + 0.88 * 0.5 * (1 + Math.cos(Math.PI * progress));
    const dUpdates = isCollapse ? 1 : this.dSteps;
    const gUpdates = isCollapse ? 5 : 1;
    const lrD = (isCollapse ? 0.004 : 0.011) * decay;
    const lrG = (isCollapse ? 0.032 : 0.009) * decay;
    const wdD = isCollapse ? 0.0 : 0.0004;
    const wdG = isCollapse ? 0.0 : 0.0001;

    // 1. Update Discriminator D: maximize E[ln D(x)] + E[ln(1 - D(G(z)))]
    for (let k = 0; k < dUpdates; k += 1) {
      this.D.zeroGrad();
      const realBatch = this.sampleBatchReal(B);
      const zBatch = this.sampleBatchZ(B);

      for (let i = 0; i < B; i += 1) {
        // Real sample: loss = -ln(sigmoid(u)), dL/du = sigmoid(u) - 1
        const rx = realBatch[i];
        const fR = this.D.forward(rx);
        const pR = sigmoid(fR.out[0]);
        this.D.backward(fR.acts, [pR - 1], true);

        // Fake sample: loss = -ln(1 - sigmoid(u)), dL/du = sigmoid(u)
        const gx = this.G.forward(zBatch[i]).out;
        const fF = this.D.forward(gx);
        const pF = sigmoid(fF.out[0]);
        this.D.backward(fF.acts, [pF], true);
      }
      this.D.stepAdam(lrD, 1 / B, 0.5, 0.999, wdD);
    }

    // 2. Update Generator G: minimize -E[ln D(G(z))] (non-saturating Goodfellow loss)
    for (let k = 0; k < gUpdates; k += 1) {
      this.G.zeroGrad();
      const zBatch = this.sampleBatchZ(B);
      for (let i = 0; i < B; i += 1) {
        const fG = this.G.forward(zBatch[i]);
        const fD = this.D.forward(fG.out);
        const pF = sigmoid(fD.out[0]);
        // d(-ln sigmoid(u))/du = sigmoid(u) - 1
        const dGx = this.D.backward(fD.acts, [pF - 1], false);
        this.G.backward(fG.acts, dGx, true);
      }
      this.G.stepAdam(lrG, 1 / B, 0.5, 0.999, wdG);
    }

    this.step += 1;
    const trailStride = Math.max(5, Math.round(this.totalSteps / 80));
    if (this.step % trailStride === 0 || this.step === this.totalSteps) {
      for (let i = 0; i < this.trackedZ.length; i += 1) {
        const gx = this.G.forward(this.trackedZ[i]).out;
        const trail = this.trackedTrails[i];
        trail.push([gx[0], gx[1]]);
        if (trail.length > 26) trail.shift();
      }
    }
    const metricStride = Math.max(4, Math.round(this.totalSteps / 200));
    if (this.step % metricStride === 0 || this.step === this.totalSteps) {
      this.recordMetrics();
    }
  }

  trainSteps(count) {
    const target = Math.min(this.totalSteps, this.step + count);
    while (this.step < target) {
      this.trainOneStep();
    }
    // Guarantee latest step always has fresh metrics for UI display
    if (!this.history.length || this.history[this.history.length - 1].step !== this.step) {
      this.recordMetrics();
    }
  }

  // Evaluate D(x) and adversarial push vector grad_x ln D(x) = (1 - D(x)) grad_x logit(x)
  evalDiscriminatorWithGrad(pt) {
    const fD = this.D.forward(pt);
    const p = sigmoid(fD.out[0]);
    const gradLogit = this.D.backward(fD.acts, [1], false);
    const scale = 1 - p;
    return {
      prob: p,
      pushX: scale * gradLogit[0],
      pushY: scale * gradLogit[1]
    };
  }

  computeMetrics() {
    const eps = 1e-6;
    let dRealSum = 0;
    let dFakeSum = 0;
    let objSum = 0;

    for (let i = 0; i < this.realPoints.length; i += 1) {
      const p = sigmoid(this.D.forward(this.realPoints[i]).out[0]);
      dRealSum += p;
      objSum += Math.log(Math.max(eps, p));
    }
    const dReal = dRealSum / this.realPoints.length;
    const termReal = objSum / this.realPoints.length;

    let fakeObj = 0;
    const fakePts = new Array(this.fixedZ.length);
    for (let i = 0; i < this.fixedZ.length; i += 1) {
      const gx = this.G.forward(this.fixedZ[i]).out;
      fakePts[i] = [gx[0], gx[1]];
      const p = sigmoid(this.D.forward(gx).out[0]);
      dFakeSum += p;
      fakeObj += Math.log(Math.max(eps, 1 - p));
    }
    const dFake = dFakeSum / this.fixedZ.length;
    const termFake = fakeObj / this.fixedZ.length;
    const minimaxLoss = termReal + termFake;

    // Symmetric Chamfer-like 2D distribution distance (mean nearest-neighbor distance)
    let r2f = 0;
    for (let i = 0; i < this.realPoints.length; i += 1) {
      const [rx, ry] = this.realPoints[i];
      let best = Infinity;
      for (let j = 0; j < fakePts.length; j += 1) {
        const dx = rx - fakePts[j][0];
        const dy = ry - fakePts[j][1];
        const d2 = dx * dx + dy * dy;
        if (d2 < best) best = d2;
      }
      r2f += Math.sqrt(best);
    }
    let f2r = 0;
    for (let j = 0; j < fakePts.length; j += 1) {
      const [fx, fy] = fakePts[j];
      let best = Infinity;
      for (let i = 0; i < this.realPoints.length; i += 1) {
        const dx = fx - this.realPoints[i][0];
        const dy = fy - this.realPoints[i][1];
        const d2 = dx * dx + dy * dy;
        if (d2 < best) best = d2;
      }
      f2r += Math.sqrt(best);
    }
    const distScore = 0.5 * (r2f / this.realPoints.length + f2r / fakePts.length);

    // Mode coverage breakdown
    const spec = GAN_TARGETS[this.target] || GAN_TARGETS['two-modes'];
    const modes = spec.modes;
    const counts = new Array(modes.length).fill(0);
    let insideAny = 0;
    for (let j = 0; j < fakePts.length; j += 1) {
      const [fx, fy] = fakePts[j];
      let bestIdx = -1;
      let bestD = Infinity;
      for (let m = 0; m < modes.length; m += 1) {
        const dx = fx - modes[m][0];
        const dy = fy - modes[m][1];
        const d = Math.hypot(dx, dy);
        if (d < bestD) {
          bestD = d;
          bestIdx = m;
        }
      }
      if (this.target === 'two-moons') {
        // Assign to upper/lower crescent by distance to moon arcs
        let dUpper = Infinity;
        let dLower = Infinity;
        for (let k = 0; k <= 16; k += 1) {
          const th = (k / 16) * Math.PI;
          const du = Math.hypot(fx - (-0.5 + 1.5 * Math.cos(th)), fy - (-0.35 + 1.5 * Math.sin(th)));
          const dl = Math.hypot(fx - (0.5 + 1.5 * Math.cos(th + Math.PI)), fy - (0.35 + 1.5 * Math.sin(th + Math.PI)));
          if (du < dUpper) dUpper = du;
          if (dl < dLower) dLower = dl;
        }
        const mBest = Math.min(dUpper, dLower);
        if (mBest <= 0.55) {
          counts[dUpper <= dLower ? 0 : 1] += 1;
          insideAny += 1;
        }
      } else if (bestD <= spec.modeRadius) {
        counts[bestIdx] += 1;
        insideAny += 1;
      }
    }

    const modeShares = counts.map(c => c / fakePts.length);
    const activeModes = modeShares.filter(s => s >= 0.08).length;

    return {
      step: this.step,
      dReal,
      dFake,
      minimaxLoss,
      distScore,
      modeShares,
      activeModes,
      totalModes: modes.length,
      onManifold: insideAny / fakePts.length
    };
  }

  recordMetrics() {
    this.history.push(this.computeMetrics());
  }

  getSnapshot() {
    const fakePoints = [];
    const pushVectors = [];
    for (let i = 0; i < this.fixedZ.length; i += 1) {
      const gx = this.G.forward(this.fixedZ[i]).out;
      const pt = [gx[0], gx[1]];
      fakePoints.push(pt);
      if (i % 4 === 0) {
        const info = this.evalDiscriminatorWithGrad(pt);
        pushVectors.push({x: pt[0], y: pt[1], vx: info.pushX, vy: info.pushY, prob: info.prob});
      }
    }

    const tracked = this.trackedZ.map((z, idx) => {
      const gx = this.G.forward(z).out;
      return {z, x: [gx[0], gx[1]], trail: this.trackedTrails[idx]};
    });

    const warpedGridH = this.latentGridH.map(line =>
      line.map(z => {
        const gx = this.G.forward(z).out;
        return [gx[0], gx[1]];
      })
    );
    const warpedGridV = this.latentGridV.map(line =>
      line.map(z => {
        const gx = this.G.forward(z).out;
        return [gx[0], gx[1]];
      })
    );

    const res = GAN_DEFAULTS.heatmapRes;
    const [lo, hi] = GAN_DEFAULTS.domain;
    const heatmap = new Float32Array(res * res);
    for (let gy = 0; gy < res; gy += 1) {
      const y = hi - ((gy + 0.5) / res) * (hi - lo);
      for (let gx = 0; gx < res; gx += 1) {
        const x = lo + ((gx + 0.5) / res) * (hi - lo);
        heatmap[gy * res + gx] = sigmoid(this.D.forward([x, y]).out[0]);
      }
    }

    return {
      step: this.step,
      totalSteps: this.totalSteps,
      target: this.target,
      regime: this.regime,
      realPoints: this.realPoints,
      fakePoints,
      pushVectors,
      tracked,
      latentGridH: this.latentGridH,
      latentGridV: this.latentGridV,
      warpedGridH,
      warpedGridV,
      heatmap,
      heatmapRes: res,
      metrics: this.history[this.history.length - 1],
      history: this.history
    };
  }
}
