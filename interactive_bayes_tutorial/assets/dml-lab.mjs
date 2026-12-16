import {math, tex} from './math.mjs?v=caf2cd47c3e8';
import {observeResize, playRounds, replicationStepMs} from './tutorial-ui.mjs?v=caf2cd47c3e8';
import {DML_DEFAULTS, generateDmlPool, simulateDmlReplications} from './dml-math.mjs?v=caf2cd47c3e8';

const details = document.getElementById('dml-lab');

if (details) {
  const styles = getComputedStyle(document.documentElement);
  const dmlColor = styles.getPropertyValue('--posterior').trim() || '#245d5b';
  const naiveColor = styles.getPropertyValue('--prior').trim() || '#a34739';
  const truthColor = styles.getPropertyValue('--evidence').trim() || '#5e5379';
  const inkColor = styles.getPropertyValue('--ink').trim() || '#1f2326';
  const mutedColor = styles.getPropertyValue('--muted').trim() || '#5a6065';
  const ruleColor = styles.getPropertyValue('--rule').trim() || '#d8d8c8';
  const labColor = styles.getPropertyValue('--lab').trim() || '#fffefa';

  const confInput = document.getElementById('dml-conf');
  const confOutput = document.getElementById('dml-conf-value');
  const lambdaInput = document.getElementById('dml-lambda');
  const lambdaOutput = document.getElementById('dml-lambda-value');
  const repsInput = document.getElementById('dml-reps');
  const repsOutput = document.getElementById('dml-reps-value');
  const liveBtn = document.getElementById('dml-live');
  const stepBtn = document.getElementById('dml-step');
  const countOutput = document.getElementById('dml-count');
  const statusEl = document.getElementById('dml-status');
  const resetBtn = document.getElementById('dml-reset');

  const naiveHistCanvas = document.getElementById('dml-naive-hist');
  const dmlHistCanvas = document.getElementById('dml-orth-hist');
  const naiveHistCap = document.getElementById('dml-naive-hist-caption');
  const dmlHistCap = document.getElementById('dml-orth-hist-caption');

  const rawScatterCanvas = document.getElementById('dml-raw-scatter');
  const resScatterCanvas = document.getElementById('dml-res-scatter');
  const rawScatterCap = document.getElementById('dml-raw-scatter-caption');
  const resScatterCap = document.getElementById('dml-res-scatter-caption');

  let pool = null;
  let stopPlay = null;
  let state = {
    confounding: DML_DEFAULTS.confounding,
    lambda: DML_DEFAULTS.lambda,
    folds: DML_DEFAULTS.folds,
    replications: DML_DEFAULTS.replications,
    shown: 0,
    sim: null
  };

  function signed(v) {
    const r = Math.abs(v) < 0.005 ? 0 : v;
    return `${r >= 0 ? '+' : '−'}${Math.abs(r).toFixed(2)}`;
  }

  function biasSpan(v) {
    const cls = Math.abs(v) >= 0.12 ? 'med-bias-warn' : 'med-bias-ok';
    return `<span class="${cls}">${signed(v)}</span>`;
  }

  function stopAnimation() {
    if (stopPlay) {
      stopPlay();
      stopPlay = null;
    }
    liveBtn.textContent = 'Run live';
  }

  function ensurePool() {
    if (!pool) pool = generateDmlPool();
  }

  function recomputeSim() {
    ensurePool();
    state.sim = simulateDmlReplications(pool, {
      confounding: state.confounding,
      lambda: state.lambda,
      folds: state.folds,
      replications: state.replications
    });
  }

  function drawHistogram(canvas, key, color) {
    const parent = canvas.parentElement;
    const cssW = Math.max(240, Math.floor(parent.clientWidth));
    const cssH = 200;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 34;
    const padR = 14;
    const padT = 26;
    const padB = 34;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;
    const stripH = 14;
    const histH = plotH - stripH;

    const xMin = 0.65;
    const xMax = 1.65;
    const xToPx = v => padL + ((v - xMin) / (xMax - xMin)) * plotW;

    // Grid & ticks
    const ticks = [0.7, 0.8, 1.0, 1.2, 1.4, 1.6];
    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    for (const t of ticks) {
      const x = xToPx(t);
      ctx.strokeStyle = ruleColor;
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(t.toFixed(1), x, padT + plotH + 6);
    }

    // Baseline
    ctx.strokeStyle = '#b7b7a4';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + histH);
    ctx.lineTo(padL + plotW, padT + histH);
    ctx.stroke();

    // Axis labels
    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('↑ Count', 4, padT - 8);
    ctx.textAlign = 'right';
    ctx.fillText('Estimate θ̂ →', padL + plotW, cssH - 4);

    const visible = state.sim.fits.slice(0, state.shown);
    const nBins = 20;
    const binW = (xMax - xMin) / nBins;
    const bins = new Int32Array(nBins);
    let maxCount = 6;

    for (const f of visible) {
      const val = f[key].theta;
      const b = Math.floor((val - xMin) / binW);
      if (b >= 0 && b < nBins) {
        bins[b] += 1;
        if (bins[b] > maxCount) maxCount = bins[b];
      }
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Histogram bars
    if (visible.length > 0) {
      for (let b = 0; b < nBins; b += 1) {
        if (bins[b] === 0) continue;
        const x0 = xToPx(xMin + b * binW);
        const x1 = xToPx(xMin + (b + 1) * binW);
        const bh = (bins[b] / maxCount) * (histH - 8);
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.28;
        ctx.fillRect(x0 + 1, padT + histH - bh, Math.max(1, x1 - x0 - 2), bh);
        ctx.globalAlpha = 0.72;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.strokeRect(x0 + 1, padT + histH - bh, Math.max(1, x1 - x0 - 2), bh);
      }
      ctx.globalAlpha = 1;

      // Replication dots in strip below baseline
      const stripCy = padT + histH + stripH * 0.52;
      ctx.fillStyle = color;
      for (let i = 0; i < visible.length; i += 1) {
        const vx = xToPx(visible[i][key].theta);
        const jitter = (((i * 29) % 5) - 2) * 1.4;
        ctx.globalAlpha = i === visible.length - 1 ? 0.9 : 0.4;
        ctx.beginPath();
        ctx.arc(vx, stripCy + jitter, 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;

      // Running mean line & diamond
      const mVal = visible.reduce((s, f) => s + f[key].theta, 0) / visible.length;
      const mx = xToPx(mVal);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(mx, padT + 4);
      ctx.lineTo(mx, padT + histH);
      ctx.stroke();

      ctx.fillStyle = color;
      ctx.strokeStyle = labColor;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(mx, padT + 4);
      ctx.lineTo(mx + 5.5, padT + 9.5);
      ctx.lineTo(mx, padT + 15);
      ctx.lineTo(mx - 5.5, padT + 9.5);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    // Purple dashed truth line at theta0 = 1.0
    const tx = xToPx(state.sim.theta0);
    ctx.strokeStyle = truthColor;
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(tx, padT);
    ctx.lineTo(tx, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.restore();

    // Top-right truth / CI summary badge
    ctx.font = '600 11px "Source Sans 3", system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    if (visible.length > 0) {
      const cov = Math.round((visible.filter(f => f[key].covered).length / visible.length) * 100);
      ctx.fillStyle = cov < 70 ? naiveColor : dmlColor;
      ctx.fillText(`95% CI: ${cov}%`, padL + plotW, padT - 7);
    } else {
      ctx.fillStyle = truthColor;
      ctx.fillText(`θ₀ = ${state.sim.theta0.toFixed(1)}`, padL + plotW, padT - 7);
    }
  }

  function drawScatter(canvas, pts, allSlopes, latestSlope, color, xLabel, yLabel) {
    const parent = canvas.parentElement;
    const cssW = Math.max(240, Math.floor(parent.clientWidth));
    const cssH = 196;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 38;
    const padR = 14;
    const padT = 24;
    const padB = 34;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    // Symmetric fixed domain around 0 so raw vs residualized contraction is unmistakable
    const xLim = 4.5;
    const yLim = 7.5;
    const xToPx = v => padL + ((v + xLim) / (2 * xLim)) * plotW;
    const yToPx = v => padT + ((yLim - v) / (2 * yLim)) * plotH;

    // Gridlines
    ctx.font = '10.5px "Source Sans 3", system-ui, sans-serif';
    for (const x of [-4, -2, 0, 2, 4]) {
      const px = xToPx(x);
      ctx.strokeStyle = x === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = x === 0 ? 1 : 0.65;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(String(x), px, padT + plotH + 6);
    }
    for (const y of [-6, -3, 0, 3, 6]) {
      const py = yToPx(y);
      ctx.strokeStyle = y === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = y === 0 ? 1 : 0.65;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(y), padL - 6, py);
    }

    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(yLabel, 4, padT - 7);
    ctx.textAlign = 'right';
    ctx.fillText(xLabel, padL + plotW, cssH - 4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Scatter points from current replication
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.30;
    for (let i = 0; i < pts.length; i += 1) {
      ctx.beginPath();
      ctx.arc(xToPx(pts[i].d), yToPx(pts[i].y), 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Stacked fitted slope lines from all completed replications 1..r
    if (allSlopes.length > 0) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2;
      ctx.globalAlpha = 0.24;
      for (let i = 0; i < allSlopes.length; i += 1) {
        const sl = allSlopes[i];
        ctx.beginPath();
        ctx.moveTo(xToPx(-xLim), yToPx(-xLim * sl));
        ctx.lineTo(xToPx(xLim), yToPx(xLim * sl));
        ctx.stroke();
      }
      ctx.globalAlpha = 1;

      // Latest replication's bold slope line
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(xToPx(-xLim), yToPx(-xLim * latestSlope));
      ctx.lineTo(xToPx(xLim), yToPx(xLim * latestSlope));
      ctx.stroke();
    }

    // True slope line theta0 = 1.0 (purple dashed on top)
    ctx.strokeStyle = truthColor;
    ctx.lineWidth = 2.0;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    ctx.moveTo(xToPx(-xLim), yToPx(-xLim * state.sim.theta0));
    ctx.lineTo(xToPx(xLim), yToPx(xLim * state.sim.theta0));
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.restore();
  }

  function renderAll() {
    if (!state.sim) recomputeSim();

    confOutput.value = state.confounding.toFixed(1);
    lambdaOutput.value = String(state.lambda);
    repsOutput.value = String(state.replications);
    countOutput.value = `${state.shown}/${state.replications} replications`;

    drawHistogram(naiveHistCanvas, 'naive', naiveColor);
    drawHistogram(dmlHistCanvas, 'dml', dmlColor);

    const visible = state.sim.fits.slice(0, state.shown);
    const activeIdx = state.shown > 0 ? state.shown - 1 : 0;
    const latest = state.sim.fits[activeIdx];
    const naiveSlopes = visible.map(f => f.naive.theta);
    const dmlSlopes = visible.map(f => f.dml.theta);

    drawScatter(rawScatterCanvas, latest.rawPts, naiveSlopes, latest.naive.theta, naiveColor, 'Treatment D →', '↑ Outcome Y');
    drawScatter(resScatterCanvas, latest.resPts, dmlSlopes, latest.dml.theta, dmlColor, 'Residual D̃ →', '↑ Residual Ỹ');

    if (!visible.length) {
      rawScatterCap.innerHTML = `Sample 1 shown · true slope ${math(tex`\theta_0=1.00`)}.`;
      resScatterCap.innerHTML = `Sample 1 shown · true slope ${math(tex`\theta_0=1.00`)}.`;
    } else {
      rawScatterCap.innerHTML = `${visible.length} fitted line${visible.length > 1 ? 's' : ''} stacked · latest ${math(tex`\hat\theta=${latest.naive.theta.toFixed(2)}`)}`;
      resScatterCap.innerHTML = `${visible.length} fitted line${visible.length > 1 ? 's' : ''} stacked · latest ${math(tex`\hat\theta=${latest.dml.theta.toFixed(2)}`)}`;
    }
    if (!visible.length) {
      naiveHistCap.innerHTML = `Click <strong>Run live</strong> or <strong>Step once</strong>.`;
      dmlHistCap.innerHTML = `Click <strong>Run live</strong> or <strong>Step once</strong>.`;
      statusEl.innerHTML = `Ready (${math(tex`n=${state.sim.n}`)}, ${math(tex`\theta_0=1.0`)}).`;
      return;
    }

    const nMean = visible.reduce((s, f) => s + f.naive.theta, 0) / visible.length;
    const dMean = visible.reduce((s, f) => s + f.dml.theta, 0) / visible.length;
    const nCov = Math.round((visible.filter(f => f.naive.covered).length / visible.length) * 100);
    const dCov = Math.round((visible.filter(f => f.dml.covered).length / visible.length) * 100);
    const nBias = nMean - state.sim.theta0;
    const dBias = dMean - state.sim.theta0;

    naiveHistCap.innerHTML = `Mean <strong>${nMean.toFixed(2)}</strong> (${biasSpan(nBias)}) · 95% CI <strong>${nCov}%</strong>`;
    dmlHistCap.innerHTML = `Mean <strong>${dMean.toFixed(2)}</strong> (${biasSpan(dBias)}) · 95% CI <strong>${dCov}%</strong>`;

    if (state.confounding <= 1e-6) {
      statusEl.innerHTML = `${math(tex`c=0`)}: no confounding, both unbiased.`;
    } else {
      statusEl.innerHTML = `Naive bias ${biasSpan(nBias)} vs DML ${biasSpan(dBias)}.`;
    }
  }

  function onParamChange() {
    stopAnimation();
    state.confounding = Number(confInput.value);
    state.lambda = Number(lambdaInput.value);
    state.replications = Number(repsInput.value);
    recomputeSim();
    state.shown = Math.min(state.shown, state.replications);
    renderAll();
  }

  confInput.addEventListener('input', onParamChange);
  lambdaInput.addEventListener('input', onParamChange);
  repsInput.addEventListener('input', onParamChange);

  liveBtn.addEventListener('click', () => {
    if (stopPlay) {
      stopAnimation();
      return;
    }
    if (!state.sim) recomputeSim();
    if (state.shown >= state.replications) {
      state.shown = 0;
      renderAll();
    }
    liveBtn.textContent = 'Stop';
    stopPlay = playRounds(
      state.replications,
      replicationStepMs(state.replications),
      round => {
        state.shown = round;
        renderAll();
      },
      () => {
        stopPlay = null;
        liveBtn.textContent = 'Run live';
      },
      state.shown
    );
  });

  stepBtn.addEventListener('click', () => {
    stopAnimation();
    if (!state.sim) recomputeSim();
    if (state.shown >= state.replications) state.shown = 0;
    state.shown = Math.min(state.replications, state.shown + 1);
    renderAll();
  });

  resetBtn.addEventListener('click', () => {
    stopAnimation();
    state.confounding = DML_DEFAULTS.confounding;
    state.lambda = DML_DEFAULTS.lambda;
    state.folds = DML_DEFAULTS.folds;
    state.replications = DML_DEFAULTS.replications;
    state.shown = 0;
    confInput.value = String(DML_DEFAULTS.confounding);
    lambdaInput.value = String(DML_DEFAULTS.lambda);
    repsInput.value = String(DML_DEFAULTS.replications);
    recomputeSim();
    renderAll();
  });

  details.addEventListener('toggle', () => {
    if (details.open) {
      if (!state.sim) recomputeSim();
      requestAnimationFrame(renderAll);
    } else {
      stopAnimation();
    }
  });

  observeResize(
    [naiveHistCanvas.parentElement, dmlHistCanvas.parentElement, rawScatterCanvas.parentElement, resScatterCanvas.parentElement],
    () => {
      if (details.open) renderAll();
    }
  );
}
