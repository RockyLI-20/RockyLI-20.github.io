import {
  BART_MED_DEFAULTS,
  fitBartMedReplication,
  generateBartMedPool,
  trueDirectEffect,
  trueIndirectEffect
} from './bart-med-math.mjs?v=caf2cd47c3e8';
import {math, tex} from './math.mjs?v=caf2cd47c3e8';
import {playRounds, replicationStepMs} from './tutorial-ui.mjs?v=caf2cd47c3e8';

const PALETTE = {
  bart: '#1f6c70',
  bartSoft: 'rgba(31, 108, 112, 0.30)',
  bartFill: 'rgba(31, 108, 112, 0.42)',
  lin: '#b24c38',
  linSoft: 'rgba(178, 76, 56, 0.30)',
  truth: '#53406d',
  ink: '#1d2426',
  muted: '#596162',
  grid: 'rgba(26, 36, 39, 0.08)',
  axis: 'rgba(26, 36, 39, 0.24)'
};

function setupCanvas(canvas, logicalW, logicalH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pxW = Math.round(logicalW * dpr);
  const pxH = Math.round(logicalH * dpr);
  if (canvas.width !== pxW || canvas.height !== pxH) {
    canvas.width = pxW;
    canvas.height = pxH;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, logicalW, logicalH);
  return ctx;
}

// Top-Left & Top-Right: Multi-replication stacked conditional mediation curves
function drawMedCurvePanel(canvas, gridX, truthCurve, reps, shownCount, kind) {
  const W = 380;
  const H = 224;
  const ctx = setupCanvas(canvas, W, H);
  const pad = {left: 42, right: 16, top: 16, bottom: 34};
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const yMin = kind === 'direct' ? -0.5 : -1.0;
  const yMax = kind === 'direct' ? 2.5 : 3.0;
  const xPos = x => pad.left + ((x - BART_MED_DEFAULTS.xMin) / (BART_MED_DEFAULTS.xMax - BART_MED_DEFAULTS.xMin)) * pw;
  const yPos = v => pad.top + ((yMax - Math.max(yMin, Math.min(yMax, v))) / (yMax - yMin)) * ph;

  // Horizontal grid
  ctx.strokeStyle = PALETTE.grid;
  ctx.lineWidth = 1;
  for (let v = Math.ceil(yMin); v <= yMax; v += 1) {
    const y = yPos(v);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
  }

  // Zero line if in range
  if (yMin < 0 && yMax > 0) {
    ctx.strokeStyle = 'rgba(26, 36, 39, 0.16)';
    ctx.beginPath();
    ctx.moveTo(pad.left, yPos(0));
    ctx.lineTo(W - pad.right, yPos(0));
    ctx.stroke();
  }

  const count = Math.min(shownCount, reps.length);

  // 1. Stacked Linear Mediation flat estimates (terracotta)
  for (let r = 0; r < count; r += 1) {
    const isLatest = r === count - 1;
    const val = kind === 'direct' ? reps[r].linear.direct : reps[r].linear.indirect;
    ctx.strokeStyle = isLatest ? PALETTE.lin : PALETTE.linSoft;
    ctx.lineWidth = isLatest ? 1.9 : 1.05;
    ctx.beginPath();
    ctx.moveTo(pad.left, yPos(val));
    ctx.lineTo(W - pad.right, yPos(val));
    ctx.stroke();
  }

  // 2. Stacked BART conditional curves (teal)
  for (let r = 0; r < count; r += 1) {
    const isLatest = r === count - 1;
    const arr = kind === 'direct' ? reps[r].bart.gridDirect : reps[r].bart.gridIndirect;
    ctx.strokeStyle = isLatest ? PALETTE.bart : PALETTE.bartSoft;
    ctx.lineWidth = isLatest ? 2.15 : 1.15;
    ctx.beginPath();
    for (let g = 0; g < gridX.length; g += 1) {
      const px = xPos(gridX[g]);
      const py = yPos(arr[g]);
      if (g === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  // 3. True conditional effect curve (dashed purple on top)
  ctx.save();
  ctx.strokeStyle = PALETTE.truth;
  ctx.lineWidth = 2.0;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  for (let g = 0; g < gridX.length; g += 1) {
    const px = xPos(gridX[g]);
    const py = yPos(truthCurve[g]);
    if (g === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();

  // Axis frame
  ctx.strokeStyle = PALETTE.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + ph);
  ctx.lineTo(W - pad.right, pad.top + ph);
  ctx.stroke();

  // Ticks
  ctx.fillStyle = PALETTE.muted;
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  for (let v = Math.ceil(yMin); v <= yMax; v += 1) {
    ctx.fillText(String(v), pad.left - 6, yPos(v) + 3.5);
  }
  ctx.textAlign = 'center';
  for (const x of [-2, -1, 0, 1, 2]) {
    ctx.fillText(String(x), xPos(x), pad.top + ph + 14);
  }
  ctx.fillText('Covariate x', pad.left + pw / 2, H - 5);
}

// Bottom-Left & Bottom-Right (STATIC): Individual PSE Histograms (Slide p. 53)
function drawIndividualHistPanel(canvas, values, linearVal, kind) {
  const W = 380;
  const H = 198;
  const ctx = setupCanvas(canvas, W, H);
  const pad = {left: 40, right: 16, top: 22, bottom: 34};
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const xMin = kind === 'direct' ? -0.5 : -1.0;
  const xMax = kind === 'direct' ? 2.5 : 3.0;
  const nBins = 20;
  const counts = new Int32Array(nBins);
  const span = xMax - xMin;
  for (let i = 0; i < values.length; i += 1) {
    let b = Math.floor(((values[i] - xMin) / span) * nBins);
    if (b < 0) b = 0;
    else if (b >= nBins) b = nBins - 1;
    counts[b] += 1;
  }

  let maxCnt = 10;
  for (let b = 0; b < nBins; b += 1) {
    if (counts[b] > maxCnt) maxCnt = counts[b];
  }
  const yMax = Math.ceil((maxCnt * 1.18) / 10) * 10;

  const xPos = v => pad.left + ((Math.max(xMin, Math.min(xMax, v)) - xMin) / span) * pw;
  const yPos = c => pad.top + (1 - c / yMax) * ph;

  // Grid
  ctx.strokeStyle = PALETTE.grid;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i += 1) {
    const y = pad.top + (ph * i) / 3;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
  }

  // Histogram bars (teal)
  const binW = pw / nBins;
  ctx.fillStyle = PALETTE.bartFill;
  ctx.strokeStyle = PALETTE.bart;
  ctx.lineWidth = 1;
  for (let b = 0; b < nBins; b += 1) {
    if (counts[b] === 0) continue;
    const x = pad.left + b * binW + 1;
    const y = yPos(counts[b]);
    const h = pad.top + ph - y;
    ctx.fillRect(x, y, Math.max(1, binW - 2), h);
    ctx.strokeRect(x, y, Math.max(1, binW - 2), h);
  }

  // Linear Mediation single constant estimate (vertical terracotta line)
  const lx = xPos(linearVal);
  ctx.strokeStyle = PALETTE.lin;
  ctx.lineWidth = 2.1;
  ctx.beginPath();
  ctx.moveTo(lx, pad.top);
  ctx.lineTo(lx, pad.top + ph);
  ctx.stroke();

  ctx.fillStyle = PALETTE.lin;
  ctx.font = '600 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = lx > pad.left + pw * 0.65 ? 'right' : 'left';
  ctx.fillText(`Linear avg ${linearVal.toFixed(2)}`, lx + (lx > pad.left + pw * 0.65 ? -5 : 5), pad.top + 10);

  // Axis frame
  ctx.strokeStyle = PALETTE.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + ph);
  ctx.lineTo(W - pad.right, pad.top + ph);
  ctx.stroke();

  // Ticks
  ctx.fillStyle = PALETTE.muted;
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  ctx.fillText('0', pad.left - 6, pad.top + ph + 3.5);
  ctx.fillText(String(Math.round(yMax / 2)), pad.left - 6, pad.top + ph / 2 + 3.5);
  ctx.fillText(String(yMax), pad.left - 6, pad.top + 3.5);

  ctx.textAlign = 'center';
  for (let v = Math.ceil(xMin); v <= xMax; v += 1) {
    ctx.fillText(String(v), xPos(v), pad.top + ph + 14);
  }
  ctx.fillText(kind === 'direct' ? 'Individual direct effect' : 'Individual indirect effect', pad.left + pw / 2, H - 5);
}

function initBartMedLab() {
  const details = document.getElementById('bart-med-lab');
  if (!details) return;

  const hetInput = document.getElementById('bmed-het');
  const hetValue = document.getElementById('bmed-het-value');
  const confInput = document.getElementById('bmed-conf');
  const confValue = document.getElementById('bmed-conf-value');
  const repsInput = document.getElementById('bmed-reps');
  const repsValue = document.getElementById('bmed-reps-value');
  const liveBtn = document.getElementById('bmed-live');
  const stepBtn = document.getElementById('bmed-step');
  const resetBtn = document.getElementById('bmed-reset');
  const countEl = document.getElementById('bmed-count');
  const statusEl = document.getElementById('bmed-status');

  const dirCanvas = document.getElementById('bmed-dir-canvas');
  const indCanvas = document.getElementById('bmed-ind-canvas');
  const histDirCanvas = document.getElementById('bmed-hist-dir-canvas');
  const histIndCanvas = document.getElementById('bmed-hist-ind-canvas');

  const dirCap = document.getElementById('bmed-dir-caption');
  const indCap = document.getElementById('bmed-ind-caption');
  const histDirCap = document.getElementById('bmed-hist-dir-caption');
  const histIndCap = document.getElementById('bmed-hist-ind-caption');

  let pool = null;
  let initialized = false;
  let state = {
    heterogeneity: BART_MED_DEFAULTS.heterogeneity,
    confounding: BART_MED_DEFAULTS.confounding,
    replications: BART_MED_DEFAULTS.replications
  };

  let truthDir = null;
  let truthInd = null;
  let allReps = [];
  let shown = 0;
  let stopPlay = null;

  function stopLive() {
    if (stopPlay) {
      stopPlay();
      stopPlay = null;
    }
    liveBtn.textContent = 'Run live';
  }

  function renderTop() {
    drawMedCurvePanel(dirCanvas, pool.gridX, truthDir, allReps, shown, 'direct');
    drawMedCurvePanel(indCanvas, pool.gridX, truthInd, allReps, shown, 'indirect');
    countEl.textContent = `${shown}/${state.replications} replications`;

    if (shown === 0) {
      dirCap.innerHTML = `Dashed truth ${math(tex`\Omega_{\mathrm{DE}}(x)`)} · Click Run live`;
      indCap.innerHTML = `Dashed truth ${math(tex`\Omega_{\mathrm{IE}}(x)`)} · Click Run live`;
      statusEl.innerHTML = state.heterogeneity === 0
        ? `Homogeneous (${math(tex`h=0`)}): Direct and Indirect are constant (${math(tex`1.0`)}).`
        : `Click Run live to stack ${state.replications} paired fits (${math(tex`n_{\mathrm{training}}=300`)}) of Linear vs BART Mediation.`;
      return;
    }

    const slice = allReps.slice(0, shown);
    const avg = fn => slice.reduce((s, r) => s + fn(r), 0) / slice.length;
    const linD = avg(r => r.linearDirectRmse);
    const bartD = avg(r => r.bart.directRmse);
    const linI = avg(r => r.linearIndirectRmse);
    const bartI = avg(r => r.bart.indirectRmse);

    const dCls = bartD < linD ? 'med-bias-ok' : '';
    const iCls = bartI < linI ? 'med-bias-ok' : '';
    dirCap.innerHTML = `Curve RMSE: BART <span class="${dCls}">${bartD.toFixed(2)}</span> vs Linear <strong>${linD.toFixed(2)}</strong>`;
    indCap.innerHTML = `Curve RMSE: BART <span class="${iCls}">${bartI.toFixed(2)}</span> vs Linear <strong>${linI.toFixed(2)}</strong>`;

    if (shown < state.replications) {
      statusEl.textContent = `Replication ${shown}/${state.replications}: Stacking conditional Direct & Indirect effect curves…`;
    } else if (state.heterogeneity === 0) {
      statusEl.innerHTML = `Done (${shown} reps): At ${math(tex`h=0`)}, true pathways are flat and Linear Mediation is well specified.`;
    } else {
      statusEl.innerHTML = `Done (${shown} reps): BART recovers both heterogeneous pathways while Linear Mediation collapses each to a flat average.`;
    }
  }

  function renderStatic() {
    const rep0 = allReps[0];
    drawIndividualHistPanel(histDirCanvas, rep0.bart.indivDirect, rep0.linear.direct, 'direct');
    drawIndividualHistPanel(histIndCanvas, rep0.bart.indivIndirect, rep0.linear.indirect, 'indirect');

    const rangeStats = arr => {
      let lo = Infinity;
      let hi = -Infinity;
      let sum = 0;
      for (let i = 0; i < arr.length; i += 1) {
        if (arr[i] < lo) lo = arr[i];
        if (arr[i] > hi) hi = arr[i];
        sum += arr[i];
      }
      return {mean: sum / arr.length, lo, hi};
    };
    const ds = rangeStats(rep0.bart.indivDirect);
    const is = rangeStats(rep0.bart.indivIndirect);

    histDirCap.innerHTML = `BART range <strong>[${ds.lo.toFixed(2)}, ${ds.hi.toFixed(2)}]</strong> · mean ${ds.mean.toFixed(2)}`;
    histIndCap.innerHTML = `BART range <strong>[${is.lo.toFixed(2)}, ${is.hi.toFixed(2)}]</strong> · mean ${is.mean.toFixed(2)} (${math(tex`\hat\gamma_m=${rep0.bart.gammaHat.toFixed(2)}`)})`;
  }

  function recompute() {
    stopLive();
    hetValue.textContent = state.heterogeneity.toFixed(1);
    confValue.textContent = state.confounding.toFixed(1);
    repsValue.textContent = String(state.replications);

    truthDir = Float64Array.from(pool.gridX, x => trueDirectEffect(x, state.heterogeneity));
    truthInd = Float64Array.from(pool.gridX, x => trueIndirectEffect(x, state.heterogeneity));

    allReps = [];
    for (let r = 0; r < state.replications; r += 1) {
      allReps.push(fitBartMedReplication(pool, r, {
        heterogeneity: state.heterogeneity,
        confounding: state.confounding
      }));
    }
    shown = 0;
    renderTop();
    renderStatic();
  }

  function ensureInit() {
    if (initialized) return;
    initialized = true;
    pool = generateBartMedPool(BART_MED_DEFAULTS.maxReplications, BART_MED_DEFAULTS.n);
    recompute();
  }

  details.addEventListener('toggle', () => {
    if (details.open) ensureInit();
    else stopLive();
  });

  if (details.open) ensureInit();

  liveBtn.addEventListener('click', () => {
    ensureInit();
    if (stopPlay) {
      stopLive();
      return;
    }
    if (shown >= state.replications) {
      shown = 0;
      renderTop();
    }
    liveBtn.textContent = 'Stop';
    stopPlay = playRounds(
      state.replications,
      replicationStepMs(state.replications),
      round => {
        shown = round;
        renderTop();
      },
      () => {
        stopPlay = null;
        liveBtn.textContent = 'Run live';
      },
      shown
    );
  });

  stepBtn.addEventListener('click', () => {
    ensureInit();
    stopLive();
    if (shown >= state.replications) shown = 0;
    shown += 1;
    renderTop();
  });

  resetBtn.addEventListener('click', () => {
    state = {
      heterogeneity: BART_MED_DEFAULTS.heterogeneity,
      confounding: BART_MED_DEFAULTS.confounding,
      replications: BART_MED_DEFAULTS.replications
    };
    hetInput.value = String(state.heterogeneity);
    confInput.value = String(state.confounding);
    repsInput.value = String(state.replications);
    ensureInit();
    recompute();
  });

  hetInput.addEventListener('input', () => {
    state.heterogeneity = Number(hetInput.value);
    ensureInit();
    recompute();
  });

  confInput.addEventListener('input', () => {
    state.confounding = Number(confInput.value);
    ensureInit();
    recompute();
  });

  repsInput.addEventListener('input', () => {
    state.replications = Number(repsInput.value);
    ensureInit();
    recompute();
  });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initBartMedLab);
} else {
  initBartMedLab();
}
