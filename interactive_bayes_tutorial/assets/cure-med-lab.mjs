import {
  CURE_DEFAULTS,
  fitCureReplication,
  generateCurePool,
  normalizeCureParams,
  survivalAt,
  trueCureSummary
} from './cure-med-math.mjs?v=394abbcf88fe';
import {math, tex} from './math.mjs?v=394abbcf88fe';
import {playRounds, replicationStepMs} from './tutorial-ui.mjs?v=394abbcf88fe';

const PALETTE = {
  treated: '#1f6c70',
  treatedSoft: 'rgba(31, 108, 112, 0.28)',
  control: '#b24c38',
  controlSoft: 'rgba(178, 76, 56, 0.28)',
  truthDark: '#1d2426',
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

// Top-Left & Top-Right: Multi-replication stacked survival curves (Standard Cox PH vs Mixture Cure)
function drawSurvivalStackPanel(canvas, truth, reps, shownCount, modelKey) {
  const W = 380;
  const H = 228;
  const ctx = setupCanvas(canvas, W, H);
  const pad = {left: 40, right: 16, top: 16, bottom: 34};
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const tMax = CURE_DEFAULTS.tMax;
  const xPos = t => pad.left + (t / tMax) * pw;
  const yPos = s => pad.top + (1 - Math.max(0, Math.min(1, s))) * ph;

  // Grid lines
  ctx.strokeStyle = PALETTE.grid;
  ctx.lineWidth = 1;
  for (const sv of [0, 0.25, 0.5, 0.75, 1]) {
    const y = yPos(sv);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
  }

  // Faint cure plateau guides on right edge if pi > 0
  for (const [pi, col] of [[truth.pi1, PALETTE.treated], [truth.pi0, PALETTE.control]]) {
    if (pi > 0.01) {
      ctx.save();
      ctx.strokeStyle = col;
      ctx.globalAlpha = 0.22;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(pad.left, yPos(pi));
      ctx.lineTo(W - pad.right, yPos(pi));
      ctx.stroke();
      ctx.restore();
    }
  }

  // Stacked fitted curves from completed replications
  const count = Math.min(shownCount, reps.length);
  for (let r = 0; r < count; r += 1) {
    const fit = reps[r][modelKey];
    const isLatest = r === count - 1;
    for (const [arr, colSoft, colSolid] of [
      [fit.s0, PALETTE.controlSoft, PALETTE.control],
      [fit.s1, PALETTE.treatedSoft, PALETTE.treated]
    ]) {
      ctx.strokeStyle = isLatest ? colSolid : colSoft;
      ctx.lineWidth = isLatest ? 2.1 : 1.15;
      ctx.beginPath();
      for (let i = 0; i < truth.tGrid.length; i += 1) {
        const px = xPos(truth.tGrid[i]);
        const py = yPos(arr[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
  }

  // True survival curves (bold dashed, always on top for crisp visual reference)
  for (const [arr, col] of [[truth.s0, PALETTE.control], [truth.s1, PALETTE.treated]]) {
    ctx.save();
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.0;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    for (let i = 0; i < truth.tGrid.length; i += 1) {
      const px = xPos(truth.tGrid[i]);
      const py = yPos(arr[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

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
  for (const sv of [0, 0.5, 1]) {
    ctx.fillText(sv.toFixed(1), pad.left - 6, yPos(sv) + 3.5);
  }
  ctx.textAlign = 'center';
  for (let t = 0; t <= tMax; t += 2) {
    ctx.fillText(String(t), xPos(t), pad.top + ph + 14);
  }
  ctx.fillText('Follow-up time t', pad.left + pw / 2, H - 5);
}

// Bottom-Left (STATIC): Incidence (Cure Fraction pi) vs Latency (Uncured Survival S_u(t))
function drawComponentsPanel(canvas, truth, params) {
  const W = 380;
  const H = 204;
  const ctx = setupCanvas(canvas, W, H);

  // Left sub-panel: Incidence bars (x = 34..134)
  const bBox = {x: 34, y: 24, w: 96, h: 142};
  const byPos = v => bBox.y + (1 - v) * bBox.h;

  ctx.strokeStyle = PALETTE.grid;
  ctx.lineWidth = 1;
  for (const v of [0, 0.5, 1]) {
    const y = byPos(v);
    ctx.beginPath();
    ctx.moveTo(bBox.x, y);
    ctx.lineTo(bBox.x + bBox.w, y);
    ctx.stroke();
  }

  const bars = [
    {label: 'X=0', val: truth.pi0, color: PALETTE.control},
    {label: 'X=1', val: truth.pi1, color: PALETTE.treated}
  ];
  const barW = 28;
  bars.forEach((b, idx) => {
    const cx = bBox.x + (idx === 0 ? 28 : 70);
    const y = byPos(b.val);
    const bh = bBox.y + bBox.h - y;
    ctx.fillStyle = b.color;
    ctx.beginPath();
    ctx.roundRect(cx - barW / 2, y, barW, Math.max(2, bh), [4, 4, 0, 0]);
    ctx.fill();

    ctx.fillStyle = PALETTE.ink;
    ctx.font = '700 10.5px "Source Sans 3", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`${Math.round(b.val * 100)}%`, cx, Math.max(bBox.y + 10, y - 5));

    ctx.fillStyle = PALETTE.muted;
    ctx.font = '500 10px "Source Sans 3", sans-serif';
    ctx.fillText(b.label, cx, bBox.y + bBox.h + 14);
  });

  ctx.strokeStyle = PALETTE.axis;
  ctx.beginPath();
  ctx.moveTo(bBox.x, bBox.y);
  ctx.lineTo(bBox.x, bBox.y + bBox.h);
  ctx.lineTo(bBox.x + bBox.w, bBox.y + bBox.h);
  ctx.stroke();

  ctx.fillStyle = PALETTE.muted;
  ctx.font = '400 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  for (const v of [0, 0.5, 1]) {
    ctx.fillText(`${Math.round(v * 100)}%`, bBox.x - 4, byPos(v) + 3);
  }
  ctx.fillStyle = PALETTE.ink;
  ctx.font = '600 10.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Incidence: Cure π', bBox.x + bBox.w / 2, 13);

  // Subtle vertical divider
  ctx.strokeStyle = 'rgba(26, 36, 39, 0.12)';
  ctx.beginPath();
  ctx.moveTo(148, 16);
  ctx.lineTo(148, H - 18);
  ctx.stroke();

  // Right sub-panel: Latency S_u(t) among uncured (G = 0) (x = 178..366)
  const sBox = {x: 178, y: 24, w: 186, h: 142};
  const sxPos = t => sBox.x + (t / CURE_DEFAULTS.tMax) * sBox.w;
  const syPos = s => sBox.y + (1 - s) * sBox.h;

  ctx.strokeStyle = PALETTE.grid;
  ctx.lineWidth = 1;
  for (const v of [0, 0.5, 1]) {
    const y = syPos(v);
    ctx.beginPath();
    ctx.moveTo(sBox.x, y);
    ctx.lineTo(sBox.x + sBox.w, y);
    ctx.stroke();
  }

  for (const [arr, col] of [[truth.su0, PALETTE.control], [truth.su1, PALETTE.treated]]) {
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    for (let i = 0; i < truth.tGrid.length; i += 1) {
      const px = sxPos(truth.tGrid[i]);
      const py = syPos(arr[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  ctx.strokeStyle = PALETTE.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(sBox.x, sBox.y);
  ctx.lineTo(sBox.x, sBox.y + sBox.h);
  ctx.lineTo(sBox.x + sBox.w, sBox.y + sBox.h);
  ctx.stroke();

  ctx.fillStyle = PALETTE.muted;
  ctx.font = '400 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  for (const v of [0, 0.5, 1]) {
    ctx.fillText(v.toFixed(1), sBox.x - 5, syPos(v) + 3);
  }
  ctx.textAlign = 'center';
  for (let t = 0; t <= 10; t += 2) {
    ctx.fillText(String(t), sxPos(t), sBox.y + sBox.h + 14);
  }
  ctx.fillText('Time t (uncured G = 0)', sBox.x + sBox.w / 2, H - 5);

  ctx.fillStyle = PALETTE.ink;
  ctx.font = '600 10.5px "Source Sans 3", sans-serif';
  const hr = Math.exp(params.beta);
  ctx.fillText(`Latency: Uncured S(t) · HR = ${hr.toFixed(2)}`, sBox.x + sBox.w / 2, 13);
}

// Bottom-Right (STATIC): Log-Minus-Log PH Diagnostic ln(-ln S(t)) vs ln(t)
// Under Standard Cox PH (pi = 0), lines are strictly straight & parallel.
// Under Mixture Cure (pi > 0), curves bend flat toward ln(-ln pi), proving PH fails.
function drawPhDiagnosticPanel(canvas, truth, rep0) {
  const W = 380;
  const H = 204;
  const ctx = setupCanvas(canvas, W, H);
  const pad = {left: 44, right: 16, top: 20, bottom: 34};
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const tLo = 0.4;
  const tHi = CURE_DEFAULTS.tMax;
  const lnLo = Math.log(tLo);
  const lnHi = Math.log(tHi);
  const yMin = -3.0;
  const yMax = 2.0;

  const xPos = t => pad.left + ((Math.log(t) - lnLo) / (lnHi - lnLo)) * pw;
  const yPos = v => pad.top + ((yMax - Math.max(yMin, Math.min(yMax, v))) / (yMax - yMin)) * ph;

  // Grid
  ctx.strokeStyle = PALETTE.grid;
  ctx.lineWidth = 1;
  for (const yv of [-3, -2, -1, 0, 1, 2]) {
    const y = yPos(yv);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
  }

  const nPts = 64;
  const ts = [];
  for (let i = 0; i < nPts; i += 1) {
    ts.push(Math.exp(lnLo + ((lnHi - lnLo) * i) / (nPts - 1)));
  }

  const lml = s => Math.log(Math.max(1e-6, -Math.log(Math.max(1e-6, Math.min(1 - 1e-6, s)))));

  // Dashed straight Cox PH fits (from Rep 0) — strictly straight parallel lines!
  for (const [arm, col] of [[rep0.cox.arm0, PALETTE.control], [rep0.cox.arm1, PALETTE.treated]]) {
    ctx.save();
    ctx.strokeStyle = col;
    ctx.globalAlpha = 0.50;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let i = 0; i < ts.length; i += 1) {
      const yv = Math.log(arm.lambda) + Math.log(ts[i]);
      const px = xPos(ts[i]);
      const py = yPos(yv);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Solid true mixture cure log-minus-log curves
  for (const [pi, lam, col] of [
    [truth.pi0, truth.lambda0, PALETTE.control],
    [truth.pi1, truth.lambda1, PALETTE.treated]
  ]) {
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    for (let i = 0; i < ts.length; i += 1) {
      const s = survivalAt(ts[i], pi, lam);
      const px = xPos(ts[i]);
      const py = yPos(lml(s));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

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
  for (const yv of [-3, -1, 1]) {
    ctx.fillText(String(yv), pad.left - 6, yPos(yv) + 3.5);
  }
  ctx.textAlign = 'center';
  for (const t of [0.5, 1, 2, 5, 10]) {
    ctx.fillText(String(t), xPos(t), pad.top + ph + 14);
  }
  ctx.fillText('Time t (log scale)', pad.left + pw / 2, H - 5);

  ctx.font = '600 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'left';
  ctx.fillStyle = PALETTE.muted;
  ctx.fillText('Solid: true mixture · Dashed: Cox PH (parallel)', pad.left + 6, pad.top + 10);
}

function initCureComparisonLab() {
  const root = document.getElementById('cure-mediation');
  if (!root) return;

  const pi0Input = document.getElementById('cure-pi0');
  const pi0Value = document.getElementById('cure-pi0-value');
  const dPiInput = document.getElementById('cure-dpi');
  const dPiValue = document.getElementById('cure-dpi-value');
  const betaInput = document.getElementById('cure-beta');
  const betaValue = document.getElementById('cure-beta-value');
  const repsInput = document.getElementById('cure-reps');
  const repsValue = document.getElementById('cure-reps-value');
  const liveBtn = document.getElementById('cure-live');
  const stepBtn = document.getElementById('cure-step');
  const resetBtn = document.getElementById('cure-reset');
  const countEl = document.getElementById('cure-count');
  const statusEl = document.getElementById('cure-status');

  const coxCanvas = document.getElementById('cure-cox-canvas');
  const mixCanvas = document.getElementById('cure-mix-canvas');
  const compCanvas = document.getElementById('cure-comp-canvas');
  const phCanvas = document.getElementById('cure-ph-canvas');

  const coxCap = document.getElementById('cure-cox-caption');
  const mixCap = document.getElementById('cure-mix-caption');
  const compCap = document.getElementById('cure-comp-caption');
  const phCap = document.getElementById('cure-ph-caption');

  const pool = generateCurePool(CURE_DEFAULTS.maxReplications, CURE_DEFAULTS.nPerArm);

  let state = {
    pi0: CURE_DEFAULTS.pi0,
    deltaPi: CURE_DEFAULTS.deltaPi,
    beta: CURE_DEFAULTS.beta,
    replications: CURE_DEFAULTS.replications
  };

  let truth = null;
  let params = null;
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
    drawSurvivalStackPanel(coxCanvas, truth, allReps, shown, 'cox');
    drawSurvivalStackPanel(mixCanvas, truth, allReps, shown, 'cure');
    countEl.textContent = `${shown}/${state.replications} replications`;

    if (shown === 0) {
      coxCap.innerHTML = `Dashed truth: ${math(tex`S(10\mid 1)=${truth.tail1.toFixed(2)}`)} · Click Run live`;
      mixCap.innerHTML = `Dashed truth: ${math(tex`\pi_0=${Math.round(truth.pi0 * 100)}\%,\ \pi_1=${Math.round(truth.pi1 * 100)}\%`)}`;
      statusEl.innerHTML = truth.pi0 === 0 && truth.pi1 === 0
        ? `Boundary (${math(tex`\pi_0=\pi_1=0`)}): No cure fraction — Standard Cox PH is exact.`
        : `Click Run live to stack ${state.replications} paired fits (${math(tex`n_{\mathrm{training}}=300`)}) of Cox PH vs Mixture Cure.`;
      return;
    }

    const slice = allReps.slice(0, shown);
    const avg = fn => slice.reduce((s, r) => s + fn(r), 0) / slice.length;
    const coxRmse = avg(r => r.cox.rmse);
    const cureRmse = avg(r => r.cure.rmse);
    const coxTail1 = avg(r => r.cox.tail1);
    const cureTail1 = avg(r => r.cure.tail1);

    const coxWarn = Math.abs(coxTail1 - truth.tail1) > 0.05 ? 'med-bias-warn' : 'med-bias-ok';
    coxCap.innerHTML = `Curve RMSE <strong>${coxRmse.toFixed(3)}</strong> · ${math(tex`\hat S(10\mid 1)`)} <span class="${coxWarn}">${coxTail1.toFixed(2)}</span> (true ${truth.tail1.toFixed(2)})`;
    mixCap.innerHTML = `Curve RMSE <span class="med-bias-ok">${cureRmse.toFixed(3)}</span> · ${math(tex`\hat S(10\mid 1)`)} <span class="med-bias-ok">${cureTail1.toFixed(2)}</span> (true ${truth.tail1.toFixed(2)})`;

    if (shown < state.replications) {
      statusEl.textContent = `Replication ${shown}/${state.replications}: Comparing Standard Cox PH vs Mixture Cox PH Cure…`;
    } else if (truth.pi0 === 0 && truth.pi1 === 0) {
      statusEl.innerHTML = `Done (${shown} reps): At ${math(tex`\pi=0`)}, Standard Cox PH (${coxRmse.toFixed(3)}) and Mixture Cure (${cureRmse.toFixed(3)}) coincide.`;
    } else {
      statusEl.innerHTML = `Done (${shown} reps): Mixture Cure cuts curve RMSE from ${coxRmse.toFixed(3)} to ${cureRmse.toFixed(3)} and recovers the plateau.`;
    }
  }

  function renderStatic() {
    drawComponentsPanel(compCanvas, truth, params);
    drawPhDiagnosticPanel(phCanvas, truth, allReps[0]);

    const hr = Math.exp(params.beta);
    compCap.innerHTML = `Cure ${math(tex`\pi_0=${Math.round(truth.pi0 * 100)}\%\to\pi_1=${Math.round(truth.pi1 * 100)}\%`)} · Uncured ${math(tex`\mathrm{HR}=${hr.toFixed(2)}`)} · ${math(tex`\Delta\mathrm{RMST}=${truth.deltaRmst.toFixed(2)}`)}`;
    phCap.innerHTML = truth.pi0 === 0 && truth.pi1 === 0
      ? `Both curves are straight parallel lines — PH holds exactly.`
      : `Cure plateaus bend ${math(tex`\ln(-\ln S(t))`)} flat — violating proportional hazards.`;
  }

  function recompute(keepProgress = false) {
    stopLive();
    params = normalizeCureParams(state);
    truth = trueCureSummary(params);
    pi0Value.textContent = `${Math.round(params.pi0 * 100)}%`;
    dPiValue.textContent = `+${Math.round(params.deltaPi * 100)}%`;
    betaValue.textContent = params.beta.toFixed(1);
    repsValue.textContent = String(state.replications);

    allReps = [];
    for (let r = 0; r < state.replications; r += 1) {
      allReps.push(fitCureReplication(pool, r, params));
    }
    shown = keepProgress ? Math.min(shown, state.replications) : 0;
    renderTop();
    renderStatic();
  }

  liveBtn.addEventListener('click', () => {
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
    stopLive();
    if (shown >= state.replications) shown = 0;
    shown += 1;
    renderTop();
  });

  resetBtn.addEventListener('click', () => {
    state = {
      pi0: CURE_DEFAULTS.pi0,
      deltaPi: CURE_DEFAULTS.deltaPi,
      beta: CURE_DEFAULTS.beta,
      replications: CURE_DEFAULTS.replications
    };
    pi0Input.value = String(Math.round(state.pi0 * 100));
    dPiInput.value = String(Math.round(state.deltaPi * 100));
    betaInput.value = String(state.beta);
    repsInput.value = String(state.replications);
    recompute(false);
  });

  pi0Input.addEventListener('input', () => {
    state.pi0 = Number(pi0Input.value) / 100;
    recompute(false);
  });

  dPiInput.addEventListener('input', () => {
    state.deltaPi = Number(dPiInput.value) / 100;
    recompute(false);
  });

  betaInput.addEventListener('input', () => {
    state.beta = Number(betaInput.value);
    recompute(false);
  });

  repsInput.addEventListener('input', () => {
    state.replications = Number(repsInput.value);
    recompute(false);
  });

  recompute(false);
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initCureComparisonLab);
} else {
  initCureComparisonLab();
}
