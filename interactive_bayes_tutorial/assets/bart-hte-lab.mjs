import {math, tex} from './math.mjs?v=caf2cd47c3e8';
import {observeResize, playRounds, replicationStepMs} from './tutorial-ui.mjs?v=caf2cd47c3e8';
import {HTE_DEFAULTS, fitHteReplication, generateHtePool} from './bart-hte-math.mjs?v=caf2cd47c3e8';

const section = document.getElementById('bart-hte');

if (section) {
  const styles = getComputedStyle(document.documentElement);
  const bartColor = styles.getPropertyValue('--posterior').trim() || '#245d5b';
  const ateColor = styles.getPropertyValue('--prior').trim() || '#a34739';
  const truthColor = styles.getPropertyValue('--evidence').trim() || '#5e5379';
  const mutedColor = styles.getPropertyValue('--muted').trim() || '#5a6065';
  const ruleColor = styles.getPropertyValue('--rule').trim() || '#d8d8c8';
  const labColor = styles.getPropertyValue('--lab').trim() || '#fffefa';

  const hetInput = document.getElementById('hte-het');
  const hetOutput = document.getElementById('hte-het-value');
  const hetHelp = document.getElementById('hte-het-help');
  const confInput = document.getElementById('hte-conf');
  const confOutput = document.getElementById('hte-conf-value');
  const repsInput = document.getElementById('hte-reps');
  const repsOutput = document.getElementById('hte-reps-value');
  const liveBtn = document.getElementById('hte-live');
  const stepBtn = document.getElementById('hte-step');
  const countOutput = document.getElementById('hte-count');
  const statusEl = document.getElementById('hte-status');
  const resetBtn = document.getElementById('hte-reset');

  const ateCurveCanvas = document.getElementById('hte-ate-curve-canvas');
  const bartCurveCanvas = document.getElementById('hte-cate-canvas');
  const ateCurveCaption = document.getElementById('hte-ate-curve-caption');
  const bartCurveCaption = document.getElementById('hte-cate-caption');

  const ateCatCanvas = document.getElementById('hte-ate-cat-canvas');
  const bartCatCanvas = document.getElementById('hte-caterpillar-canvas');
  const ateCatCaption = document.getElementById('hte-ate-cat-caption');
  const bartCatCaption = document.getElementById('hte-caterpillar-caption');

  const pool = generateHtePool();
  const cacheByParam = new Map();

  let state = {
    heterogeneity: HTE_DEFAULTS.heterogeneity,
    confounding: HTE_DEFAULTS.confounding,
    replications: HTE_DEFAULTS.replications,
    shown: 0,
    activePatientIdx: null
  };
  let stopPlay = null;
  let catGeom = {padT: 20, plotH: 174};

  function stopAnimation() {
    if (stopPlay) {
      stopPlay();
      stopPlay = null;
    }
    liveBtn.textContent = 'Run live';
  }

  function paramKey() {
    return `${state.heterogeneity.toFixed(1)}:${state.confounding.toFixed(1)}`;
  }

  function ensureReps(count) {
    const key = paramKey();
    if (!cacheByParam.has(key)) cacheByParam.set(key, []);
    const arr = cacheByParam.get(key);
    const need = Math.max(1, Math.min(pool.maxReplications, count));
    while (arr.length < need) {
      arr.push(
        fitHteReplication(pool, arr.length, {
          heterogeneity: state.heterogeneity,
          confounding: state.confounding
        })
      );
    }
    return arr;
  }

  function drawEffectCurve(canvas, mode, reps) {
    const parent = canvas.parentElement;
    const cssW = Math.max(240, Math.floor(parent.clientWidth));
    const cssH = 228;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 40;
    const padR = 14;
    const padT = 20;
    const padB = 34;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    const base = reps[0];
    const {grid, gridTruth, patients} = base;
    const xMin = pool.xMin;
    const xMax = pool.xMax;
    const yMin = -1.5;
    const yMax = 3.5;

    const xToPx = x => padL + ((x - xMin) / (xMax - xMin)) * plotW;
    const yToPx = y => padT + ((yMax - y) / (yMax - yMin)) * plotH;

    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    for (const y of [-1, 0, 1, 2, 3]) {
      const py = yToPx(y);
      ctx.strokeStyle = y === 0 ? '#a8a894' : ruleColor;
      ctx.lineWidth = y === 0 ? 1.15 : 0.7;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(y.toFixed(0), padL - 7, py);
    }
    for (const x of [-2, -1, 0, 1, 2]) {
      const px = xToPx(x);
      ctx.strokeStyle = x === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = x === 0 ? 1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(String(x), px, padT + plotH + 6);
    }

    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('↑ τ(x)', 4, padT - 5);
    ctx.textAlign = 'right';
    ctx.fillText('Covariate x →', padL + plotW, cssH - 4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Stacked fitted replication curves 1..shown (crisp, clearly visible; no band clutter)
    if (state.shown > 0) {
      const color = mode === 'ate' ? ateColor : bartColor;
      for (let r = 0; r < state.shown; r += 1) {
        const rep = reps[r];
        const isLast = r === state.shown - 1;
        ctx.strokeStyle = color;
        ctx.lineWidth = isLast ? 2.2 : 1.25;
        ctx.globalAlpha = isLast ? 0.92 : 0.30;
        ctx.beginPath();
        if (mode === 'ate') {
          const py = yToPx(rep.ateHat);
          ctx.moveTo(padL, py);
          ctx.lineTo(padL + plotW, py);
        } else {
          for (let i = 0; i < grid.length; i += 1) {
            const px = xToPx(grid[i]);
            const py = yToPx(rep.gridMean[i]);
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // True CATE(x) (purple dashed on top)
    ctx.strokeStyle = truthColor;
    ctx.lineWidth = 2.1;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    for (let i = 0; i < grid.length; i += 1) {
      const px = xToPx(grid[i]);
      const py = yToPx(gridTruth[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Synced vertical marker when hovering/clicking a patient in static bottom Caterpillar plots
    if (state.activePatientIdx !== null) {
      const pat = patients[state.activePatientIdx];
      const px = xToPx(pat.x);
      const py = yToPx(mode === 'ate' ? base.ateHat : pat.mean);
      ctx.strokeStyle = truthColor;
      ctx.lineWidth = 1.3;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = truthColor;
      ctx.strokeStyle = labColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    ctx.restore();
  }

  function drawCaterpillar(canvas, mode, base) {
    const parent = canvas.parentElement;
    const cssW = Math.max(240, Math.floor(parent.clientWidth));
    const cssH = 228;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 36;
    const padR = 14;
    const padT = 20;
    const padB = 34;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;
    catGeom = {padT, plotH};

    const {patients, ateHat, ateLo, ateHi} = base;
    const nPat = patients.length;
    const xMin = -1.5;
    const xMax = 3.5;
    const xToPx = v => padL + ((v - xMin) / (xMax - xMin)) * plotW;
    const idxToPy = idx => padT + plotH - ((idx + 0.5) / nPat) * plotH;

    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    for (const x of [-1, 0, 1, 2, 3]) {
      const px = xToPx(x);
      ctx.strokeStyle = x === 0 ? '#a8a894' : ruleColor;
      ctx.lineWidth = x === 0 ? 1.15 : 0.7;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(x.toFixed(0), px, padT + plotH + 6);
    }

    for (const rank of [10, 25, 40]) {
      const py = idxToPy(rank - 1);
      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(rank), padL - 7, py);
    }

    ctx.strokeStyle = '#b7b7a4';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('↑ Rank', 4, padT - 5);
    ctx.textAlign = 'right';
    ctx.fillText('Individual τ̂(xᵢ) →', padL + plotW, cssH - 4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    const color = mode === 'ate' ? ateColor : bartColor;

    for (let i = 0; i < nPat; i += 1) {
      const pat = patients[i];
      const py = idxToPy(i);
      const isAct = state.activePatientIdx === i;
      const lo = mode === 'ate' ? ateLo : pat.lo;
      const hi = mode === 'ate' ? ateHi : pat.hi;
      ctx.strokeStyle = isAct ? truthColor : mode === 'ate' ? '#c89b93' : '#96a9a7';
      ctx.lineWidth = isAct ? 2.4 : 1.25;
      ctx.globalAlpha = isAct ? 1 : 0.65;
      ctx.beginPath();
      ctx.moveTo(xToPx(lo), py);
      ctx.lineTo(xToPx(hi), py);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    if (mode === 'bart') {
      const xAte = xToPx(ateHat);
      ctx.strokeStyle = ateColor;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(xAte, padT);
      ctx.lineTo(xAte, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    for (let i = 0; i < nPat; i += 1) {
      const pat = patients[i];
      const py = idxToPy(i);
      const isAct = state.activePatientIdx === i;
      const val = mode === 'ate' ? ateHat : pat.mean;
      ctx.fillStyle = isAct ? truthColor : color;
      ctx.beginPath();
      ctx.arc(xToPx(val), py, isAct ? 3.8 : 2.0, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  let staticRenderedFor = '';

  function renderAll(forceStatic = false) {
    const reps = ensureReps(Math.max(1, state.shown));
    const base = reps[0];

    hetOutput.value = state.heterogeneity.toFixed(1);
    confOutput.value = state.confounding.toFixed(1);
    repsOutput.value = String(state.replications);
    countOutput.value = `${state.shown}/${state.replications} replications`;

    if (state.heterogeneity <= 1e-6) {
      hetHelp.innerHTML = `${math(tex`h=0`)} · homogeneous (${math(tex`\tau(x)\equiv 1.0`)}).`;
    } else {
      const lo = (1.0 - state.heterogeneity).toFixed(1);
      const hi = (1.0 + state.heterogeneity).toFixed(1);
      hetHelp.innerHTML = `${math(tex`\tau(x)\in[${lo},\,+${hi}]`)}, ATE ${math(tex`\bar\tau=1.0`)}.`;
    }

    // Top pair updates dynamically with replications
    drawEffectCurve(ateCurveCanvas, 'ate', reps);
    drawEffectCurve(bartCurveCanvas, 'bart', reps);

    // Bottom Caterpillar pair stays static (based on Rep 1's 100-sweep posterior; updates on param/hover/resize)
    const staticKey = `${paramKey()}:${state.activePatientIdx}`;
    if (forceStatic || staticRenderedFor !== staticKey) {
      staticRenderedFor = staticKey;
      drawCaterpillar(ateCatCanvas, 'ate', base);
      drawCaterpillar(bartCatCanvas, 'bart', base);
    }

    const mildPct = Math.round(base.fracMildHet * 100);
    const strongPct = Math.round(base.fracStrongHet * 100);

    if (state.activePatientIdx !== null) {
      const p = base.patients[state.activePatientIdx];
      ateCatCaption.innerHTML = `Patient #${p.id} (${math(tex`x=${p.x.toFixed(2)}`)}): predicts ${math(tex`\hat{\bar\tau}=${base.ateHat.toFixed(2)}`)} (true ${p.trueTau.toFixed(2)})`;
      bartCatCaption.innerHTML = `Patient #${p.id} (${math(tex`x=${p.x.toFixed(2)}`)}): ${math(tex`\hat\tau=${p.mean.toFixed(2)}`)} [${p.lo.toFixed(2)}, ${p.hi.toFixed(2)}] · ${math(tex`D_i^*=${p.dStar.toFixed(2)}`)}`;
    } else {
      ateCatCaption.innerHTML = `Static cohort: assigns identical ${math(tex`\hat{\bar\tau}=${base.ateHat.toFixed(2)}`)} to all 50 patients.`;
      bartCatCaption.innerHTML = `Static cohort: <strong>${mildPct}%</strong> (${math(tex`D_i^*>0.8`)}) · <strong>${strongPct}%</strong> (${math(tex`D_i^*>0.95`)})`;
    }

    if (state.shown === 0) {
      ateCurveCaption.innerHTML = `Click <strong>Run live</strong> or <strong>Step once</strong>.`;
      bartCurveCaption.innerHTML = `Click <strong>Run live</strong> or <strong>Step once</strong>.`;
      statusEl.innerHTML = `Ready (${math(tex`n=${pool.n}`)} per replication).`;
      return;
    }

    const vis = reps.slice(0, state.shown);
    const avg = fn => vis.reduce((s, r) => s + fn(r), 0) / vis.length;
    const meanAte = avg(r => r.ateHat);
    const rmseConst = avg(r => r.cateRmseConst);
    const rmseBart = avg(r => r.cateRmseBart);
    const better = rmseBart < rmseConst;

    ateCurveCaption.innerHTML = `Mean CATE RMSE <strong>${rmseConst.toFixed(2)}</strong> · mean ${math(tex`\hat{\bar\tau}=${meanAte.toFixed(2)}`)}`;
    bartCurveCaption.innerHTML = `Mean CATE RMSE <strong class="${better ? 'med-bias-ok' : 'med-bias-warn'}">${rmseBart.toFixed(2)}</strong> · tracks ${math(tex`\tau(x)`)}`;
    statusEl.innerHTML = `CATE RMSE: ATE ${rmseConst.toFixed(2)} vs BART <strong>${rmseBart.toFixed(2)}</strong>.`;
  }

  function wireCaterpillarHover(canvas) {
    const idxFromY = clientY => {
      const rect = canvas.getBoundingClientRect();
      const y = clientY - rect.top;
      const {padT, plotH} = catGeom;
      if (y < padT || y > padT + plotH) return null;
      const fracFromBottom = 1 - (y - padT) / plotH;
      const base = ensureReps(1)[0];
      const idx = Math.floor(fracFromBottom * base.patients.length);
      return Math.max(0, Math.min(base.patients.length - 1, idx));
    };
    canvas.addEventListener('pointermove', e => {
      const idx = idxFromY(e.clientY);
      if (idx !== state.activePatientIdx) {
        state.activePatientIdx = idx;
        canvas.style.cursor = idx !== null ? 'pointer' : 'default';
        renderAll(false);
      }
    });
    canvas.addEventListener('pointerleave', () => {
      if (state.activePatientIdx !== null) {
        state.activePatientIdx = null;
        renderAll(false);
      }
    });
    canvas.addEventListener('click', e => {
      state.activePatientIdx = idxFromY(e.clientY);
      renderAll(false);
    });
  }

  wireCaterpillarHover(ateCatCanvas);
  wireCaterpillarHover(bartCatCanvas);

  hetInput.addEventListener('input', () => {
    stopAnimation();
    state.heterogeneity = Number(hetInput.value);
    state.activePatientIdx = null;
    renderAll(true);
  });
  confInput.addEventListener('input', () => {
    stopAnimation();
    state.confounding = Number(confInput.value);
    state.activePatientIdx = null;
    renderAll(true);
  });
  repsInput.addEventListener('input', () => {
    stopAnimation();
    state.replications = Number(repsInput.value);
    state.shown = Math.min(state.shown, state.replications);
    renderAll(false);
  });

  liveBtn.addEventListener('click', () => {
    if (stopPlay) {
      stopAnimation();
      return;
    }
    if (state.shown >= state.replications) {
      state.shown = 0;
      renderAll(false);
    }
    liveBtn.textContent = 'Stop';
    stopPlay = playRounds(
      state.replications,
      replicationStepMs(state.replications),
      round => {
        state.shown = round;
        renderAll(false);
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
    if (state.shown >= state.replications) state.shown = 0;
    state.shown = Math.min(state.replications, state.shown + 1);
    renderAll(false);
  });

  resetBtn.addEventListener('click', () => {
    stopAnimation();
    state.heterogeneity = HTE_DEFAULTS.heterogeneity;
    state.confounding = HTE_DEFAULTS.confounding;
    state.replications = HTE_DEFAULTS.replications;
    state.shown = 0;
    state.activePatientIdx = null;
    hetInput.value = String(HTE_DEFAULTS.heterogeneity);
    confInput.value = String(HTE_DEFAULTS.confounding);
    repsInput.value = String(HTE_DEFAULTS.replications);
    renderAll(true);
  });

  observeResize(
    [ateCurveCanvas.parentElement, bartCurveCanvas.parentElement, ateCatCanvas.parentElement, bartCatCanvas.parentElement],
    () => renderAll(true)
  );

  renderAll(true);
}
