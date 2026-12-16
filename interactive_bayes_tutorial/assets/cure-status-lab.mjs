import {math, tex} from './math.mjs?v=394abbcf88fe';
import {observeResize} from './tutorial-ui.mjs?v=394abbcf88fe';
import {
  CURE_STATUS_DEFAULTS,
  evaluateCureStatus,
  generateCureCohortPool,
  sampleLatentCureDraws
} from './cure-status-math.mjs?v=394abbcf88fe';

const details = document.getElementById('cure-status-lab');

if (details) {
  const styles = getComputedStyle(document.documentElement);
  const cureColor = styles.getPropertyValue('--posterior').trim() || '#245d5b';
  const coxColor = styles.getPropertyValue('--prior').trim() || '#a34739';
  const horizonColor = styles.getPropertyValue('--evidence').trim() || '#5e5379';
  const mutedColor = styles.getPropertyValue('--muted').trim() || '#5a6065';
  const ruleColor = styles.getPropertyValue('--rule').trim() || '#d8d8c8';
  const labColor = styles.getPropertyValue('--lab').trim() || '#fffefa';
  const tintColor = styles.getPropertyValue('--tint').trim() || '#ebf0ea';

  const piInput = document.getElementById('cs-pi');
  const piOutput = document.getElementById('cs-pi-value');
  const lambdaInput = document.getElementById('cs-lambda');
  const lambdaOutput = document.getElementById('cs-lambda-value');
  const revealInput = document.getElementById('cs-reveal');
  const sampleBtn = document.getElementById('cs-sample');
  const clearDrawBtn = document.getElementById('cs-clear-draw');
  const statusEl = document.getElementById('cs-status');
  const resetBtn = document.getElementById('cs-reset');

  const fitCanvas = document.getElementById('cs-fit-canvas');
  const curveCanvas = document.getElementById('cs-curve-canvas');
  const cohortCanvas = document.getElementById('cs-cohort-canvas');
  const fitCaption = document.getElementById('cs-fit-caption');
  const curveCaption = document.getElementById('cs-curve-caption');
  const cohortCaption = document.getElementById('cs-cohort-caption');

  let pool = null;
  let state = {
    pi: CURE_STATUS_DEFAULTS.pi,
    lambda: CURE_STATUS_DEFAULTS.lambda,
    tInspect: CURE_STATUS_DEFAULTS.tInspect,
    selectedIdx: null, // index in result.displaySubjects (or null when dragging freely)
    hoverIdx: null,
    revealTruth: false,
    drawCount: 0,
    drawnG: null,
    result: null
  };

  let fitGeom = {padL: 44, plotW: 250};
  let curveGeom = {padL: 44, plotW: 250};
  let cohortGeom = {padL: 42, padT: 24, plotW: 400, rowH: 9, gap: 10, nEvents: 0};

  function lerpColor(p) {
    const t = Math.max(0, Math.min(1, p));
    let r, g, b;
    if (t < 0.5) {
      const u = t * 2;
      r = Math.round(163 + (184 - 163) * u);
      g = Math.round(71 + (136 - 71) * u);
      b = Math.round(57 + (53 - 57) * u);
    } else {
      const u = (t - 0.5) * 2;
      r = Math.round(184 + (36 - 184) * u);
      g = Math.round(136 + (93 - 136) * u);
      b = Math.round(53 + (91 - 53) * u);
    }
    return `rgb(${r},${g},${b})`;
  }

  function pickDefaultCensoredIdx(displaySubjects) {
    // Pick a mid-range censored subject so click-sync is immediately clear
    const censIndices = [];
    for (let i = 0; i < displaySubjects.length; i += 1) {
      if (displaySubjects[i].delta === 0) censIndices.push(i);
    }
    if (!censIndices.length) return 0;
    return censIndices[Math.floor(censIndices.length * 0.5)];
  }

  function recompute(resetSelection = false) {
    if (!pool) pool = generateCureCohortPool();
    state.result = evaluateCureStatus(pool, {
      pi: state.pi,
      lambda: state.lambda,
      tInspect: state.tInspect
    });
    if (resetSelection || (state.selectedIdx !== null && state.selectedIdx >= state.result.displaySubjects.length)) {
      state.selectedIdx = pickDefaultCensoredIdx(state.result.displaySubjects);
    }
    if (state.selectedIdx !== null) {
      const sel = state.result.displaySubjects[state.selectedIdx];
      state.tInspect = sel.obsTime;
      state.result.atInspect.t = sel.obsTime;
      state.result.atInspect.postCure = sel.postCureHat;
      state.result.atInspect.suHat = Math.exp(-state.result.fit.lambdaCure * sel.obsTime);
    }
    if (state.drawCount > 0) {
      state.drawnG = sampleLatentCureDraws(
        state.result.displaySubjects,
        CURE_STATUS_DEFAULTS.seed + 7919 * state.drawCount
      );
    } else {
      state.drawnG = null;
    }
  }

  function drawFitCanvas() {
    const parent = fitCanvas.parentElement;
    const cssW = Math.max(240, Math.floor(parent.clientWidth));
    const cssH = 228;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    fitCanvas.width = Math.round(cssW * dpr);
    fitCanvas.height = Math.round(cssH * dpr);
    fitCanvas.style.width = `${cssW}px`;
    fitCanvas.style.height = `${cssH}px`;

    const ctx = fitCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 42;
    const padR = 14;
    const padT = 26;
    const padB = 34;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;
    fitGeom = {padL, plotW};

    const {curve, kmCurve, params} = state.result;
    const tMax = params.tMax;
    const xToPx = t => padL + (t / tMax) * plotW;
    const yToPx = s => padT + (1 - s) * plotH;

    // Grid & ticks
    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    for (let k = 0; k <= 5; k += 1) {
      const val = k * 0.2;
      const y = yToPx(val);
      ctx.strokeStyle = k === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = k === 0 ? 1.1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(val.toFixed(1), padL - 7, y);
    }
    for (let t = 0; t <= tMax; t += 3) {
      const x = xToPx(t);
      ctx.strokeStyle = t === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = t === 0 ? 1.1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(String(t), x, padT + plotH + 6);
    }

    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('↑ S(t)', 4, padT - 8);
    ctx.textAlign = 'right';
    ctx.fillText('Time t →', padL + plotW, cssH - 4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Empirical Kaplan-Meier step curve
    ctx.strokeStyle = '#9aa0a6';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < kmCurve.length; i += 1) {
      const x = xToPx(kmCurve[i].t);
      const y = yToPx(kmCurve[i].s);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // True mixture survival (purple dashed)
    const strokeSeries = (key, color, width, dash = []) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      for (let i = 0; i < curve.length; i += 1) {
        const x = xToPx(curve[i].t);
        const y = yToPx(curve[i][key]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    };

    strokeSeries('sTrue', horizonColor, 1.9, [5, 3]);
    strokeSeries('sCox', coxColor, 2.2);
    strokeSeries('sCure', cureColor, 2.4);

    // Synced vertical marker at current T_0 / clicked sample T_i
    const x0 = xToPx(state.tInspect);
    ctx.strokeStyle = horizonColor;
    ctx.lineWidth = 1.3;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x0, padT);
    ctx.lineTo(x0, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.restore();
  }

  function drawCurveCanvas() {
    const parent = curveCanvas.parentElement;
    const cssW = Math.max(240, Math.floor(parent.clientWidth));
    const cssH = 228;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    curveCanvas.width = Math.round(cssW * dpr);
    curveCanvas.height = Math.round(cssH * dpr);
    curveCanvas.style.width = `${cssW}px`;
    curveCanvas.style.height = `${cssH}px`;

    const ctx = curveCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 42;
    const padR = 14;
    const padT = 26;
    const padB = 34;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;
    curveGeom = {padL, plotW};

    const {curve, params, fit} = state.result;
    const tMax = params.tMax;
    const xToPx = t => padL + (t / tMax) * plotW;
    const yToPx = p => padT + (1 - p) * plotH;

    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    for (let k = 0; k <= 5; k += 1) {
      const val = k * 0.2;
      const y = yToPx(val);
      ctx.strokeStyle = k === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = k === 0 ? 1.1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(val.toFixed(1), padL - 7, y);
    }
    for (let t = 0; t <= tMax; t += 3) {
      const x = xToPx(t);
      ctx.strokeStyle = t === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = t === 0 ? 1.1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(String(t), x, padT + plotH + 6);
    }

    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('↑ Prob', 4, padT - 8);
    ctx.textAlign = 'right';
    ctx.fillText('Follow-up T →', padL + plotW, cssH - 4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Dotted fitted prior piHat
    if (fit.piHat > 1e-4) {
      const yPi = yToPx(fit.piHat);
      ctx.strokeStyle = mutedColor;
      ctx.lineWidth = 1.1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(padL, yPi);
      ctx.lineTo(padL + plotW, yPi);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Dashed fitted uncured survival S_u(T)
    ctx.strokeStyle = mutedColor;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    for (let i = 0; i < curve.length; i += 1) {
      const x = xToPx(curve[i].t);
      const y = yToPx(curve[i].suHat);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Solid teal posterior cure curve P(G=1 | T, delta=0)
    ctx.strokeStyle = cureColor;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let i = 0; i < curve.length; i += 1) {
      const x = xToPx(curve[i].t);
      const y = yToPx(curve[i].postCure);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Vertical marker at current T_0 / selected subject
    const sel = state.selectedIdx !== null ? state.result.displaySubjects[state.selectedIdx] : null;
    const isEventSel = sel && sel.delta === 1;
    const x0 = xToPx(state.tInspect);
    const postVal = isEventSel ? 0 : state.result.atInspect.postCure;
    const yDot = yToPx(postVal);

    ctx.strokeStyle = horizonColor;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x0, padT);
    ctx.lineTo(x0, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = isEventSel ? coxColor : cureColor;
    ctx.strokeStyle = labColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x0, yDot, 4.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    const pctText = `${Math.round(postVal * 100)}%`;
    ctx.font = '700 11.5px "Source Sans 3", system-ui, sans-serif';
    ctx.fillStyle = isEventSel ? coxColor : cureColor;
    const placeLeft = x0 > padL + plotW - 44;
    ctx.textAlign = placeLeft ? 'right' : 'left';
    ctx.textBaseline = 'middle';
    const lblY = Math.max(padT + 10, Math.min(padT + plotH - 10, yDot - 11));
    ctx.fillText(pctText, x0 + (placeLeft ? -8 : 8), lblY);

    ctx.restore();

    // Top pill showing selected subject or T_0
    const pillText = sel ? `#${sel.id} · T=${sel.obsTime.toFixed(1)}` : `T₀ = ${state.tInspect.toFixed(1)}`;
    ctx.font = '600 10.5px "Source Sans 3", system-ui, sans-serif';
    const pillW = Math.ceil(ctx.measureText(pillText).width) + 12;
    const pillX = Math.max(padL, Math.min(padL + plotW - pillW, x0 - pillW / 2));
    ctx.fillStyle = horizonColor;
    ctx.beginPath();
    ctx.roundRect(pillX, 3, pillW, 18, 4);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(pillText, pillX + pillW / 2, 12.5);
  }

  function drawCohortCanvas() {
    const parent = cohortCanvas.parentElement;
    const cssW = Math.max(300, Math.floor(parent.clientWidth));
    const cssH = 266;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    cohortCanvas.width = Math.round(cssW * dpr);
    cohortCanvas.height = Math.round(cssH * dpr);
    cohortCanvas.style.width = `${cssW}px`;
    cohortCanvas.style.height = `${cssH}px`;

    const ctx = cohortCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 38;
    const padR = 52;
    const padT = 24;
    const padB = 32;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    const {displaySubjects, params} = state.result;
    const tMax = params.tMax;
    const xToPx = t => padL + (t / tMax) * plotW;

    const nDisp = displaySubjects.length;
    const nDispEvents = displaySubjects.filter(s => s.delta === 1).length;
    const nDispCens = nDisp - nDispEvents;
    const gap = nDispEvents > 0 && nDispCens > 0 ? 10 : 0;
    const rowH = (plotH - gap) / Math.max(1, nDisp);
    cohortGeom = {padL, padT, plotW, rowH, gap, nEvents: nDispEvents};

    // Vertical grid & ticks
    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    for (let t = 0; t <= tMax; t += 2) {
      const x = xToPx(t);
      ctx.strokeStyle = t === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = t === 0 ? 1.1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(String(t), x, padT + plotH + 6);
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
    ctx.fillText(`Top: δ=1 (events) · Bottom: δ=0 (censored) — click any row`, padL, padT - 6);
    ctx.textAlign = 'right';
    ctx.fillText('Observed follow-up Tᵢ →', padL + plotW, cssH - 4);

    if (gap > 0) {
      const divY = padT + nDispEvents * rowH + gap * 0.5;
      ctx.strokeStyle = '#c5c5b4';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(4, divY);
      ctx.lineTo(cssW - 4, divY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Synced vertical line
    const x0 = xToPx(state.tInspect);
    ctx.strokeStyle = horizonColor;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x0, padT);
    ctx.lineTo(x0, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    for (let i = 0; i < nDisp; i += 1) {
      const s = displaySubjects[i];
      const offset = s.delta === 0 ? gap : 0;
      const yTop = padT + i * rowH + offset;
      const cy = yTop + rowH * 0.5;
      const xEnd = xToPx(s.obsTime);
      const isSelected = state.selectedIdx === i;
      const isHover = state.hoverIdx === i;

      if (isSelected || isHover) {
        ctx.fillStyle = isSelected ? tintColor : '#f5f4ec';
        ctx.fillRect(2, yTop, cssW - 4, rowH);
      }

      // Left subject ID
      ctx.font = `${isSelected ? '700' : '400'} 9.5px "Source Sans 3", system-ui, sans-serif`;
      ctx.fillStyle = isSelected ? horizonColor : mutedColor;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(`#${s.id}`, padL - 6, cy);

      if (s.delta === 1) {
        ctx.strokeStyle = coxColor;
        ctx.globalAlpha = isSelected ? 0.85 : 0.45;
        ctx.lineWidth = isSelected ? 2.4 : 1.8;
        ctx.beginPath();
        ctx.moveTo(padL, cy);
        ctx.lineTo(xEnd, cy);
        ctx.stroke();
        ctx.globalAlpha = 1;

        ctx.fillStyle = coxColor;
        const sz = isSelected ? 3.2 : 2.5;
        ctx.fillRect(xEnd - sz, cy - sz, sz * 2, sz * 2);

        ctx.font = `${isSelected ? '700' : '600'} 9.5px "Source Sans 3", system-ui, sans-serif`;
        ctx.fillStyle = coxColor;
        ctx.textAlign = 'left';
        ctx.fillText('0%', padL + plotW + 8, cy);
      } else {
        const drawn = state.drawnG ? state.drawnG[i] : null;
        const barColor = drawn !== null ? (drawn === 1 ? cureColor : coxColor) : lerpColor(s.postCureHat);

        ctx.strokeStyle = barColor;
        ctx.globalAlpha = isSelected ? 0.95 : drawn !== null ? 0.72 : 0.62;
        ctx.lineWidth = isSelected ? 2.8 : 2.0;
        ctx.beginPath();
        ctx.moveTo(padL, cy);
        ctx.lineTo(xEnd, cy);
        ctx.stroke();
        ctx.globalAlpha = 1;

        ctx.beginPath();
        ctx.arc(xEnd, cy, isSelected ? 3.7 : 2.9, 0, Math.PI * 2);
        if (drawn !== null) {
          ctx.fillStyle = barColor;
          ctx.fill();
        } else {
          ctx.fillStyle = labColor;
          ctx.fill();
          ctx.strokeStyle = barColor;
          ctx.lineWidth = isSelected ? 2.1 : 1.6;
          ctx.stroke();
        }

        ctx.font = `${isSelected ? '700' : '600'} 9.5px "Source Sans 3", system-ui, sans-serif`;
        ctx.textAlign = 'left';
        if (state.revealTruth) {
          ctx.fillStyle = s.trueG === 1 ? cureColor : coxColor;
          ctx.fillText(s.trueG === 1 ? 'G=1' : 'G=0', padL + plotW + 8, cy);
        } else if (drawn !== null) {
          ctx.fillStyle = drawn === 1 ? cureColor : coxColor;
          ctx.fillText(drawn === 1 ? 'Ĝ=1' : 'Ĝ=0', padL + plotW + 8, cy);
        } else {
          ctx.fillStyle = barColor;
          ctx.fillText(`${Math.round(s.postCureHat * 100)}%`, padL + plotW + 8, cy);
        }
      }
    }

    ctx.font = '600 9.5px "Source Sans 3", system-ui, sans-serif';
    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    const gHead = state.revealTruth ? 'True G' : state.drawnG ? 'DA Ĝ' : 'P(G=1)';
    ctx.fillText(gHead, padL + plotW + 8, padT - 6);
  }

  function renderAll(resetSelection = false) {
    recompute(resetSelection);
    const {params, fit, summary, displaySubjects} = state.result;

    piOutput.value = `${Math.round(params.pi * 100)}%`;
    lambdaOutput.value = params.lambda.toFixed(1);
    clearDrawBtn.disabled = state.drawCount === 0;

    drawFitCanvas();
    drawCurveCanvas();
    drawCohortCanvas();

    fitCaption.innerHTML =
      `Cox PH ${math(tex`\hat\lambda=${fit.lambdaCox.toFixed(2)}`)} (RMSE ${fit.rmseCox.toFixed(3)}) · Cure ${math(tex`\hat\pi=${Math.round(fit.piHat * 100)}\%,\ \hat\lambda=${fit.lambdaCure.toFixed(2)}`)} (RMSE <strong>${fit.rmseCure.toFixed(3)}</strong>)`;

    const sel = state.selectedIdx !== null ? displaySubjects[state.selectedIdx] : null;
    if (sel) {
      if (sel.delta === 1) {
        curveCaption.innerHTML = `Subject #${sel.id} (${math(tex`\delta=1,\ T=${sel.obsTime.toFixed(1)}`)}): ${math(tex`P(G=1\mid T,\delta=1)=0\%`)} (known uncured)`;
        statusEl.innerHTML = `Selected #${sel.id} (${math(tex`\delta=1`)}): known ${math(tex`G=0`)}.`;
      } else {
        const pct = Math.round(sel.postCureHat * 100);
        curveCaption.innerHTML = `Subject #${sel.id} (${math(tex`\delta=0,\ T=${sel.obsTime.toFixed(1)}`)}): ${math(tex`P(G=1\mid T,\delta=0)=${pct}\%`)}`;
        statusEl.innerHTML = `Selected #${sel.id} (${math(tex`T=${sel.obsTime.toFixed(1)}`)}): ${math(tex`P(G=1)=${pct}\%`)}.`;
      }
    } else {
      const pct = Math.round(state.result.atInspect.postCure * 100);
      curveCaption.innerHTML = `At ${math(tex`T_0=${state.tInspect.toFixed(1)}`)}: ${math(tex`P(G=1\mid T_0,\delta=0)=${pct}\%`)} (fitted ${math(tex`\hat\pi=${Math.round(fit.piHat * 100)}\%`)})`;
      statusEl.innerHTML = `${math(tex`T_0=${state.tInspect.toFixed(1)}`)}: ${math(tex`P(G=1)=${pct}\%`)}.`;
    }

    if (state.revealTruth) {
      const trueCured = displaySubjects.filter(s => s.delta === 0 && s.trueG === 1).length;
      const nDispCens = displaySubjects.filter(s => s.delta === 0).length;
      cohortCaption.innerHTML = `True labels: ${trueCured}/${nDispCens} shown censored subjects are cured (${math(tex`G_i=1`)}) · full cohort ${math(tex`n=${summary.n}`)} (${summary.nCensored} censored).`;
    } else if (state.drawnG) {
      const drawnCured = displaySubjects.filter((s, idx) => s.delta === 0 && state.drawnG[idx] === 1).length;
      const nDispCens = displaySubjects.filter(s => s.delta === 0).length;
      cohortCaption.innerHTML = `Gibbs draw #${state.drawCount}: ${drawnCured}/${nDispCens} censored assigned ${math(tex`\hat G_i=1`)}; all events fixed ${math(tex`G_i=0`)}.`;
    } else {
      cohortCaption.innerHTML = `Showing 24 representative subjects from ${math(tex`n=${summary.n}`)} (${summary.nEvents} events, ${summary.nCensored} censored). Click any row to update ${math(tex`P(G_i=1\mid T_i,\delta_i)`)}.`;
    }
  }

  function rowFromClientY(clientY) {
    const rect = cohortCanvas.getBoundingClientRect();
    const y = clientY - rect.top;
    const {padT, rowH, gap, nEvents} = cohortGeom;
    const nDisp = state.result.displaySubjects.length;
    if (y < padT) return null;
    const evEnd = padT + nEvents * rowH;
    if (y < evEnd) {
      const idx = Math.floor((y - padT) / rowH);
      return idx >= 0 && idx < nEvents ? idx : null;
    }
    if (y < evEnd + gap) return null;
    const idx = nEvents + Math.floor((y - evEnd - gap) / rowH);
    return idx >= nEvents && idx < nDisp ? idx : null;
  }

  cohortCanvas.addEventListener('pointermove', e => {
    if (!state.result) return;
    const idx = rowFromClientY(e.clientY);
    if (idx !== state.hoverIdx) {
      state.hoverIdx = idx;
      cohortCanvas.style.cursor = idx !== null ? 'pointer' : 'default';
      drawCohortCanvas();
    }
  });
  cohortCanvas.addEventListener('pointerleave', () => {
    if (state.hoverIdx !== null) {
      state.hoverIdx = null;
      drawCohortCanvas();
    }
  });
  cohortCanvas.addEventListener('click', e => {
    if (!state.result) return;
    const idx = rowFromClientY(e.clientY);
    if (idx === null) return;
    state.selectedIdx = idx;
    renderAll(false);
  });

  function wireDragT0(canvas, getGeom) {
    let dragging = false;
    const setFromX = clientX => {
      const rect = canvas.getBoundingClientRect();
      const {padL, plotW} = getGeom();
      const frac = Math.max(0, Math.min(1, (clientX - rect.left - padL) / plotW));
      const snapped = Math.round(frac * CURE_STATUS_DEFAULTS.tMax * 2) / 2;
      state.selectedIdx = null;
      if (Math.abs(snapped - state.tInspect) > 1e-6) {
        state.tInspect = snapped;
        renderAll(false);
      } else {
        renderAll(false);
      }
    };
    canvas.addEventListener('pointerdown', e => {
      dragging = true;
      canvas.setPointerCapture(e.pointerId);
      setFromX(e.clientX);
    });
    canvas.addEventListener('pointermove', e => {
      if (dragging) setFromX(e.clientX);
    });
    const end = e => {
      if (!dragging) return;
      dragging = false;
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', end);
  }

  wireDragT0(fitCanvas, () => fitGeom);
  wireDragT0(curveCanvas, () => curveGeom);

  piInput.addEventListener('input', () => {
    state.pi = Number(piInput.value) / 100;
    state.drawCount = 0;
    renderAll(true);
  });
  lambdaInput.addEventListener('input', () => {
    state.lambda = Number(lambdaInput.value);
    state.drawCount = 0;
    renderAll(true);
  });
  revealInput.addEventListener('change', () => {
    state.revealTruth = revealInput.checked;
    renderAll(false);
  });
  sampleBtn.addEventListener('click', () => {
    state.revealTruth = false;
    revealInput.checked = false;
    state.drawCount += 1;
    renderAll(false);
  });
  clearDrawBtn.addEventListener('click', () => {
    state.drawCount = 0;
    renderAll(false);
  });
  resetBtn.addEventListener('click', () => {
    state.pi = CURE_STATUS_DEFAULTS.pi;
    state.lambda = CURE_STATUS_DEFAULTS.lambda;
    state.tInspect = CURE_STATUS_DEFAULTS.tInspect;
    state.revealTruth = false;
    state.drawCount = 0;
    piInput.value = String(Math.round(state.pi * 100));
    lambdaInput.value = String(state.lambda);
    revealInput.checked = false;
    renderAll(true);
  });

  details.addEventListener('toggle', () => {
    if (details.open) requestAnimationFrame(() => renderAll(state.selectedIdx === null));
  });

  observeResize([fitCanvas.parentElement, curveCanvas.parentElement, cohortCanvas.parentElement], () => {
    if (details.open) renderAll(false);
  });
}
