import {math, tex} from './math.mjs?v=caf2cd47c3e8';
import {observeResize, playRounds, replicationStepMs} from './tutorial-ui.mjs?v=caf2cd47c3e8';
import {
  LATENT_MED_DEFAULTS,
  generateLatentMedPool,
  simulateLatentMedReplications
} from './latent-med-math.mjs?v=caf2cd47c3e8';

const section = document.getElementById('latent-mediator');

if (section) {
  const styles = getComputedStyle(document.documentElement);
  const posteriorColor = styles.getPropertyValue('--posterior').trim() || '#245d5b';
  const priorColor = styles.getPropertyValue('--prior').trim() || '#a34739';
  const evidenceColor = styles.getPropertyValue('--evidence').trim() || '#5e5379';
  const inkColor = styles.getPropertyValue('--ink').trim() || '#1f2326';
  const mutedColor = styles.getPropertyValue('--muted').trim() || '#5a6065';
  const ruleColor = styles.getPropertyValue('--rule').trim() || '#d8d8c8';
  const labColor = styles.getPropertyValue('--lab').trim() || '#fffefa';
  const tintColor = styles.getPropertyValue('--tint').trim() || '#ebf0ea';

  const sigmaInput = document.getElementById('med-sigma');
  const sigmaOutput = document.getElementById('med-sigma-value');
  const sigmaHelp = document.getElementById('med-sigma-help');
  const shareInput = document.getElementById('med-share');
  const shareOutput = document.getElementById('med-share-value');
  const shareHelp = document.getElementById('med-share-help');
  const repsInput = document.getElementById('med-reps');
  const repsOutput = document.getElementById('med-reps-value');
  const liveBtn = document.getElementById('med-live');
  const stepBtn = document.getElementById('med-step');
  const countOutput = document.getElementById('med-count');
  const statusEl = document.getElementById('med-status');
  const resetBtn = document.getElementById('med-reset');

  const pathRadios = Array.from(section.querySelectorAll('input[name="med-path"]'));
  const dagSvg = document.getElementById('med-dag-svg');
  const dagFormula = document.getElementById('med-dag-formula');

  const convCanvas = document.getElementById('med-conv-canvas');
  const latCanvas = document.getElementById('med-lat-canvas');
  const convCaption = document.getElementById('med-conv-caption');
  const latCaption = document.getElementById('med-lat-caption');

  const pool = generateLatentMedPool();

  let state = {
    sigmaZeta: LATENT_MED_DEFAULTS.sigmaZeta,
    indirectShare: LATENT_MED_DEFAULTS.indirectShare,
    replications: LATENT_MED_DEFAULTS.replications,
    pathFocus: 'all',
    shown: 0,
    sim: null
  };
  let stopPlay = null;

  function signed(v) {
    const r = Math.abs(v) < 0.005 ? 0 : v;
    return `${r >= 0 ? '+' : '−'}${Math.abs(r).toFixed(2)}`;
  }

  function biasHtml(bias) {
    const cls = Math.abs(bias) >= 0.15 ? 'med-bias-warn' : 'med-bias-ok';
    return `<span class="${cls}">${signed(bias)}</span>`;
  }

  function stopAnimation() {
    if (stopPlay) {
      stopPlay();
      stopPlay = null;
    }
    liveBtn.textContent = 'Run live';
  }

  function recomputeSim() {
    state.sim = simulateLatentMedReplications(pool, {
      sigmaZeta: state.sigmaZeta,
      indirectShare: state.indirectShare,
      replications: state.replications
    });
  }

  function renderDag() {
    const {truth, theoreticalConventional, sigmaZeta} = state.sim;
    const focus = state.pathFocus;
    const directActive = focus === 'all' || focus === 'direct' || focus === 'total';
    const indirectActive = focus === 'all' || focus === 'indirect' || focus === 'total';
    const noisy = sigmaZeta > 1e-6;

    const directStroke = focus === 'direct' ? priorColor : directActive ? inkColor : ruleColor;
    const directOpacity = directActive ? 1 : 0.28;
    const directWidth = focus === 'direct' ? 2.8 : 2.1;

    const indStroke = indirectActive ? posteriorColor : ruleColor;
    const indOpacity = indirectActive ? 1 : 0.28;
    const indWidth = focus === 'indirect' ? 2.8 : 2.1;

    const measOpacity = indirectActive ? (noisy ? 0.85 : 0.65) : 0.24;
    const measDash = noisy ? '4,3' : 'none';
    const measColor = noisy ? priorColor : posteriorColor;

    const markerDirect = focus === 'direct' ? 'url(#med-arrow-prior)' : directActive ? 'url(#med-arrow-ink)' : 'url(#med-arrow-dim)';
    const markerInd = indirectActive ? 'url(#med-arrow-teal)' : 'url(#med-arrow-dim)';
    const markerMeas = noisy ? 'url(#med-arrow-prior)' : 'url(#med-arrow-teal)';

    const proxyNote = noisy
      ? `Noisy proxies (σ<tspan dy="3" font-size="8.5">ζ</tspan><tspan dy="-3"> = ${sigmaZeta.toFixed(1)})</tspan>`
      : `Exact proxies (σ<tspan dy="3" font-size="8.5">ζ</tspan><tspan dy="-3"> = 0.0)</tspan>`;

    dagSvg.innerHTML = `
      <defs>
        <marker id="med-arrow-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="${posteriorColor}"/>
        </marker>
        <marker id="med-arrow-prior" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="${priorColor}"/>
        </marker>
        <marker id="med-arrow-ink" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="${inkColor}"/>
        </marker>
        <marker id="med-arrow-dim" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="${ruleColor}"/>
        </marker>
      </defs>

      <!-- Measurement arrows (upward): M -> V1, V2, V3 -->
      <line x1="292" y1="88" x2="232" y2="52" stroke="${measColor}" stroke-width="1.5" stroke-dasharray="${measDash}" stroke-opacity="${measOpacity}" marker-end="${markerMeas}"/>
      <line x1="320" y1="84" x2="320" y2="52" stroke="${measColor}" stroke-width="1.5" stroke-dasharray="${measDash}" stroke-opacity="${measOpacity}" marker-end="${markerMeas}"/>
      <line x1="348" y1="88" x2="408" y2="52" stroke="${measColor}" stroke-width="1.5" stroke-dasharray="${measDash}" stroke-opacity="${measOpacity}" marker-end="${markerMeas}"/>

      <!-- Observed Indicators V1, V2, V3 (above M) -->
      <g opacity="${indirectActive ? 1 : 0.36}">
        <rect x="190" y="14" width="76" height="34" rx="5" fill="${labColor}" stroke="${measColor}" stroke-width="1.4"/>
        <text x="228" y="35" text-anchor="middle" fill="${inkColor}" font-size="13" font-weight="600">V<tspan dy="3" font-size="9">1</tspan></text>
        <rect x="282" y="14" width="76" height="34" rx="5" fill="${labColor}" stroke="${measColor}" stroke-width="1.4"/>
        <text x="320" y="35" text-anchor="middle" fill="${inkColor}" font-size="13" font-weight="600">V<tspan dy="3" font-size="9">2</tspan></text>
        <rect x="374" y="14" width="76" height="34" rx="5" fill="${labColor}" stroke="${measColor}" stroke-width="1.4"/>
        <text x="412" y="35" text-anchor="middle" fill="${inkColor}" font-size="13" font-weight="600">V<tspan dy="3" font-size="9">3</tspan></text>
        <text x="464" y="35" text-anchor="start" fill="${mutedColor}" font-size="11.5">${proxyNote}</text>
      </g>

      <!-- Indirect edges: S -> M -> Y -->
      <line x1="146" y1="160" x2="256" y2="122" stroke="${indStroke}" stroke-width="${indWidth}" stroke-opacity="${indOpacity}" marker-end="${markerInd}"/>
      <line x1="384" y1="122" x2="494" y2="160" stroke="${indStroke}" stroke-width="${indWidth}" stroke-opacity="${indOpacity}" marker-end="${markerInd}"/>

      <!-- Direct edge: S -> Y (clean, unobstructed) -->
      <line x1="150" y1="176" x2="490" y2="176" stroke="${directStroke}" stroke-width="${directWidth}" stroke-opacity="${directOpacity}" marker-end="${markerDirect}"/>

      <!-- Edge labels -->
      <text x="190" y="128" text-anchor="middle" fill="${indStroke}" fill-opacity="${indOpacity}" font-size="12.5" font-weight="600">β<tspan dy="3" font-size="9">s</tspan><tspan dy="-3"> = ${truth.betaS.toFixed(1)}</tspan></text>
      <text x="450" y="128" text-anchor="middle" fill="${indStroke}" fill-opacity="${indOpacity}" font-size="12.5" font-weight="600">γ<tspan dy="3" font-size="9">m</tspan><tspan dy="-3"> = ${truth.gammaM.toFixed(1)}</tspan></text>
      <rect x="282" y="165" width="76" height="22" rx="3" fill="${labColor}"/>
      <text x="320" y="180" text-anchor="middle" fill="${directStroke}" fill-opacity="${directOpacity}" font-size="12.5" font-weight="600">γ<tspan dy="3" font-size="9">s</tspan><tspan dy="-3"> = ${truth.gammaS.toFixed(1)}</tspan></text>

      <!-- Node M (Latent Mediator - ellipse) -->
      <ellipse cx="320" cy="112" rx="66" ry="27" fill="${tintColor}" stroke="${posteriorColor}" stroke-width="1.9" stroke-dasharray="${noisy ? '5,3' : 'none'}"/>
      <text x="320" y="109" text-anchor="middle" fill="${posteriorColor}" font-size="14" font-weight="700">M</text>
      <text x="320" y="125" text-anchor="middle" fill="${mutedColor}" font-size="11">Latent Mediator</text>

      <!-- Node S (Exposure) -->
      <rect x="44" y="150" width="104" height="48" rx="6" fill="${labColor}" stroke="${inkColor}" stroke-width="1.6"/>
      <text x="96" y="171" text-anchor="middle" fill="${inkColor}" font-size="14" font-weight="700">S</text>
      <text x="96" y="188" text-anchor="middle" fill="${mutedColor}" font-size="11">Exposure</text>

      <!-- Node Y (Outcome) -->
      <rect x="492" y="150" width="104" height="48" rx="6" fill="${labColor}" stroke="${inkColor}" stroke-width="1.6"/>
      <text x="544" y="171" text-anchor="middle" fill="${inkColor}" font-size="14" font-weight="700">Y</text>
      <text x="544" y="188" text-anchor="middle" fill="${mutedColor}" font-size="11">Outcome</text>
    `;

    if (focus === 'direct') {
      dagFormula.innerHTML =
        `<strong>Direct:</strong> ${math(tex`\Delta_{\mathrm{DE}} = \mathbb{E}[Y(1,M(0)) - Y(0,M(0))] = \gamma_s = ${truth.direct.toFixed(2)}`)}`;
    } else if (focus === 'indirect') {
      dagFormula.innerHTML =
        `<strong>Indirect:</strong> ${math(tex`\Delta_{\mathrm{IE}} = \mathbb{E}[Y(1,M(1)) - Y(1,M(0))] = \gamma_m \beta_s = ${truth.indirect.toFixed(2)}`)} · ${math(tex`\kappa = ${theoreticalConventional.reliability.toFixed(2)}`)}`;
    } else if (focus === 'total') {
      dagFormula.innerHTML =
        `<strong>Total:</strong> ${math(tex`\Delta_{\mathrm{TE}} = \mathbb{E}[Y(1) - Y(0)] = \Delta_{\mathrm{DE}} + \Delta_{\mathrm{IE}} = ${truth.total.toFixed(2)}`)}`;
    } else {
      dagFormula.innerHTML =
        `${math(tex`\Delta_{\mathrm{TE}} = \Delta_{\mathrm{DE}} + \Delta_{\mathrm{IE}} = ${truth.direct.toFixed(2)} + ${truth.indirect.toFixed(2)} = ${truth.total.toFixed(2)}`)} · ${math(tex`\kappa = (1 + \sigma_\zeta^2/3)^{-1} = ${theoreticalConventional.reliability.toFixed(2)}`)}`;
    }
  }

  function quantile(sorted, p) {
    if (!sorted.length) return 0;
    const pos = (sorted.length - 1) * p;
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    if (lo === hi) return sorted[lo];
    return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
  }

  function drawComparisonCanvas(canvas, modelKey, color) {
    const parent = canvas.parentElement;
    const cssW = Math.max(260, Math.floor(parent.clientWidth));
    const cssH = 230;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 78;
    const padR = 16;
    const padT = 18;
    const padB = 34;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    const xMin = -0.6;
    const xMax = 2.6;
    const xToPx = v => padL + ((v - xMin) / (xMax - xMin)) * plotW;

    const rows = [
      {key: 'direct', label: 'Direct', sub: 'S → Y', truth: state.sim.truth.direct},
      {key: 'indirect', label: 'Indirect', sub: 'S → M → Y', truth: state.sim.truth.indirect},
      {key: 'total', label: 'Total', sub: 'DE + IE', truth: state.sim.truth.total}
    ];
    const rowH = plotH / rows.length;

    // Subtle row highlight when user selects a path in the DAG
    rows.forEach((row, idx) => {
      const y0 = padT + idx * rowH;
      if (state.pathFocus === row.key) {
        ctx.fillStyle = tintColor;
        ctx.fillRect(padL, y0 + 2, plotW, rowH - 4);
      }
      if (idx > 0) {
        ctx.strokeStyle = ruleColor;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padL, y0);
        ctx.lineTo(cssW - padR, y0);
        ctx.stroke();
      }
    });

    // Vertical grid lines and x-axis ticks
    const ticks = [-0.5, 0, 0.5, 1.0, 1.5, 2.0, 2.5];
    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const t of ticks) {
      const x = xToPx(t);
      ctx.strokeStyle = t === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = t === 0 ? 1.2 : 0.7;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.fillText(t.toFixed(1), x, padT + plotH + 7);
    }

    // Bottom axis border & label
    ctx.strokeStyle = '#b7b7a4';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(cssW - padR, padT + plotH);
    ctx.stroke();

    ctx.textAlign = 'right';
    ctx.fillStyle = mutedColor;
    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    ctx.fillText('Effect estimate →', cssW - padR, cssH - 13);

    // Row labels on the left
    rows.forEach((row, idx) => {
      const cy = padT + (idx + 0.5) * rowH;
      const isFocused = state.pathFocus === 'all' || state.pathFocus === row.key;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = isFocused ? inkColor : mutedColor;
      ctx.font = '600 12px "Source Sans 3", system-ui, sans-serif';
      ctx.fillText(row.label, padL - 10, cy - 7);
      ctx.fillStyle = mutedColor;
      ctx.font = '10.5px "Source Sans 3", system-ui, sans-serif';
      ctx.fillText(row.sub, padL - 10, cy + 8);
    });

    // Clip interior plot area before drawing marks
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    const visibleFits = state.sim.fits.slice(0, state.shown);

    rows.forEach((row, idx) => {
      const cy = padT + (idx + 0.5) * rowH;
      const bandTop = padT + idx * rowH + 8;
      const bandBot = padT + (idx + 1) * rowH - 8;
      const truthX = xToPx(row.truth);

      // 1. Replications cloud + layered quantile band (if shown > 0)
      if (visibleFits.length > 0) {
        const vals = visibleFits.map(f => f[modelKey][row.key]);
        const sorted = [...vals].sort((a, b) => a - b);
        const meanVal = vals.reduce((a, b) => a + b, 0) / vals.length;
        const meanX = xToPx(meanVal);

        // Outer 10%–90% translucent range band + inner 25%–75% richer core
        if (sorted.length >= 3) {
          const p10 = xToPx(quantile(sorted, 0.1));
          const p90 = xToPx(quantile(sorted, 0.9));
          const p25 = xToPx(quantile(sorted, 0.25));
          const p75 = xToPx(quantile(sorted, 0.75));
          ctx.fillStyle = color;
          ctx.globalAlpha = 0.14;
          ctx.fillRect(p10, cy - 11, Math.max(2, p90 - p10), 22);
          ctx.globalAlpha = 0.22;
          ctx.fillRect(p25, cy - 8, Math.max(2, p75 - p25), 16);
          ctx.globalAlpha = 1;
        }

        // Individual replication dots with deterministic vertical spread
        ctx.fillStyle = color;
        for (let i = 0; i < vals.length; i += 1) {
          const vx = xToPx(vals[i]);
          const jitter = (((i * 37) % 11) - 5) * 2.1;
          ctx.globalAlpha = i === vals.length - 1 ? 0.72 : 0.34;
          ctx.beginPath();
          ctx.arc(vx, cy + jitter, 2.7, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.globalAlpha = 1;

        // Bias connector bar between true marker and running mean
        if (Math.abs(meanX - truthX) > 3) {
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          ctx.moveTo(truthX, cy);
          ctx.lineTo(meanX, cy);
          ctx.stroke();
        }

        // Bold running mean marker (solid diamond)
        ctx.fillStyle = color;
        ctx.strokeStyle = labColor;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(meanX, cy - 6.5);
        ctx.lineTo(meanX + 6.5, cy);
        ctx.lineTo(meanX, cy + 6.5);
        ctx.lineTo(meanX - 6.5, cy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }

      // 2. Purple dashed vertical truth marker on top
      ctx.save();
      ctx.strokeStyle = evidenceColor;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(truthX, bandTop);
      ctx.lineTo(truthX, bandBot);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = labColor;
      ctx.strokeStyle = evidenceColor;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(truthX, bandTop + 1, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    });

    ctx.restore();
  }

  function summarize(modelKey) {
    const visible = state.sim.fits.slice(0, state.shown);
    if (!visible.length) return null;
    const avg = key => visible.reduce((s, f) => s + f[modelKey][key], 0) / visible.length;
    const direct = avg('direct');
    const indirect = avg('indirect');
    const total = avg('total');
    const {truth} = state.sim;
    return {
      direct,
      indirect,
      total,
      directBias: direct - truth.direct,
      indirectBias: indirect - truth.indirect,
      totalBias: total - truth.total
    };
  }

  function renderReadouts() {
    const {truth, theoreticalConventional, sigmaZeta} = state.sim;
    sigmaOutput.value = sigmaZeta.toFixed(1);
    shareOutput.value = `${Math.round(state.indirectShare * 100)}%`;
    repsOutput.value = String(state.replications);
    countOutput.value = `${state.shown}/${state.replications} replications`;

    if (sigmaZeta <= 1e-6) {
      sigmaHelp.innerHTML = `${math(tex`\sigma_\zeta = 0`)} · exact ${math(tex`M`)} observed.`;
    } else {
      sigmaHelp.innerHTML = `Reliability ${math(tex`\kappa = ${theoreticalConventional.reliability.toFixed(2)}`)}.`;
    }
    shareHelp.innerHTML = `Direct ${truth.direct.toFixed(1)} · Indirect ${truth.indirect.toFixed(1)} · Total ${truth.total.toFixed(1)}`;

    const conv = summarize('conventional');
    const lat = summarize('latent');

    if (!conv || !lat) {
      convCaption.innerHTML = `Click <strong>Run live</strong> or <strong>Step once</strong>.`;
      latCaption.innerHTML = `Click <strong>Run live</strong> or <strong>Step once</strong>.`;
      statusEl.innerHTML = `Ready (${math(tex`n=${state.sim.n}`)}).`;
      return;
    }

    convCaption.innerHTML =
      `<div>Direct <strong>${conv.direct.toFixed(2)}</strong> (${biasHtml(conv.directBias)}) · Indirect <strong>${conv.indirect.toFixed(2)}</strong> (${biasHtml(conv.indirectBias)})</div>` +
      `<div>Total <strong>${conv.total.toFixed(2)}</strong> (${biasHtml(conv.totalBias)})</div>`;

    latCaption.innerHTML =
      `<div>Direct <strong>${lat.direct.toFixed(2)}</strong> (${biasHtml(lat.directBias)}) · Indirect <strong>${lat.indirect.toFixed(2)}</strong> (${biasHtml(lat.indirectBias)})</div>` +
      `<div>Total <strong>${lat.total.toFixed(2)}</strong> (${biasHtml(lat.totalBias)})</div>`;

    if (sigmaZeta <= 1e-6) {
      statusEl.innerHTML = `${math(tex`\sigma_\zeta = 0`)}: both models coincide.`;
    } else if (state.indirectShare <= 1e-6) {
      statusEl.innerHTML = `${math(tex`\gamma_m = 0`)}: zero indirect effect, both unbiased.`;
    } else {
      statusEl.innerHTML =
        `OLS ${math(tex`\widehat{\Delta}_{\mathrm{IE}}`)} bias ${biasHtml(conv.indirectBias)} vs Latent ${biasHtml(lat.indirectBias)}.`;
    }
  }

  function renderCharts() {
    drawComparisonCanvas(convCanvas, 'conventional', priorColor);
    drawComparisonCanvas(latCanvas, 'latent', posteriorColor);
  }

  function renderAll() {
    renderDag();
    renderCharts();
    renderReadouts();
  }

  function onParamChange() {
    stopAnimation();
    state.sigmaZeta = Number(sigmaInput.value);
    state.indirectShare = Number(shareInput.value) / 100;
    state.replications = Number(repsInput.value);
    recomputeSim();
    state.shown = Math.min(state.shown, state.replications);
    renderAll();
  }

  sigmaInput.addEventListener('input', onParamChange);
  shareInput.addEventListener('input', onParamChange);
  repsInput.addEventListener('input', onParamChange);

  for (const radio of pathRadios) {
    radio.addEventListener('change', () => {
      if (!radio.checked) return;
      state.pathFocus = radio.value;
      renderDag();
      renderCharts();
    });
  }

  liveBtn.addEventListener('click', () => {
    if (stopPlay) {
      stopAnimation();
      return;
    }
    if (state.shown >= state.replications) {
      state.shown = 0;
      renderCharts();
      renderReadouts();
    }
    liveBtn.textContent = 'Stop';
    stopPlay = playRounds(
      state.replications,
      replicationStepMs(state.replications),
      round => {
        state.shown = round;
        renderCharts();
        renderReadouts();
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
    if (state.shown >= state.replications) {
      state.shown = 0;
    }
    state.shown = Math.min(state.replications, state.shown + 1);
    renderCharts();
    renderReadouts();
  });

  resetBtn.addEventListener('click', () => {
    stopAnimation();
    state.sigmaZeta = LATENT_MED_DEFAULTS.sigmaZeta;
    state.indirectShare = LATENT_MED_DEFAULTS.indirectShare;
    state.replications = LATENT_MED_DEFAULTS.replications;
    state.pathFocus = 'all';
    state.shown = 0;
    sigmaInput.value = String(LATENT_MED_DEFAULTS.sigmaZeta);
    shareInput.value = String(Math.round(LATENT_MED_DEFAULTS.indirectShare * 100));
    repsInput.value = String(LATENT_MED_DEFAULTS.replications);
    for (const radio of pathRadios) radio.checked = radio.value === 'all';
    recomputeSim();
    renderAll();
  });

  recomputeSim();
  observeResize([convCanvas.parentElement, latCanvas.parentElement], renderCharts);
  renderAll();
}
