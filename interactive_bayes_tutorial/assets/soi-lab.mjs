import {math, tex} from './math.mjs?v=caf2cd47c3e8';
import {createPlot, observeResize, reducedMotion} from './tutorial-ui.mjs?v=caf2cd47c3e8';
import {
  SOI_BASIS_META,
  SOI_DEFAULTS,
  applySoiMissingness,
  buildBrainBasis,
  generateSoiDataset,
  reconstructBetaMap,
  runSoiDataAugmentation,
  voxelRmse
} from './soi-math.mjs?v=caf2cd47c3e8';

const section = document.getElementById('soi-missing');

if (section) {
  const {d3, Plot} = window;
  const styles = getComputedStyle(document.documentElement);
  const posteriorColor = styles.getPropertyValue('--posterior').trim() || '#245d5b';
  const priorColor = styles.getPropertyValue('--prior').trim() || '#a34739';
  const evidenceColor = styles.getPropertyValue('--evidence').trim() || '#5e5379';
  const inkColor = styles.getPropertyValue('--ink').trim() || '#24383b';
  const ruleColor = styles.getPropertyValue('--rule').trim() || '#d8d8c8';

  const phiInput = document.getElementById('soi-phi');
  const phiOutput = document.getElementById('soi-phi-value');
  const liveBtn = document.getElementById('soi-live');
  const stepBtn = document.getElementById('soi-step');
  const countOutput = document.getElementById('soi-count');
  const resetBtn = document.getElementById('soi-reset');
  const statusEl = document.getElementById('soi-status');
  const viewRadios = [...section.querySelectorAll('input[name="soi-view"]')];

  const mapsPanel = document.getElementById('soi-maps-view');
  const fpcaPanel = document.getElementById('soi-fpca-view');

  const trueCanvas = document.getElementById('soi-true-canvas');
  const ignCanvas = document.getElementById('soi-ign-canvas');
  const nonCanvas = document.getElementById('soi-non-canvas');
  const trueCap = document.getElementById('soi-true-caption');
  const ignCap = document.getElementById('soi-ign-caption');
  const nonCap = document.getElementById('soi-non-caption');

  const basisCanvases = [0, 1, 2, 3].map(i => document.getElementById(`soi-basis-canvas-${i}`));
  const coefPlotHost = document.getElementById('soi-coef-plot');
  const coefCap = document.getElementById('soi-coef-caption');

  const basis = buildBrainBasis();
  const dataset = generateSoiDataset();
  const trueBeta = [...SOI_DEFAULTS.trueBeta];
  const trueMap = reconstructBetaMap(basis, trueBeta);
  const maxAbsBeta = Math.max(...trueMap.map(Math.abs)) * 1.05;
  const maxAbsBasis = Math.max(...basis.eigenimages.flatMap(vec => vec.map(Math.abs)));
  const totalSweeps = SOI_DEFAULTS.sweeps;

  // Diverging color ramp: rust (--prior) -> warm cream (#f1efe6) -> teal (--posterior)
  const negRamp = d3.interpolateRgb('#f1efe6', '#8d2f22');
  const posRamp = d3.interpolateRgb('#f1efe6', '#164c4a');
  const voxelColor = (val, limit) => {
    const t = Math.max(-1, Math.min(1, val / Math.max(1e-8, limit)));
    return t < 0 ? negRamp(-t) : posRamp(t);
  };

  let currentSim = null;
  let step = 0;
  let stopRun = null;

  const currentView = () => viewRadios.find(r => r.checked)?.value ?? 'maps';

  function drawBrainCanvas(canvas, values, limit, {compact = false} = {}) {
    if (!canvas) return;
    const host = canvas.parentElement;
    const cssSize = Math.max(110, Math.min(compact ? 175 : 270, Math.floor(host.clientWidth || 220)));
    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    canvas.style.width = `${cssSize}px`;
    canvas.style.height = `${cssSize}px`;
    canvas.width = Math.round(cssSize * dpr);
    canvas.height = Math.round(cssSize * dpr);

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssSize, cssSize);

    const pad = compact ? 5 : 8;
    const inner = cssSize - 2 * pad;
    const cell = inner / basis.gridSize;

    // Clean framed 2D image backdrop
    ctx.save();
    ctx.fillStyle = '#f6f5ee';
    ctx.fillRect(pad, pad, inner, inner);
    ctx.restore();

    // Draw each 2D image pixel
    const gap = compact ? 0.35 : 0.6;
    for (let i = 0; i < basis.V; i += 1) {
      const {row, col} = basis.voxels[i];
      const x = pad + col * cell + gap * 0.5;
      const y = pad + row * cell + gap * 0.5;
      const s = Math.max(1, cell - gap);
      ctx.fillStyle = voxelColor(values[i], limit);
      ctx.fillRect(x, y, s, s);
    }

    // Crisp outer frame & subtle quadrant crosshairs
    const cx = pad + inner / 2;
    const cy = pad + inner / 2;
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(36, 56, 59, 0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, pad);
    ctx.lineTo(cx, pad + inner);
    ctx.moveTo(pad, cy);
    ctx.lineTo(pad + inner, cy);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = ruleColor;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(pad, pad, inner, inner);
    ctx.restore();
  }

  function renderCoefChart(ignBeta, nonBeta) {
    if (!coefPlotHost || fpcaPanel.hidden) return;
    const width = coefPlotHost.clientWidth;
    if (!width) return;

    const labels = SOI_BASIS_META.map(m => m.label);
    const groupedRows = [];
    for (let k = 0; k < 4; k += 1) {
      groupedRows.push({x: k + 1 - 0.24, label: labels[k], model: 'True β', value: trueBeta[k]});
      groupedRows.push({x: k + 1, label: labels[k], model: 'Ignorable', value: ignBeta[k]});
      groupedRows.push({x: k + 1 + 0.24, label: labels[k], model: 'Nonignorable', value: nonBeta[k]});
    }

    const groupedChart = createPlot(coefPlotHost, {
      width,
      height: 255,
      marginTop: 28,
      marginBottom: 40,
      marginLeft: 48,
      marginRight: 16,
      x: {
        domain: [0.4, 4.6],
        ticks: [1, 2, 3, 4],
        tickFormat: d => labels[d - 1] ?? '',
        label: null
      },
      y: {domain: [-1.5, 1.5], grid: true, label: null},
      yMath: math(tex`\text{Eigenbasis } \beta_k`),
      marks: [
        Plot.ruleY([0], {stroke: inkColor, strokeOpacity: 0.5}),
        Plot.rectY(groupedRows, {
          x1: d => d.x - 0.1,
          x2: d => d.x + 0.1,
          y1: 0,
          y2: 'value',
          fill: d =>
            d.model === 'True β' ? evidenceColor :
            d.model === 'Ignorable' ? priorColor : posteriorColor,
          fillOpacity: d => (d.model === 'True β' ? 0.38 : 0.88),
          stroke: d => (d.model === 'True β' ? evidenceColor : 'none'),
          strokeWidth: d => (d.model === 'True β' ? 1.6 : 0)
        })
      ]
    });
    coefPlotHost.replaceChildren(groupedChart);
  }

  function stop() {
    if (stopRun) {
      stopRun();
      stopRun = null;
    }
    liveBtn.textContent = 'Run live';
  }

  function rebuildSimulation() {
    stop();
    step = 0;
    const phi = Number(phiInput.value);
    phiOutput.value = phi.toFixed(1);
    const missingness = applySoiMissingness(dataset, phi);
    const da = runSoiDataAugmentation(dataset, missingness);
    currentSim = {phi, missingness, da};
    renderFrame(0);
  }

  function renderFrame(currentStep, blend = null) {
    step = currentStep;
    const {phi, missingness, da} = currentSim;
    const baseIgn = da.ignorable[step];
    const baseNon = da.nonignorable[step];
    const nextIgn = blend ? da.ignorable[Math.min(totalSweeps, step + 1)] : baseIgn;
    const nextNon = blend ? da.nonignorable[Math.min(totalSweeps, step + 1)] : baseNon;
    const frac = blend ?? 0;

    const lerpArr = (a, b) => a.map((v, i) => v + (b[i] - v) * frac);
    const ignBeta = frac > 0 ? lerpArr(baseIgn.meanBeta, nextIgn.meanBeta) : baseIgn.meanBeta;
    const nonBeta = frac > 0 ? lerpArr(baseNon.meanBeta, nextNon.meanBeta) : baseNon.meanBeta;
    const meanPhi = baseNon.meanPhi + (nextNon.meanPhi - baseNon.meanPhi) * frac;

    const ignMap = reconstructBetaMap(basis, ignBeta);
    const nonMap = reconstructBetaMap(basis, nonBeta);
    const ignRmse = voxelRmse(ignMap, trueMap);
    const nonRmse = voxelRmse(nonMap, trueMap);

    countOutput.value = `${step}/${totalSweeps} DA sweeps`;
    stepBtn.disabled = step >= totalSweeps;

    const view = currentView();
    mapsPanel.hidden = view !== 'maps';
    fpcaPanel.hidden = view !== 'fpca';

    if (view === 'maps') {
      drawBrainCanvas(trueCanvas, trueMap, maxAbsBeta);
      drawBrainCanvas(ignCanvas, ignMap, maxAbsBeta);
      drawBrainCanvas(nonCanvas, nonMap, maxAbsBeta);

      trueCap.innerHTML =
        `<div>True ${math(tex`\beta=(-1,\ 1,\ 0,\ 0)`)}</div>` +
        `<div>${basis.V} pixels (24×24) · ${missingness.nMissing}/${dataset.config.n} (${Math.round(missingness.observedRate * 100)}%) missing</div>`;

      const ignWarn = ignRmse > nonRmse * 1.35 && step > 0;
      ignCap.innerHTML =
        `<div>Pixel RMSE ${ignWarn ? `<strong class="missing-bias-warn">${ignRmse.toFixed(4)}</strong>` : `<strong>${ignRmse.toFixed(4)}</strong>`}</div>` +
        `<div>Assumes ${math(tex`\phi=0`)} (ignores MNAR)</div>`;

      const phiHatStr = step === 0 && frac === 0 ? '0.00' : meanPhi.toFixed(2);
      nonCap.innerHTML =
        `<div>Pixel RMSE <strong>${nonRmse.toFixed(4)}</strong></div>` +
        `<div>Estimated ${math(tex`\hat\phi=${phiHatStr}`)} (true ${math(tex`\phi=${phi.toFixed(1)}`)})</div>`;
    } else {
      for (let k = 0; k < 4; k += 1) {
        drawBrainCanvas(basisCanvases[k], basis.eigenimages[k], maxAbsBasis, {compact: true});
      }
      renderCoefChart(ignBeta, nonBeta);
      coefCap.innerHTML =
        `Sweep ${step}/${totalSweeps}: Ignorable RMSE <strong>${ignRmse.toFixed(4)}</strong> · Nonignorable RMSE <strong>${nonRmse.toFixed(4)}</strong> · ${math(tex`\hat\phi=${(step === 0 && frac === 0 ? 0 : meanPhi).toFixed(2)}`)}`;
    }

    if (step === 0 && frac === 0) {
      statusEl.innerHTML =
        phi === 0
          ? `At ${math(tex`\phi=0`)} (MAR), missingness depends only on observed image features ${math(tex`\xi_i`)}, so both models recover the true main-diagonal regions. Click <strong>Run live</strong> to verify.`
          : `At step 0 (complete-case init), MNAR collider bias erases the true main diagonal and lights up false hotspots on the anti-diagonal. Click <strong>Run live</strong> to watch Data Augmentation wipe out the false hotspots and restore the true pattern.`;
    } else if (phi === 0) {
      statusEl.innerHTML =
        `At ${math(tex`\phi=0`)} (MAR), Nonignorable SoI estimates ${math(tex`\hat\phi=${meanPhi.toFixed(2)}`)} and agrees closely with Ignorable SoI—no false hotspots appear.`;
    } else {
      const reduction = Math.max(0, Math.round((1 - nonRmse / Math.max(1e-8, ignRmse)) * 100));
      statusEl.innerHTML =
        `Sweep ${step}/${totalSweeps}: Exponential tilting recovers ${math(tex`\hat\phi=${meanPhi.toFixed(2)}`)} (true ${phi.toFixed(1)}), erases the false anti-diagonal hotspots, and cuts pixel RMSE by <strong>${reduction}%</strong>.`;
    }
  }

  liveBtn.addEventListener('click', () => {
    if (stopRun) {
      stop();
      return;
    }
    if (step >= totalSweeps) {
      renderFrame(0);
    }
    if (reducedMotion.matches) {
      renderFrame(totalSweeps);
      return;
    }
    liveBtn.textContent = 'Stop';
    const startStep = step;
    const msPerSweep = 75;
    let startTime = null;
    let rafId = 0;

    function tick(now) {
      startTime ??= now;
      const progress = Math.min(totalSweeps, startStep + (now - startTime) / msPerSweep);
      if (progress >= totalSweeps) {
        renderFrame(totalSweeps);
        stop();
        return;
      }
      const floorStep = Math.floor(progress);
      renderFrame(floorStep, progress - floorStep);
      rafId = requestAnimationFrame(tick);
    }

    rafId = requestAnimationFrame(tick);
    stopRun = () => cancelAnimationFrame(rafId);
  });

  stepBtn.addEventListener('click', () => {
    stop();
    if (step < totalSweeps) renderFrame(step + 1);
  });

  phiInput.addEventListener('input', rebuildSimulation);

  for (const radio of viewRadios) {
    radio.addEventListener('change', () => renderFrame(step));
  }

  resetBtn.addEventListener('click', () => {
    phiInput.value = String(SOI_DEFAULTS.phi);
    viewRadios[0].checked = true;
    rebuildSimulation();
  });

  observeResize([section], () => {
    if (currentSim) renderFrame(step);
  });

  rebuildSimulation();
}
