import {math, tex} from './math.mjs?v=07ed9183e98f';
import {
  createPlot,
  observeResize,
  playRounds,
  replicateCurves,
  replicationStepMs
} from './tutorial-ui.mjs?v=07ed9183e98f';
import {
  COVMIS_DEFAULTS,
  generateCovMisPool,
  simulateCovMisReplications
} from './covmis-math.mjs?v=07ed9183e98f';

const details = document.getElementById('missing-covariates');

if (details) {
  const {Plot} = window;
  const styles = getComputedStyle(document.documentElement);
  const posteriorColor = styles.getPropertyValue('--posterior').trim() || '#245d5b';
  const priorColor = styles.getPropertyValue('--prior').trim() || '#a34739';
  const evidenceColor = styles.getPropertyValue('--evidence').trim() || '#5e5379';
  const labColor = styles.getPropertyValue('--lab').trim() || '#fffefa';
  const ruleColor = styles.getPropertyValue('--rule').trim() || '#d8d8c8';

  const rateInput = document.getElementById('covmis-rate');
  const rateOutput = document.getElementById('covmis-rate-value');
  const rhoInput = document.getElementById('covmis-rho');
  const rhoOutput = document.getElementById('covmis-rho-value');
  const repsInput = document.getElementById('covmis-replications');
  const repsOutput = document.getElementById('covmis-replications-value');
  const baselineRadios = [...details.querySelectorAll('input[name="covmis-baseline"]')];
  const truthToggle = document.getElementById('covmis-show-truth');
  const liveBtn = document.getElementById('covmis-live');
  const stepBtn = document.getElementById('covmis-step');
  const countOutput = document.getElementById('covmis-count');
  const resetBtn = document.getElementById('covmis-reset');
  const statusEl = document.getElementById('covmis-status');

  const leftTitle = document.getElementById('covmis-left-title');
  const leftFormula = document.getElementById('covmis-left-formula');
  const leftPlotHost = document.getElementById('covmis-left-plot');
  const leftCaption = document.getElementById('covmis-left-caption');
  const rightPlotHost = document.getElementById('covmis-right-plot');
  const rightCaption = document.getElementById('covmis-right-caption');

  const pool = generateCovMisPool();

  let sim = null;
  let round = 0;
  let stopRun = null;
  let paintLeft = null;
  let paintRight = null;

  const currentBaseline = () => baselineRadios.find(r => r.checked)?.value ?? 'cc';

  function signed(v) {
    const r = Math.abs(v) < 0.005 ? 0 : v;
    return `${r >= 0 ? '+' : '−'}${Math.abs(r).toFixed(2)}`;
  }

  function biasSpan(bias, threshold = 0.25) {
    return Math.abs(bias) >= threshold
      ? `<strong class="missing-bias-warn">${signed(bias)}</strong>`
      : `<span>${signed(bias)}</span>`;
  }

  function stop() {
    if (stopRun) {
      stopRun();
      stopRun = null;
    }
    liveBtn.textContent = 'Run live';
  }

  function buildSimulation() {
    stop();
    round = 0;
    const rate = Number(rateInput.value) / 100;
    const rho = Number(rhoInput.value);
    const replications = Number(repsInput.value);
    rateOutput.value = `${Math.round(rate * 100)}%`;
    rhoOutput.value = rho.toFixed(1);
    repsOutput.value = String(replications);

    sim = simulateCovMisReplications(pool, {rate, rho, replications});
    drawCharts();
  }

  function drawCharts() {
    if (!sim) return;
    const {display, fits, config} = sim;
    const {data, bayes} = display;
    const {rows, observedIdx, missingIdx, xDomain, yDomain, meanX1Obs} = data;
    const [xMin, xMax] = xDomain;
    const baseline = currentBaseline();
    const showTruth = truthToggle.checked;

    leftTitle.textContent = baseline === 'cc' ? 'Complete-case OLS' : 'Mean imputation OLS';
    leftFormula.innerHTML = baseline === 'cc'
      ? `Drops all ${missingIdx.length} rows with missing ${math(tex`X_1`)} (rug ticks on ${math(tex`Y`)}-axis)`
      : `Replaces missing ${math(tex`X_1`)} with ${math(tex`\bar X_{1,\mathrm{obs}}=${meanX1Obs.toFixed(2)}`)} (vertical wall)`;

    if (!details.open || !leftPlotHost.clientWidth || !rightPlotHost.clientWidth) {
      paintLeft = null;
      paintRight = null;
      updateReadouts(round);
      return;
    }

    const observedPts = observedIdx.map(i => rows[i]);
    const trueLine = [
      {x: xMin, y: config.beta0 + config.beta1 * xMin},
      {x: xMax, y: config.beta0 + config.beta1 * xMax}
    ];
    const lineFrom = ({intercept, slope}) => [
      {x: xMin, y: intercept + slope * xMin},
      {x: xMax, y: intercept + slope * xMax}
    ];

    // --- Left Card: Naive baseline (Complete-case OLS or Mean imputation) ---
    const leftMarks = [
      Plot.ruleY([0], {stroke: ruleColor, strokeOpacity: 0.7}),
      Plot.ruleX([0], {stroke: ruleColor, strokeOpacity: 0.7})
    ];

    if (missingIdx.length > 0) {
      if (baseline === 'cc') {
        const rugSegments = missingIdx.map(i => ({x1: xMin, x2: xMin + 0.28, y: rows[i].y}));
        leftMarks.push(
          Plot.link(rugSegments, {
            x1: 'x1', y1: 'y', x2: 'x2', y2: 'y',
            stroke: priorColor, strokeWidth: 1.5, strokeOpacity: 0.68
          })
        );
      } else {
        const wallPts = missingIdx.map(i => ({x: meanX1Obs, y: rows[i].y}));
        leftMarks.push(
          Plot.ruleX([meanX1Obs], {stroke: priorColor, strokeOpacity: 0.4, strokeDasharray: '4,4'}),
          Plot.dot(wallPts, {
            x: 'x', y: 'y', r: 3.1, fill: labColor,
            stroke: priorColor, strokeWidth: 1.3, strokeOpacity: 0.8
          })
        );
      }
      if (showTruth) {
        leftMarks.push(
          Plot.dot(missingIdx.map(i => rows[i]), {
            x: 'x1', y: 'y', r: 2.5, fill: evidenceColor, fillOpacity: 0.45
          })
        );
      }
    }

    leftMarks.push(
      Plot.dot(observedPts, {
        x: 'x1', y: 'y', r: 2.9, fill: posteriorColor, fillOpacity: 0.55
      }),
      Plot.line(trueLine, {
        x: 'x', y: 'y', stroke: evidenceColor, strokeWidth: 2.2, strokeDasharray: '6,4'
      })
    );

    const leftChart = createPlot(leftPlotHost, {
      height: 265,
      marginTop: 28,
      marginBottom: 42,
      marginLeft: 44,
      marginRight: 14,
      x: {domain: xDomain, label: null, nice: false},
      y: {domain: yDomain, label: null, grid: true, nice: false},
      xMath: math(tex`\text{Covariate } X_1`),
      yMath: math(tex`\text{Observed outcome } Y`),
      clip: true,
      marks: leftMarks
    });
    leftPlotHost.replaceChildren(leftChart);
    const leftCurves = fits.map(f => lineFrom(baseline === 'cc' ? f.cc : f.mean));
    paintLeft = replicateCurves(leftChart, leftCurves, priorColor);

    // --- Right Card: Bayesian Joint Model + horizontal 95% credible bars on X_{1,mis} ---
    const rightMarks = [
      Plot.ruleY([0], {stroke: ruleColor, strokeOpacity: 0.7}),
      Plot.ruleX([0], {stroke: ruleColor, strokeOpacity: 0.7})
    ];

    if (bayes.imputed.length > 0) {
      rightMarks.push(
        Plot.link(bayes.imputed, {
          x1: 'xLo', y1: 'y', x2: 'xHi', y2: 'y',
          stroke: priorColor, strokeWidth: 1.35, strokeOpacity: 0.34
        })
      );
      if (showTruth) {
        rightMarks.push(
          Plot.dot(bayes.imputed, {
            x: 'xTrue', y: 'y', r: 2.5, fill: evidenceColor, fillOpacity: 0.52
          })
        );
      }
      rightMarks.push(
        Plot.dot(bayes.imputed, {
          x: 'xMean', y: 'y', r: 3.1, fill: labColor,
          stroke: priorColor, strokeWidth: 1.35, strokeOpacity: 0.85
        })
      );
    }

    rightMarks.push(
      Plot.dot(observedPts, {
        x: 'x1', y: 'y', r: 2.9, fill: posteriorColor, fillOpacity: 0.55
      }),
      Plot.line(trueLine, {
        x: 'x', y: 'y', stroke: evidenceColor, strokeWidth: 2.2, strokeDasharray: '6,4'
      })
    );

    const rightChart = createPlot(rightPlotHost, {
      height: 265,
      marginTop: 28,
      marginBottom: 42,
      marginLeft: 44,
      marginRight: 14,
      x: {domain: xDomain, label: null, nice: false},
      y: {domain: yDomain, label: null, grid: true, nice: false},
      xMath: math(tex`\text{Covariate } X_1`),
      yMath: math(tex`\text{Observed outcome } Y`),
      clip: true,
      marks: rightMarks
    });
    rightPlotHost.replaceChildren(rightChart);
    const rightCurves = fits.map(f => lineFrom(f.bayes));
    paintRight = replicateCurves(rightChart, rightCurves, posteriorColor);

    paintRound(round);
  }

  function updateReadouts(current) {
    const {display, fits, config} = sim;
    const total = fits.length;
    const baseline = currentBaseline();
    countOutput.value = `${current}/${total} replications`;
    stepBtn.disabled = current >= total;

    const ciWidth0 = display.bayes.meanCiWidth;
    if (current === 0) {
      leftCaption.innerHTML = 'True line shown. Click Run live or Step once to stack fitted replications.';
      rightCaption.innerHTML = display.data.nMissing === 0
        ? '0% missing: no imputation needed. Click Run live to stack fitted replications.'
        : `Horizontal bars show 95% posterior CI on ${math(tex`X_{1,\mathrm{mis}}`)} (mean width <strong>${ciWidth0.toFixed(2)}</strong>).`;
      statusEl.innerHTML = display.data.nMissing === 0
        ? `At 0% missingness, both models use the exact same complete data (${math(tex`n=${config.n}`)}) and produce identical curves.`
        : `Drag ${math(tex`\rho`)} to watch the horizontal 95% CIs shrink, then click <strong>Run live</strong> to stack ${total} fitted replications side by side.`;
      return;
    }

    const shown = fits.slice(0, current);
    const avg = fn => shown.reduce((s, f) => s + fn(f), 0) / shown.length;
    const leftSlope = avg(f => (baseline === 'cc' ? f.cc.slope : f.mean.slope));
    const leftInt = avg(f => (baseline === 'cc' ? f.cc.intercept : f.mean.intercept));
    const bayesSlope = avg(f => f.bayes.slope);
    const bayesInt = avg(f => f.bayes.intercept);
    const meanCi = avg(f => f.bayes.meanCiWidth);
    const meanImpRmse = avg(f => f.bayes.impRmse);

    const leftSlopeBias = leftSlope - config.beta1;
    const leftIntBias = leftInt - config.beta0;
    const bayesSlopeBias = bayesSlope - config.beta1;

    leftCaption.innerHTML =
      `Mean slope ${math(tex`\hat\beta_1=${leftSlope.toFixed(2)}`)} (bias ${biasSpan(leftSlopeBias)}) · Intercept bias ${biasSpan(leftIntBias, 0.35)}`;

    rightCaption.innerHTML = display.data.nMissing === 0
      ? `Mean slope ${math(tex`\hat\beta_1=${bayesSlope.toFixed(2)}`)} (bias ${biasSpan(bayesSlopeBias)}) · 0% missing`
      : `Mean slope ${math(tex`\hat\beta_1=${bayesSlope.toFixed(2)}`)} (bias ${biasSpan(bayesSlopeBias)}) · Mean 95% CI width ${meanCi.toFixed(2)}`;

    if (display.data.nMissing === 0) {
      statusEl.innerHTML =
        `Across ${current} replications with 0% missingness, both models are unbiased (${math(tex`\hat\beta_1=${bayesSlope.toFixed(2)}`)}).`;
    } else {
      const baseLabel = baseline === 'cc' ? 'Complete-case' : 'Mean imputation';
      statusEl.innerHTML =
        `Across ${current} replications: ${baseLabel} slope bias ${biasSpan(leftSlopeBias)} vs Bayesian Joint Model ${biasSpan(bayesSlopeBias)} (imputation RMSE ${meanImpRmse.toFixed(2)}).`;
    }
  }

  function paintRound(current) {
    round = current;
    paintLeft?.(round);
    paintRight?.(round);
    updateReadouts(round);
  }

  liveBtn.addEventListener('click', () => {
    if (stopRun) {
      stop();
      return;
    }
    if (!sim) return;
    const total = sim.fits.length;
    if (round >= total) {
      round = 0;
      drawCharts();
    }
    liveBtn.textContent = 'Stop';
    stopRun = playRounds(total, replicationStepMs(total), paintRound, stop, round);
  });

  stepBtn.addEventListener('click', () => {
    stop();
    if (sim && round < sim.fits.length) paintRound(round + 1);
  });

  rateInput.addEventListener('input', buildSimulation);
  rhoInput.addEventListener('input', buildSimulation);
  repsInput.addEventListener('input', buildSimulation);
  for (const radio of baselineRadios) radio.addEventListener('change', drawCharts);
  truthToggle.addEventListener('change', drawCharts);

  resetBtn.addEventListener('click', () => {
    rateInput.value = String(Math.round(COVMIS_DEFAULTS.rate * 100));
    rhoInput.value = String(COVMIS_DEFAULTS.rho);
    repsInput.value = String(COVMIS_DEFAULTS.replications);
    baselineRadios[0].checked = true;
    truthToggle.checked = false;
    buildSimulation();
  });

  details.addEventListener('toggle', () => {
    if (details.open) drawCharts();
    else stop();
  });

  observeResize([leftPlotHost, rightPlotHost], () => {
    if (details.open && sim) drawCharts();
  });

  buildSimulation();
}
