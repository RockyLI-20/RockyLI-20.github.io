import {math, tex} from './math.mjs?v=07ed9183e98f';
import {createPlot, observeResize} from './tutorial-ui.mjs?v=07ed9183e98f';
import {
  MISSING_DEFAULTS,
  applyMissingMechanism,
  generateCompleteData
} from './missing-math.mjs?v=07ed9183e98f';

const section = document.getElementById('missing-types');

if (section) {
  const {Plot} = window;
  const styles = getComputedStyle(document.documentElement);
  const posteriorColor = styles.getPropertyValue('--posterior').trim() || '#245d5b';
  const priorColor = styles.getPropertyValue('--prior').trim() || '#a35638';
  const evidenceColor = styles.getPropertyValue('--evidence').trim() || '#58486e';
  const labColor = styles.getPropertyValue('--lab').trim() || '#fcfcfa';
  const ruleColor = styles.getPropertyValue('--rule').trim() || '#d2ddd6';

  const rateInput = document.getElementById('missing-rate');
  const rateOutput = document.getElementById('missing-rate-value');
  const revealInput = document.getElementById('missing-reveal');
  const resetButton = document.getElementById('missing-reset');
  const statusEl = document.getElementById('missing-status');

  const panels = [
    {
      key: 'mcar',
      plotHost: document.getElementById('missing-mcar-plot'),
      captionHost: document.getElementById('missing-mcar-caption')
    },
    {
      key: 'mar',
      plotHost: document.getElementById('missing-mar-plot'),
      captionHost: document.getElementById('missing-mar-caption')
    },
    {
      key: 'mnar',
      plotHost: document.getElementById('missing-mnar-plot'),
      captionHost: document.getElementById('missing-mnar-caption')
    }
  ];

  const dataset = generateCompleteData();
  const [xMin, xMax] = dataset.xDomain;
  const [yMin, yMax] = dataset.yDomain;
  const trueLine = [
    {x: xMin, y: dataset.config.beta0 + dataset.config.beta1 * xMin},
    {x: xMax, y: dataset.config.beta0 + dataset.config.beta1 * xMax}
  ];

  function signed(v) {
    const rounded = Math.abs(v) < 0.005 ? 0 : v;
    return `${rounded >= 0 ? '+' : '−'}${Math.abs(rounded).toFixed(2)}`;
  }

  function biasSpan(value, threshold) {
    const warn = Math.abs(value) >= threshold;
    return warn
      ? `<strong class="missing-bias-warn">${signed(value)}</strong>`
      : `<span>${signed(value)}</span>`;
  }

  function renderPanel(panel, result, reveal) {
    const olsLine = Number.isFinite(result.ols.slope)
      ? [
          {x: xMin, y: result.ols.intercept + result.ols.slope * xMin},
          {x: xMax, y: result.ols.intercept + result.ols.slope * xMax}
        ]
      : [];

    const marks = [
      Plot.ruleY([0], {stroke: ruleColor, strokeOpacity: 0.7}),
      Plot.ruleX([0], {stroke: ruleColor, strokeOpacity: 0.7})
    ];

    if (reveal && result.missing.length > 0) {
      marks.push(
        Plot.dot(result.missing, {
          x: 'x',
          y: 'y',
          r: 3.4,
          fill: labColor,
          stroke: priorColor,
          strokeWidth: 1.4,
          strokeOpacity: 0.85
        })
      );
    }

    marks.push(
      Plot.dot(result.observed, {
        x: 'x',
        y: 'y',
        r: 3.2,
        fill: posteriorColor,
        fillOpacity: 0.76
      }),
      Plot.line(trueLine, {
        x: 'x',
        y: 'y',
        stroke: evidenceColor,
        strokeWidth: 2,
        strokeDasharray: '6,4'
      }),
      Plot.line(olsLine, {
        x: 'x',
        y: 'y',
        stroke: posteriorColor,
        strokeWidth: 2.3
      })
    );

    const chart = createPlot(panel.plotHost, {
      height: 250,
      marginTop: 28,
      marginBottom: 42,
      marginLeft: 42,
      marginRight: 14,
      x: {domain: [xMin, xMax], label: null, nice: false},
      y: {domain: [yMin, yMax], label: null, grid: true, nice: false},
      xMath: math(tex`\text{Covariate } X`),
      yMath: math(tex`\text{Outcome } Y`),
      clip: true,
      marks
    });
    panel.plotHost.replaceChildren(chart);

    const pctMissing = Math.round(result.observedRate * 100);
    const slopeStr = Number.isFinite(result.ols.slope) ? result.ols.slope.toFixed(2) : '—';
    panel.captionHost.innerHTML =
      `<div>Observed ${result.nObserved}/${result.nTotal} (${pctMissing}% missing)</div>` +
      `<div>OLS slope ${slopeStr} (bias ${biasSpan(result.slopeBias, 0.25)}) · Mean ${math(tex`\bar Y`)} bias ${biasSpan(result.meanYBias, 0.35)}</div>`;
  }

  function render() {
    const rate = Number(rateInput.value) / 100;
    const reveal = revealInput.checked;
    rateOutput.value = `${Math.round(rate * 100)}%`;

    for (const panel of panels) {
      const result = applyMissingMechanism(dataset, panel.key, rate);
      renderPanel(panel, result, reveal);
    }

    if (rate === 0) {
      statusEl.innerHTML =
        `0% missing: all three panels show the identical complete sample (${math(tex`n=${dataset.config.n}`)}, full-data OLS slope ${dataset.fullOls.slope.toFixed(2)}) with zero bias.`;
    } else if (!reveal) {
      statusEl.innerHTML =
        `Showing observed cases (${math(tex`R_i=1`)}) only. Notice MAR still tracks the conditional line while shifting ${math(tex`\bar Y`)}, whereas MNAR flattens and lowers both. Check <strong>Reveal hidden values</strong> to inspect each gap.`;
    } else {
      statusEl.innerHTML =
        `Hollow circles expose ${math(tex`Y_{\mathrm{mis}}`)}: MCAR drops uniformly, MAR drops along high ${math(tex`X`)} (vertical pattern), and MNAR drops along high ${math(tex`Y`)} (horizontal ceiling).`;
    }
  }

  rateInput.addEventListener('input', render);
  revealInput.addEventListener('change', render);
  resetButton.addEventListener('click', () => {
    rateInput.value = String(Math.round(MISSING_DEFAULTS.rate * 100));
    revealInput.checked = false;
    render();
  });

  observeResize(panels.map(p => p.plotHost), render);
  render();
}
