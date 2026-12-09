import {betaMath, math} from './math.mjs?v=80707faa0a4e';
import {currentResponseRate, powerPriorPosterior} from './power-prior-math.mjs?v=80707faa0a4e';
import {createPlot, observeResize} from './tutorial-ui.mjs?v=80707faa0a4e';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const lab = byId('power-prior');
const discount = byId('power-prior-discount');
const host = byId('power-prior-plot');
const theme = getComputedStyle(lab);
const posteriorColor = theme.getPropertyValue('--posterior').trim();
const baselineColor = theme.getPropertyValue('--evidence').trim();
const estimateColor = theme.getPropertyValue('--muted').trim();
const shape = d3.format('.1~f');
const baseline = powerPriorPosterior(0);
const full = powerPriorPosterior(1);
const peak = full.density((full.a - 1) / (full.a + full.b - 2));
const baselineWidth = baseline.interval[1] - baseline.interval[0];
const xLabel = 'Response probability, ' + math('\\theta');

const curve = (density, min, max) => d3.range(161).map(i => {
  const x = min + (max - min) * i / 160;
  return {x, y: density(x)};
});
const baselineCurve = curve(baseline.density, 0, 1);

function render() {
  const weight = discount.valueAsNumber;
  const posterior = powerPriorPosterior(weight);
  const {a, b, mean, borrowed, interval: [lo, hi], density} = posterior;
  const narrower = 100 * (1 - (hi - lo) / baselineWidth);
  const meanShift = 100 * (baseline.mean - mean);
  const currentGap = 100 * (currentResponseRate - mean);
  const intervalText = `[${lo.toFixed(3)}, ${hi.toFixed(3)}]`;
  const width = host.clientWidth;
  const height = 272;

  byId('power-prior-discount-value').value = weight.toFixed(2);
  byId('power-prior-borrowed').value = `${borrowed.toFixed(0)} of 40 patients`;
  byId('power-prior-distribution').innerHTML = betaMath(shape(a), shape(b));
  byId('power-prior-mean').value = mean.toFixed(3);
  byId('power-prior-hpd').innerHTML = math(intervalText);
  byId('power-prior-conclusion').innerHTML = weight === 0
    ? `At ${math('a=0')}, the posterior combines the baseline prior with the current study. Its mean is ${currentGap.toFixed(1)} percentage points below the observed rate.`
    : `At ${math('a=' + weight.toFixed(2))}, the 95% HPD interval is about ${narrower.toFixed(0)}% shorter and the posterior mean is ${meanShift.toFixed(1)} percentage points lower than with no borrowing. The mean is ${currentGap.toFixed(1)} points below the current study’s observed rate.`;

  const plot = createPlot(host, {
    width, height, marginLeft: 42, marginRight: 14, marginTop: 24, marginBottom: 39,
    ariaLabel: `Posterior density at a equals ${weight}, with 95% HPD ${intervalText}, the no-borrowing posterior, and the current study estimate`,
    x: {domain: [0, 1], label: null, ticks: width < 360 ? 4 : 7},
    xMath: xLabel,
    y: {domain: [0, peak * 1.1], label: 'Density', grid: true, ticks: 4},
    marks: [
      Plot.areaY(curve(density, lo, hi), {x: 'x', y: 'y', fill: posteriorColor, fillOpacity: 0.25}),
      Plot.ruleX([currentResponseRate], {stroke: estimateColor, strokeDasharray: '2 4', strokeWidth: 1.4}),
      Plot.lineY(curve(density, 0, 1), {x: 'x', y: 'y', stroke: posteriorColor, strokeWidth: 2.3}),
      Plot.lineY(baselineCurve, {x: 'x', y: 'y', stroke: baselineColor, strokeDasharray: '6 4', strokeWidth: 1.8})
    ]
  });
  host.replaceChildren(plot);
}

function renderIfOpen() {
  if (lab.open) render();
}

discount.addEventListener('input', renderIfOpen);
byId('power-prior-reset').addEventListener('click', () => {
  discount.value = discount.defaultValue;
  renderIfOpen();
});
lab.addEventListener('toggle', renderIfOpen);
observeResize(host, renderIfOpen);
renderIfOpen();
