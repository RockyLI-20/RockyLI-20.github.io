import {normalDensity} from './bayes-math.mjs?v=cac5f4cf0ba4';
import {fitBayesianOls, fitGaussianProcess, normalHellingerDistance, noiseSd, trueMean} from './gpr-math.mjs?v=cac5f4cf0ba4';
import {axisMath, math} from './math.mjs?v=cac5f4cf0ba4';
import {reducedMotion} from './tutorial-ui.mjs?v=cac5f4cf0ba4';

const {d3, Plot} = window;
const byId = suffix => document.getElementById('gpr-' + suffix);
const lab = document.getElementById('gaussian-process');
const probe = byId('input');
const live = byId('live');
const trainingSize = 100;
const testSize = 50;
const stepMs = 60;
const xLabel = math('x');
const styles = getComputedStyle(lab);
const priorColor = styles.getPropertyValue('--prior').trim();
const fittedColor = styles.getPropertyValue('--posterior').trim();
const truthColor = styles.getPropertyValue('--evidence').trim();
const ink = styles.getPropertyValue('--ink').trim();
const intervalZ = 1.959963984540054;
const predictorDomain = [-4, 4];
const outcomeDomain = [-10, 10];
const outcomeGrid = d3.range(-10, 10.01, 0.1);
const fitModels = data => ({ols: fitBayesianOls(data), gp: fitGaussianProcess(data)});
const initialFit = fitModels([]);
const format = d3.format('.2f');
const random = d3.randomLcg(620603);
const sampleX = d3.randomUniform.source(random)(...predictorDomain);
const sampleError = d3.randomNormal.source(random)(0, noiseSd);
const drawObservation = () => ({x: sampleX(), error: sampleError()});
const training = Array.from({length: trainingSize}, () => {
  const {x, error} = drawObservation();
  return {x, y: trueMean(x) + error};
});
const testSeeds = Array.from({length: testSize}, drawObservation);

let fit = initialFit;
let fullFit;
let count = 0;
let frame = 0;
let nextStep;
let densityCharts;

function makeDensityChart(host, name) {
  const width = host.clientWidth;
  const chart = Plot.plot({
    width, height: 210, marginLeft: 44, marginRight: 20, marginTop: 25, marginBottom: 37,
    style: {background: 'transparent', fontFamily: 'inherit', fontSize: 12},
    ariaLabel: name + ' predictive density for a new outcome at the chosen input',
    x: {domain: outcomeDomain, label: 'New outcome'},
    y: {domain: [0, 0.43], grid: true, label: 'Density'},
    marks: [Plot.ruleY([0])]
  });
  host.replaceChildren(chart);
  const x = chart.scale('x').apply;
  const y = chart.scale('y').apply;
  const path = d3.line().x(point => x(point[0])).y(point => y(point[1]));
  const curve = density => path(outcomeGrid.map(value => [value, density(value)]));
  const layer = d3.select(chart).append('g').attr('fill', 'none');
  const truthPath = layer.append('path').attr('stroke', truthColor).attr('stroke-width', 2.2)
    .attr('stroke-dasharray', '2 3');
  const priorPath = layer.append('path').attr('stroke', priorColor).attr('stroke-width', 2)
    .attr('stroke-dasharray', '7 4');
  const fittedPath = layer.append('path').attr('stroke', fittedColor).attr('stroke-width', 2.5);
  return (actual, prior, predicted, animate) => {
    truthPath.attr('d', curve(actual));
    priorPath.attr('d', curve(normalDensity(prior.mean, Math.sqrt(prior.variance))));
    fittedPath.interrupt();
    const shape = predicted && curve(normalDensity(predicted.mean, Math.sqrt(predicted.variance)));
    if (shape && animate && fittedPath.attr('d')) fittedPath.transition().duration(stepMs).ease(d3.easeLinear).attr('d', shape);
    else fittedPath.attr('d', shape);
  };
}

function renderDensities(animate = false) {
  const x = probe.valueAsNumber;
  const actual = {mean: trueMean(x), variance: noiseSd ** 2};
  const actualDensity = normalDensity(actual.mean, noiseSd);
  const ols = fit.ols.predict(x);
  const gp = fit.gp.predict(x);
  densityCharts[0](actualDensity, initialFit.ols.predict(x), count ? ols : null, animate);
  densityCharts[1](actualDensity, initialFit.gp.predict(x), count ? gp : null, animate);
  byId('input-value').value = x.toFixed(1);
  byId('count').value = `${count} / ${trainingSize}`;
  byId('ols-distance').value = count ? format(normalHellingerDistance(actual, ols)) : '—';
  byId('gp-distance').value = count ? format(normalHellingerDistance(actual, gp)) : '—';
}

function fitThrough(n) {
  count = n;
  fit = n ? fitModels(training.slice(0, n)) : initialFit;
}

function stop() {
  cancelAnimationFrame(frame);
  frame = 0;
  live.textContent = count === trainingSize ? 'Run again' : count ? 'Resume' : 'Run live';
}

function finish() {
  count = trainingSize;
  fit = fullFit;
  stop();
  renderDensities();
}

function tick(now) {
  if (now >= nextStep) {
    if (count === trainingSize - 1) {
      finish();
      return;
    }
    fitThrough(count + 1);
    renderDensities(true);
    nextStep = now + stepMs;
  }
  frame = requestAnimationFrame(tick);
}

function reset() {
  fitThrough(0);
  stop();
  renderDensities();
}

function drawTest(host, name, predictions, test, truth, xDomain, yDomain) {
  const width = host.clientWidth;
  const height = 260;
  const chart = Plot.plot({
    ariaLabel: name + ' predictions and predictive intervals with 50 observed test outcomes',
    width, height, marginLeft: 38, marginRight: 14, marginTop: 25, marginBottom: 38,
    style: {background: 'transparent', fontFamily: 'inherit', fontSize: 12},
    x: {domain: xDomain, label: null},
    y: {domain: yDomain, grid: true, label: null},
    marks: [
      Plot.areaY(predictions, {x: 'x', y1: 'lower', y2: 'upper', fill: fittedColor, fillOpacity: .15}),
      Plot.lineY(truth, {x: 'x', y: 'y', stroke: truthColor, strokeDasharray: '2 3', strokeWidth: 2}),
      Plot.dot(test, {x: 'x', y: 'y', fill: ink, fillOpacity: .67, r: 2.3}),
      Plot.lineY(predictions, {x: 'x', y: 'mean', stroke: fittedColor, strokeWidth: 2.5})
    ]
  });
  axisMath(chart, '↑ Outcome', {x: 4, width: width - 8});
  axisMath(chart, xLabel + ' →', {x: 4, y: height - 22, width: width - 20, align: 'right'});
  host.replaceChildren(chart);
}

function renderTest() {
  fullFit ??= fitModels(training);
  const probeX = probe.valueAsNumber;
  const xDomain = [Math.max(predictorDomain[0], probeX - 1), Math.min(predictorDomain[1], probeX + 1)];
  const inputAt = d3.interpolateNumber(...xDomain);
  // Reuse the same quantiles and noise in both models and at every slider position.
  const test = testSeeds.map(({x, error}) => {
    const input = inputAt((x - predictorDomain[0]) / (predictorDomain[1] - predictorDomain[0]));
    return {x: input, y: trueMean(input) + error};
  });
  const predictorGrid = d3.quantize(inputAt, 81);
  const truth = predictorGrid.map(x => ({x, y: trueMean(x)}));
  const summaries = Object.entries(fullFit).map(([id, model]) => {
    const intervalAt = x => {
      const {mean, variance} = model.predict(x);
      const radius = intervalZ * Math.sqrt(variance);
      return {x, mean, lower: mean - radius, upper: mean + radius};
    };
    const intervals = test.map(({x}) => intervalAt(x));
    const rmse = Math.sqrt(d3.mean(test, ({y}, i) => (y - intervals[i].mean) ** 2));
    const covered = d3.sum(test, ({y}, i) => Number(y >= intervals[i].lower && y <= intervals[i].upper));
    byId(id + '-score').textContent = `Test RMSE ${format(rmse)} · 95% interval covered ${covered} / ${testSize} outcomes`;
    return {rmse, curve: predictorGrid.map(intervalAt)};
  });
  const [ols, gp] = summaries;
  const curves = [...ols.curve, ...gp.curve];
  const outcomes = test.map(({y}) => y);
  const yDomain = [
    Math.floor(Math.min(d3.min(outcomes), d3.min(truth, d => d.y), d3.min(curves, d => d.lower))),
    Math.ceil(Math.max(d3.max(outcomes), d3.max(truth, d => d.y), d3.max(curves, d => d.upper)))
  ];
  drawTest(byId('ols-test'), 'Bayesian OLS', ols.curve, test, truth, xDomain, yDomain);
  drawTest(byId('gp-test'), 'Gaussian Process Regression', gp.curve, test, truth, xDomain, yDomain);
  const better = gp.rmse < ols.rmse ? 'GPR' : 'Bayesian OLS';
  byId('test-insight').textContent =
    `${better} has lower RMSE in this input range.`;
}

function render() {
  densityCharts = [
    makeDensityChart(byId('ols-density'), 'Bayesian OLS'),
    makeDensityChart(byId('gp-density'), 'Gaussian Process Regression')
  ];
  renderDensities();
  renderTest();
}

probe.addEventListener('input', () => {
  renderDensities();
  renderTest();
});
live.addEventListener('click', () => {
  if (frame) {
    stop();
    renderDensities();
    return;
  }
  if (count === trainingSize) reset();
  if (reducedMotion.matches) {
    finish();
    return;
  }
  live.textContent = 'Pause';
  nextStep = 0;
  frame = requestAnimationFrame(tick);
});
reducedMotion.addEventListener('change', () => {
  if (reducedMotion.matches && frame) finish();
});
byId('reset').addEventListener('click', () => {
  probe.value = probe.defaultValue;
  reset();
  renderTest();
});
lab.addEventListener('toggle', () => {
  if (lab.open) render();
  else stop();
});
window.addEventListener('resize', () => {
  if (lab.open) render();
});
if (lab.open) render();
