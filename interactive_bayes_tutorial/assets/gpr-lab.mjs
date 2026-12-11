import {math} from './math.mjs?v=b2dea509b014';
import {createPlot, observeResize, playRounds, replicateCurves, replicationStepMs} from './tutorial-ui.mjs?v=b2dea509b014';

const {d3, Plot} = window;
const byId = suffix => document.getElementById('gpr-' + suffix);
const lab = document.getElementById('gaussian-process');
const beta = byId('beta');
const replications = byId('replications');
const live = byId('live');
const step = byId('step');
const insight = byId('test-insight');
const testSize = 25;
const xDomain = [-4, 4];
const xLabel = `Predictor ${math('x')}`;
const yLabel = `Outcome ${math('y')}`;
const styles = getComputedStyle(lab);
const fittedColor = styles.getPropertyValue('--posterior').trim();
const truthColor = styles.getPropertyValue('--evidence').trim();
const ink = styles.getPropertyValue('--ink').trim();
const format = d3.format('.2f');
const models = [
  {id: 'ols', name: 'Bayesian OLS'},
  {id: 'gp', name: 'Gaussian Process Regression'}
];
const workerUrl = new URL('./gpr-worker.mjs', import.meta.url);
workerUrl.search = new URL(import.meta.url).search;
const worker = new Worker(workerUrl, {type: 'module'});

let charts;
let round = 0;
let run;
let painters = [];
let revision = 0;
let nextFit;
let fitting = false;

function drawModel({id, name}, index) {
  const {test, truth, yDomain, fits} = charts;
  const host = byId(id + '-test');
  const width = host.clientWidth;
  const height = 275;
  const chart = createPlot(host, {
    ariaLabel: `${name} with ${testSize} fixed test points, the true mean and fitted means across replications`,
    width, height, marginLeft: 40, marginRight: 15, marginTop: 24, marginBottom: 45,
    x: {domain: xDomain, label: null},
    y: {domain: yDomain, grid: true, label: null},
    xMath: xLabel, yMath: yLabel,
    marks: [
      Plot.ruleY([0], {stroke: '#87928a'}),
      Plot.lineY(truth, {x: 'x', y: 'y', stroke: truthColor, strokeWidth: 2.2}),
      Plot.dot(test, {
        x: 'x', y: 'y', r: 3, fill: ink, fillOpacity: 0.42,
        title: ({x, y}) => `Predictor ${format(x)}, outcome ${format(y)}`
      })
    ]
  });
  host.replaceChildren(chart);
  return replicateCurves(chart, fits[index].map(fit => fit.predictions), fittedColor);
}

function draw() {
  if (!lab.open || !charts) return;
  painters = models.map(drawModel);
  paintRound(round);
}

function report({id}, index) {
  const readout = byId(id + '-score');
  if (!round) {
    readout.textContent = 'Mean test RMSE —';
    return;
  }
  const series = charts.fits[index];
  const meanRmse = d3.mean(series.slice(0, round), fit => fit.rmse);
  const {rmse, se, covered} = series[round - 1];
  readout.innerHTML =
    `<strong>Mean test RMSE: ${format(meanRmse)}</strong> · Latest ${format(rmse)} ± ${format(se)} SE · Latest 95% coverage ${covered}/${testSize}`;
}

function paintRound(count) {
  round = count;
  const total = charts.fits[0].length;
  for (const paint of painters) paint(round);
  models.forEach(report);
  byId('count').value = `${round}/${total} replications`;
  step.disabled = round === total;
  insight.textContent = round === total
    ? 'Mean test RMSE averages the error scores of the displayed fits. The spread of the curves shows how the fits vary across training samples.'
    : '';
}

function stop() {
  run?.();
  run = undefined;
  live.textContent = 'Run live';
}

function requestFit() {
  if (fitting || !nextFit) return;
  fitting = true;
  worker.postMessage(nextFit);
  nextFit = undefined;
}

function scheduleFit() {
  stop();
  live.disabled = step.disabled = true;
  const trueBeta = beta.valueAsNumber;
  const total = replications.valueAsNumber;
  byId('beta-value').value = format(trueBeta);
  byId('replications-value').value = total;
  byId('count').value = `0/${total} replications`;
  insight.textContent = `Fitting both models across ${total} replications…`;
  nextFit = {id: ++revision, beta: trueBeta, replications: total};
  requestFit();
}

worker.onmessage = ({data}) => {
  fitting = false;
  if (data.id === revision) {
    if (data.error) {
      charts = undefined;
      for (const {id} of models) {
        byId(id + '-test').replaceChildren();
        byId(id + '-score').replaceChildren();
      }
      insight.textContent = 'A replication could not be fitted. Try changing the settings or resetting.';
    } else {
      charts = data;
      round = 0;
      if (lab.open) draw();
      stop();
      live.disabled = charts.fits[0].length === 0;
    }
  }
  requestFit();
};
worker.onerror = () => { insight.textContent = 'The simulation could not start. Try reloading the page.'; };

live.addEventListener('click', () => {
  if (run) {
    stop();
    return;
  }
  const total = charts.fits[0].length;
  if (round === total) {
    round = 0;
    draw();
  }
  live.textContent = 'Stop';
  run = playRounds(total, replicationStepMs(total), paintRound, stop, round);
});
step.addEventListener('click', () => {
  paintRound(round + 1);
  stop();
});
byId('reset').addEventListener('click', () => {
  beta.value = beta.defaultValue;
  replications.value = replications.defaultValue;
  scheduleFit();
});
for (const input of [beta, replications]) input.addEventListener('input', scheduleFit);
lab.addEventListener('toggle', () => {
  if (!lab.open) stop();
  else if (!fitting) {
    if (charts) draw();
    else scheduleFit();
  }
});
observeResize(lab, () => {
  if (lab.open && charts && !fitting) draw();
});
if (lab.open) scheduleFit();
