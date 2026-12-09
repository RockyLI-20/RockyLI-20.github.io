import {createPlot, observeResize, playRounds} from './tutorial-ui.mjs?v=f5b5d6c1eecc';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const styles = getComputedStyle(byId('glmm'));
const trueColor = styles.getPropertyValue('--evidence').trim();
const fittedColor = styles.getPropertyValue('--posterior').trim();
const labColor = styles.getPropertyValue('--lab').trim();
const tau = byId('glmm-tau');
const replications = byId('glmm-replications');
const comparison = byId('glmm-comparison');
const live = byId('glmm-live');
const step = byId('glmm-step');
const defaultSeed = 6206;
const trueSlope = 1.0;
const format = d3.format('.3~g');
const labels = {glm: 'Poisson GLM', glmm: 'Poisson GLMM'};

let simulation;
let round;
let run;
let revision = 0;
let nextFit;
let fitting = false;
const workerUrl = new URL('./glmm-worker.mjs', import.meta.url);
workerUrl.search = new URL(import.meta.url).search;
const worker = new Worker(workerUrl, {type: 'module'});

function draw() {
  if (!simulation) return;
  const {steps, domain, initial, fits} = simulation;
  const predictions = steps[round - 1]?.points ?? [];
  const points = round ? predictions : initial;
  const completed = round ? fits.slice(0, round) : [];
  const dotOpacity = completed.length ? Math.max(0.14, Math.min(0.32, 4.5 / completed.length)) : 0.25;
  for (const [model, name] of Object.entries(labels)) {
    const host = byId(`glmm-${model}-plot`);
    const cloud = completed.flatMap((fit, idx) =>
      initial.map((row, j) => ({label: row.label, value: fit[model][j], idx}))
    );
    host.replaceChildren(createPlot(host, {
      ariaLabel: `${name}: true means and prediction averages and ranges after ${round} simulations for five groups`,
      width: host.clientWidth, height: 225, marginLeft: 115, marginRight: 22, marginTop: 12, marginBottom: 46,
      x: {domain, nice: true, grid: true, ticks: 5, label: 'Mean count'},
      y: {domain: points.map(row => row.label), label: null},
      marks: [
        Plot.ruleY(predictions, {y: 'label', x1: row => row[model].min, x2: row => row[model].max,
          stroke: fittedColor, strokeOpacity: 0.28, strokeWidth: 6, strokeLinecap: 'round'}),
        ...(cloud.length ? [
          Plot.dot(cloud, {y: 'label', x: 'value', r: 2.6, fill: fittedColor, fillOpacity: dotOpacity})
        ] : []),
        Plot.dot(predictions, {y: 'label', x: row => row[model].mean, fill: fittedColor, stroke: labColor, strokeWidth: 1.4, r: 4.5,
          title: row => `${row.label} · Mean prediction ${format(row[model].mean)} · Min–max ${format(row[model].min)}–${format(row[model].max)}`}),
        Plot.dot(points, {y: 'label', x: 'truth', fill: labColor, stroke: trueColor, strokeWidth: 2, r: 5.5,
          title: row => `${row.label} · True mean ${format(row.truth)}`})
      ]
    }));
  }
}

function renderRound(current) {
  round = current;
  const {steps} = simulation;
  byId('glmm-count').value = `${round}/${steps.length} replications`;
  step.disabled = round === steps.length;
  draw();
  if (!round) {
    for (const model of Object.keys(labels)) byId(`glmm-${model}-score`).textContent = 'Mean RMSE —';
    comparison.textContent = '';
    return;
  }
  const {rmses} = steps[round - 1];

  const report = model => {
    const rmse = format(rmses[model]);
    const label = round === 1 ? 'First simulation RMSE' : `Mean RMSE across ${round} simulations`;
    byId(`glmm-${model}-score`).innerHTML = `<strong>${label}: ${rmse}</strong>`;
    return Number(rmse);
  };
  const pooled = report('glm');
  const mixed = report('glmm');
  if (round < steps.length) return;
  const result = pooled === mixed
    ? 'The two models have the same mean RMSE at the displayed precision.'
    : `${mixed < pooled ? 'Partial pooling' : 'Complete pooling'} gives a lower mean RMSE across the ${steps.length} simulations.`;
  comparison.textContent = (tau.valueAsNumber === 0 ? 'At τ = 0, all groups have the same true mean. ' : '') + result;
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
  byId('glmm-tau-value').value = tau.valueAsNumber.toFixed(2);
  const total = replications.valueAsNumber;
  byId('glmm-replications-value').value = total;
  byId('glmm-count').value = `0/${total} replications`;
  comparison.textContent = total ? `Fitting both models across ${total} simulations…` : '';
  nextFit = {id: ++revision, seed: defaultSeed, between: tau.valueAsNumber, slope: trueSlope, replications: total};
  requestFit();
}

worker.onmessage = ({data}) => {
  fitting = false;
  if (data.id === revision) {
    if (data.error) {
      simulation = undefined;
      for (const model of Object.keys(labels)) {
        byId(`glmm-${model}-plot`).replaceChildren();
        byId(`glmm-${model}-score`).replaceChildren();
      }
      comparison.textContent = 'A simulation could not be fitted. Try changing the settings or resetting to default.';
    } else {
      simulation = data;
      renderRound(0);
      stop();
      live.disabled = simulation.steps.length === 0;
    }
  }
  requestFit();
};
worker.onerror = () => { comparison.textContent = 'The simulation could not start. Try reloading the page.'; };

function stop() {
  run?.();
  run = undefined;
  live.textContent = 'Run live';
}

live.addEventListener('click', () => {
  if (run) {
    stop();
    return;
  }
  const total = simulation.steps.length;
  if (round === total) renderRound(0);
  comparison.textContent = '';
  live.textContent = 'Stop';
  run = playRounds(total, 155, renderRound, stop, round);
});
step.addEventListener('click', () => {
  renderRound(round + 1);
  stop();
});

tau.addEventListener('input', scheduleFit);
replications.addEventListener('input', scheduleFit);
byId('glmm-reset').addEventListener('click', () => {
  tau.value = tau.defaultValue;
  replications.value = replications.defaultValue;
  scheduleFit();
});
observeResize(byId('glmm'), draw);
scheduleFit();

