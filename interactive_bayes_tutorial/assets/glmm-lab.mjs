import {playRounds} from './tutorial-ui.mjs?v=3ee2bc8d6778';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const styles = getComputedStyle(byId('glmm'));
const trueColor = styles.getPropertyValue('--evidence').trim();
const fittedColor = styles.getPropertyValue('--posterior').trim();
const tau = byId('glmm-tau');
const slope = byId('glmm-slope');
const replications = byId('glmm-replications');
const comparison = byId('glmm-comparison');
const live = byId('glmm-live');
const step = byId('glmm-step');
const defaultSeed = 6206;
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
  const {steps, domain, initial} = simulation;
  const predictions = steps[round - 1]?.points ?? [];
  const points = round ? predictions : initial;
  for (const [model, name] of Object.entries(labels)) {
    const host = byId(`glmm-${model}-plot`);
    host.replaceChildren(Plot.plot({
      ariaLabel: `${name}: true means and prediction averages and ranges after ${round} simulations for five groups`,
      width: host.clientWidth, height: 225, marginLeft: 115, marginRight: 22, marginBottom: 46,
      style: {background: 'transparent', fontFamily: 'inherit', fontSize: 12},
      x: {domain, nice: true, grid: true, ticks: 5, label: 'Mean count'},
      y: {domain: points.map(row => row.label), label: null},
      marks: [
        Plot.ruleY(predictions, {y: 'label', x1: row => row[model].min, x2: row => row[model].max,
          stroke: fittedColor, strokeOpacity: 0.32, strokeWidth: 5, strokeLinecap: 'round'}),
        Plot.dot(points, {y: 'label', x: 'truth', fill: 'var(--lab)', stroke: trueColor, r: 6,
          title: row => `${row.label} · True mean ${format(row.truth)}`}),
        Plot.dot(predictions, {y: 'label', x: row => row[model].mean, fill: fittedColor, r: 3.5,
          title: row => `${row.label} · Mean prediction ${format(row[model].mean)} · Min–max ${format(row[model].min)}–${format(row[model].max)}`})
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
  byId('glmm-slope-value').value = slope.valueAsNumber.toFixed(2);
  const total = replications.valueAsNumber;
  byId('glmm-replications-value').value = total;
  byId('glmm-count').value = `0/${total} replications`;
  comparison.textContent = total ? `Fitting both models across ${total} simulations…` : '';
  nextFit = {id: ++revision, seed: defaultSeed, between: tau.valueAsNumber, slope: slope.valueAsNumber, replications: total};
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
slope.addEventListener('input', scheduleFit);
replications.addEventListener('input', scheduleFit);
byId('glmm-reset').addEventListener('click', () => {
  tau.value = tau.defaultValue;
  slope.value = slope.defaultValue;
  replications.value = replications.defaultValue;
  scheduleFit();
});
window.addEventListener('resize', draw);
scheduleFit();

