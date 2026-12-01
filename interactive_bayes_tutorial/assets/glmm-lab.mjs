const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const styles = getComputedStyle(byId('glmm'));
const trueColor = styles.getPropertyValue('--evidence').trim();
const fittedColor = styles.getPropertyValue('--posterior').trim();
const tau = byId('glmm-tau');
const slope = byId('glmm-slope');
const comparison = byId('glmm-comparison');
const defaultSeed = 6206;
const format = d3.format('.3~g');
const labels = {glm: 'Poisson GLM', glmm: 'Poisson GLMM'};

let seed = defaultSeed;
let charts;
let revision = 0;
let nextFit;
let fitting = false;
const workerUrl = new URL('./glmm-worker.mjs', import.meta.url);
workerUrl.search = new URL(import.meta.url).search;
const worker = new Worker(workerUrl, {type: 'module'});

function draw() {
  if (!charts) return;
  const {points, domain} = charts;
  for (const [model, name] of Object.entries(labels)) {
    const host = byId(`glmm-${model}-plot`);
    host.replaceChildren(Plot.plot({
      ariaLabel: `${name}: true means and prediction averages and ranges across 30 simulations for five groups`,
      width: host.clientWidth, height: 225, marginLeft: 115, marginRight: 22, marginBottom: 46,
      style: {background: 'transparent', fontFamily: 'inherit', fontSize: 12},
      x: {domain, nice: true, grid: true, ticks: 5, label: 'Mean count'},
      y: {domain: points.map(row => row.label), label: null},
      marks: [
        Plot.ruleY(points, {y: 'label', x1: row => row[model].min, x2: row => row[model].max,
          stroke: fittedColor, strokeOpacity: 0.32, strokeWidth: 5, strokeLinecap: 'round'}),
        Plot.dot(points, {y: 'label', x: 'truth', fill: 'var(--lab)', stroke: trueColor, r: 6,
          title: row => `${row.label} · True mean ${format(row.truth)}`}),
        Plot.dot(points, {y: 'label', x: row => row[model].mean, fill: fittedColor, r: 3.5,
          title: row => `${row.label} · Mean prediction ${format(row[model].mean)} · Min–max ${format(row[model].min)}–${format(row[model].max)}`})
      ]
    }));
  }
}

function renderFit(fit) {
  charts = fit;
  draw();

  const report = model => {
    const rmse = format(fit.rmses[model]);
    byId(`glmm-${model}-score`).innerHTML = `<strong>Mean RMSE across 30 simulations: ${rmse}</strong>`;
    return Number(rmse);
  };
  const pooled = report('glm');
  const mixed = report('glmm');
  const result = pooled === mixed
    ? 'The two models have the same mean RMSE at the displayed precision.'
    : `${mixed < pooled ? 'Partial pooling' : 'Complete pooling'} gives a lower mean RMSE across the 30 simulations.`;
  comparison.textContent = (tau.valueAsNumber === 0 ? 'At τ = 0, all groups have the same true mean. ' : '') + result;
}

function requestFit() {
  if (fitting || !nextFit) return;
  fitting = true;
  worker.postMessage(nextFit);
  nextFit = undefined;
}

function scheduleFit() {
  byId('glmm-tau-value').value = tau.valueAsNumber.toFixed(2);
  byId('glmm-slope-value').value = slope.valueAsNumber.toFixed(2);
  comparison.textContent = 'Fitting both models across 30 simulations…';
  nextFit = {id: ++revision, seed, between: tau.valueAsNumber, slope: slope.valueAsNumber};
  requestFit();
}

worker.onmessage = ({data}) => {
  fitting = false;
  if (data.id === revision) {
    if (data.error) {
      charts = undefined;
      for (const model of Object.keys(labels)) {
        byId(`glmm-${model}-plot`).replaceChildren();
        byId(`glmm-${model}-score`).replaceChildren();
      }
      comparison.textContent = 'A simulation could not be fitted. Try Resimulate data.';
    } else {
      renderFit(data);
    }
  }
  requestFit();
};
worker.onerror = () => { comparison.textContent = 'The simulation could not start. Try reloading the page.'; };

tau.addEventListener('input', scheduleFit);
slope.addEventListener('input', scheduleFit);
byId('glmm-resimulate').addEventListener('click', () => {
  seed++;
  scheduleFit();
});
byId('glmm-reset').addEventListener('click', () => {
  tau.value = tau.defaultValue;
  slope.value = slope.defaultValue;
  seed = defaultSeed;
  scheduleFit();
});
window.addEventListener('resize', draw);
scheduleFit();
