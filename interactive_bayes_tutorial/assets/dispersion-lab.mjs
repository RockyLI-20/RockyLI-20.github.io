import {createPlot, observeResize, playRounds, replicateCurves, replicationStepMs} from './tutorial-ui.mjs?v=f5b5d6c1eecc';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const lab = byId('overdispersion');
const styles = getComputedStyle(lab);
const color = styles.getPropertyValue('--posterior').trim();
const evidence = styles.getPropertyValue('--evidence').trim();
const ink = styles.getPropertyValue('--ink').trim();
const phi = byId('dispersion-phi');
const slope = byId('dispersion-slope');
const replications = byId('dispersion-replications');
const live = byId('dispersion-live');
const step = byId('dispersion-step');
const comparison = byId('dispersion-comparison');
const models = [
  {id: 'dispersion-poisson', name: 'Poisson'},
  {id: 'dispersion-nb', name: 'Negative binomial'}
];
const defaultSeed = 6254;
const format = d3.format('.2~f');
const percent = d3.format('.0%');
const workerUrl = new URL('./dispersion-worker.mjs', import.meta.url);
workerUrl.search = new URL(import.meta.url).search;
const worker = new Worker(workerUrl, {type: 'module'});

let charts;
let round = 0;
let run;
let painters = [];
let revision = 0;
let nextFit;
let fitting = false;

function draw() {
  const {test, xDomain, truth, fits} = charts;
  painters = models.map(({id, name}, i) => {
    const host = byId(id);
    const chart = createPlot(host, {
      ariaLabel: `${name} fitted means, true mean and 25 held-out test counts`,
      width: host.clientWidth, height: 270, marginLeft: 46, marginRight: 14, marginTop: 20, marginBottom: 40,
      x: {domain: xDomain, label: 'Predictor x'}, y: {domain: [0, 25], label: 'Count', grid: true},
      marks: [
        Plot.lineY(truth, {x: 'x', y: 'y', stroke: evidence, strokeWidth: 2.2, clip: true}),
        Plot.dot(test, {x: 'x', y: 'y', fill: ink, fillOpacity: 0.45, r: 3, clip: true,
          title: ({x, y}) => `x = ${format(x)}, test count = ${y}`})
      ]
    });
    host.replaceChildren(chart);
    return replicateCurves(chart, fits[i].map(fit => fit.curve), color);
  });
  paintRound(round);
}

function paintRound(count) {
  round = count;
  const total = charts.fits[0].length;
  for (const paint of painters) paint(count);
  byId('dispersion-count').value = `${count}/${total} replications`;
  step.disabled = count === total;
  const coverage = models.map(({id}, i) => {
    const score = byId(`${id}-score`);
    if (!count) {
      score.textContent = 'Mean test coverage —';
      return null;
    }
    const displayed = charts.fits[i].slice(0, count);
    const covered = percent(d3.mean(displayed, fit => fit.covered));
    const logLikelihood = format(d3.mean(displayed, fit => fit.logLikelihood));
    score.innerHTML = `<strong>Mean test coverage: ${covered}</strong> · Mean test log likelihood: ${logLikelihood}`
      + (i === 1 ? ` · Mean fitted dispersion: ${format(d3.mean(displayed, fit => fit.phi))}` : '');
    return Number.parseInt(covered, 10);
  });
  if (count && count === total) {
    const [poisson, nb] = coverage;
    comparison.textContent = poisson === nb
      ? 'Both models have the same mean test coverage at the displayed precision.'
      : `${nb > poisson ? 'Negative binomial' : 'Poisson'} has higher mean test coverage across ${total} replications.`;
  } else comparison.textContent = '';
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
  const total = replications.valueAsNumber;
  byId('dispersion-phi-value').value = phi.valueAsNumber.toFixed(2);
  byId('dispersion-slope-value').value = slope.valueAsNumber.toFixed(2);
  byId('dispersion-replications-value').value = total;
  byId('dispersion-count').value = `0/${total} replications`;
  comparison.textContent = total ? `Fitting both models across ${total} replications…` : '';
  nextFit = {id: ++revision, seed: defaultSeed, dispersion: phi.valueAsNumber, slope: slope.valueAsNumber, replications: total};
  requestFit();
}

worker.onmessage = ({data}) => {
  fitting = false;
  if (data.id === revision) {
    if (data.error) {
      charts = undefined;
      for (const {id} of models) {
        byId(id).replaceChildren();
        byId(`${id}-score`).replaceChildren();
      }
      comparison.textContent = 'A replication could not be fitted. Try changing the settings or resetting.';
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
worker.onerror = () => { comparison.textContent = 'The simulation could not start. Try reloading the page.'; };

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
for (const input of [phi, slope, replications]) input.addEventListener('input', scheduleFit);
step.addEventListener('click', () => {
  paintRound(round + 1);
  stop();
});
byId('dispersion-reset').addEventListener('click', () => {
  round = 0;
  for (const input of [phi, slope, replications]) input.value = input.defaultValue;
  if (charts) draw();
  scheduleFit();
});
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
