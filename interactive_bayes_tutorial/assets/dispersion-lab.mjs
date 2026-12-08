import {playRounds, replicateCurves, replicationStepMs} from './tutorial-ui.mjs?v=3ee2bc8d6778';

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
const style = {background: 'transparent', fontFamily: 'inherit', fontSize: 12};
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
  const {training, xDomain, truth, fits} = charts;
  painters = models.map(({id, name}, i) => {
    const host = byId(id);
    const chart = Plot.plot({
      ariaLabel: `${name} fitted means, true mean and 50 reference training counts`,
      width: host.clientWidth, height: 270, marginLeft: 46, marginRight: 14, marginBottom: 40,
      style, x: {domain: xDomain, label: 'Predictor x'}, y: {domain: [0, 25], label: 'Count', grid: true},
      marks: [
        Plot.lineY(truth, {x: 'x', y: 'y', stroke: evidence, strokeWidth: 2.2, clip: true}),
        Plot.dot(training, {x: 'x', y: 'y', fill: ink, fillOpacity: 0.45, r: 3, clip: true,
          title: ({x, y}) => `x = ${format(x)}, count = ${y}`})
      ]
    });
    host.replaceChildren(chart);
    return replicateCurves(chart, fits[i].map(fit => fit.curve), color);
  });
  drawVariance();
  paintRound(round);
}

function drawVariance() {
  const {training, dispersion} = charts;
  const sorted = d3.sort(training, row => row.x);
  const bins = d3.range(0, training.length, 10).map(i => {
    const bin = sorted.slice(i, i + 10);
    return {mean: d3.mean(bin, row => row.y), variance: d3.variance(bin, row => row.y),
      range: `${format(bin[0].x)} to ${format(bin.at(-1).x)}`};
  });
  const maximumMean = Math.max(1, d3.max(bins, row => row.mean));
  const variance = d3.range(61).map(i => ({mean: i / 60 * maximumMean}));
  const host = byId('dispersion-variance');
  host.replaceChildren(Plot.plot({
    ariaLabel: 'Five observed bin variances compared with the Poisson and negative binomial mean–variance curves',
    width: host.clientWidth, height: 250, marginLeft: 50, marginRight: 20, marginBottom: 40,
    style, x: {label: 'Mean count', nice: true}, y: {label: 'Variance', grid: true},
    marks: [
      Plot.lineY(variance, {x: 'mean', y: 'mean', stroke: color, strokeWidth: 2}),
      Plot.lineY(variance, {x: 'mean', y: ({mean}) => mean + mean ** 2 / dispersion,
        stroke: evidence, strokeWidth: 2, strokeDasharray: '5 4'}),
      Plot.dot(bins, {x: 'mean', y: 'variance', fill: ink, r: 4.5,
        title: ({mean, variance, range}) => `10 counts at x = ${range} · Mean ${format(mean)} · Variance ${format(variance)}`})
    ]
  }));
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
      byId('dispersion-variance').replaceChildren();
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
window.addEventListener('resize', () => {
  if (lab.open && charts && !fitting) draw();
});
if (lab.open) scheduleFit();
