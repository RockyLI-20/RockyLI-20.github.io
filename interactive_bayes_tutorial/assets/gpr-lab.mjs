import {fitBayesianOls, fitGaussianProcess, noiseSd, trueMean} from './gpr-math.mjs?v=3ee2bc8d6778';
import {axisMath, math} from './math.mjs?v=3ee2bc8d6778';
import {playRounds, replicateCurves, replicationStepMs} from './tutorial-ui.mjs?v=3ee2bc8d6778';

const {d3, Plot} = window;
const byId = suffix => document.getElementById('gpr-' + suffix);
const lab = document.getElementById('gaussian-process');
const beta = byId('beta');
const replications = byId('replications');
const live = byId('live');
const step = byId('step');
const testSize = 25;
const trainingSize = 50;
const intervalZ = 1.959963984540054;
const xDomain = [-4, 4];
const xLabel = `Predictor ${math('x')} →`;
const yLabel = `↑ Outcome ${math('y')}`;
const styles = getComputedStyle(lab);
const fittedColor = styles.getPropertyValue('--posterior').trim();
const truthColor = styles.getPropertyValue('--evidence').trim();
const ink = styles.getPropertyValue('--ink').trim();
const format = d3.format('.2f');
const predictorGrid = d3.range(-40, 41).map(i => i / 10);
const random = d3.randomLcg(620603);
const sampleX = d3.randomUniform.source(random)(...xDomain);
const sampleError = d3.randomNormal.source(random)(0, noiseSd);
const sample = size => Array.from({length: size}, () => ({x: sampleX(), error: sampleError()}));
const testSample = sample(testSize);
const trainingSets = Array.from({length: Number(replications.max)}, () => sample(trainingSize));
const models = [
  {id: 'ols', name: 'Bayesian OLS', fit: fitBayesianOls},
  {id: 'gp', name: 'Gaussian Process Regression', fit: fitGaussianProcess}
];
let test;
let truth;
let fittedBeta;
let yDomain;
let painters = [];

let round = 1;
let run;

function evaluateModel({predict}) {
  const predictions = predictorGrid.map(x => ({x, y: predict(x).mean}));
  const scores = test.map(({x, y}) => {
    const {mean, variance} = predict(x);
    const error = y - mean;
    return {squaredError: error ** 2, covered: Math.abs(error) <= intervalZ * Math.sqrt(variance)};
  });
  const squaredErrors = scores.map(score => score.squaredError);
  const covered = scores.filter(score => score.covered).length;
  const rmse = Math.sqrt(d3.mean(squaredErrors));
  // Delta-method SE from the independent held-out squared errors.
  const se = rmse === 0 ? 0 : d3.deviation(squaredErrors) / (2 * Math.sqrt(testSize) * rmse);
  return {predictions, rmse, se, covered};
}

function draw({id, name, fits}) {
  const host = byId(id + '-test');
  const width = host.clientWidth;
  const height = 275;
  const chart = Plot.plot({
    ariaLabel: `${name} with ${testSize} fixed test points, the true mean and fitted means across replications`,
    width, height, marginLeft: 40, marginRight: 15, marginTop: 24, marginBottom: 45,
    style: {background: 'transparent', fontFamily: 'inherit', fontSize: 12},
    x: {domain: xDomain, label: null},
    y: {domain: yDomain, grid: true, label: null},
    marks: [
      Plot.ruleY([0], {stroke: '#87928a'}),
      Plot.lineY(truth, {x: 'x', y: 'y', stroke: truthColor, strokeWidth: 2.2}),
      Plot.dot(test, {
        x: 'x', y: 'y', r: 3, fill: ink, fillOpacity: 0.42,
        title: ({x, y}) => `Predictor ${format(x)}, outcome ${format(y)}`
      })
    ]
  });
  axisMath(chart, yLabel, {x: 4, width: width - 8});
  axisMath(chart, xLabel, {x: 4, y: height - 22, width: width - 19, align: 'right'});
  host.replaceChildren(chart);
  return replicateCurves(chart, fits.map(fit => fit.predictions), fittedColor);
}

function report({id, fits}) {
  const readout = byId(id + '-score');
  if (!round) {
    readout.textContent = 'Mean test RMSE —';
    return;
  }
  const meanRmse = d3.mean(fits.slice(0, round), fit => fit.rmse);
  const {rmse, se, covered} = fits[round - 1];
  readout.textContent =
    `Mean test RMSE ${format(meanRmse)} · Latest ${format(rmse)} ± ${format(se)} SE · Latest 95% interval coverage ${covered}/${testSize}`;
}

function render() {
  if (!lab.open) return;
  const trueBeta = beta.valueAsNumber;
  if (trueBeta !== fittedBeta) {
    const observe = ({x, error}) => ({x, y: trueMean(x, trueBeta) + error});
    test = testSample.map(observe);
    truth = predictorGrid.map(x => ({x, y: trueMean(x, trueBeta)}));
    const training = trainingSets.map(sample => sample.map(observe));
    for (const model of models) model.fits = training.map(data => evaluateModel(model.fit(data)));
    const allPoints = [...test, ...truth, ...models.flatMap(model => model.fits.flatMap(fit => fit.predictions))];
    const [min, max] = d3.extent(allPoints, point => point.y);
    const padding = (max - min) * 0.05;
    yDomain = [min - padding, max + padding];
    fittedBeta = trueBeta;
  }
  byId('beta-value').value = format(trueBeta);
  byId('replications-value').value = replications.value;
  painters = models.map(draw);
  paintRound(round);
}

function paintRound(count) {
  round = count;
  const total = replications.valueAsNumber;
  for (const paint of painters) paint(round);
  for (const model of models) report(model);
  byId('count').value = `${round}/${total} replications`;
  step.disabled = round === total;
  byId('test-insight').textContent = round === total
    ? 'Mean test RMSE averages the error scores of the displayed fits. The spread of the curves shows how the fits vary across training samples.'
    : '';
}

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
  const total = replications.valueAsNumber;
  if (round === total) {
    round = 0;
    render();
  }
  live.textContent = 'Stop';
  run = playRounds(total, replicationStepMs(total), paintRound, stop, round);
});
step.addEventListener('click', () => {
  paintRound(round + 1);
  stop();
});
byId('reset').addEventListener('click', () => {
  round = 0;
  beta.value = beta.defaultValue;
  replications.value = replications.defaultValue;
  stop();
  render();
});
replications.addEventListener('input', () => {
  round = 0;
  stop();
  render();
});
beta.addEventListener('input', render);
lab.addEventListener('toggle', () => {
  if (lab.open) render();
  else stop();
});
window.addEventListener('resize', render);
render();

