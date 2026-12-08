import {axisMath, math} from './math.mjs?v=3ee2bc8d6778';
import {playRounds, replicateCurves, replicationStepMs} from './tutorial-ui.mjs?v=3ee2bc8d6778';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const styles = getComputedStyle(document.querySelector('.bayes-page'));
const ink = styles.getPropertyValue('--ink').trim();
const fittedColor = styles.getPropertyValue('--posterior').trim();
const trueColor = styles.getPropertyValue('--evidence').trim();
const slope = byId('glm-slope');
const replications = byId('glm-replications');
const live = byId('glm-live');
const step = byId('glm-step');
const trainingSize = 50;
const testSize = 25;
const drawPredictor = d3.randomPoisson.source(d3.randomLcg(6209))(3);
const outcomeSeed = d3.randomLcg(6212);
const generate = size => Array.from({length: size}, () => ({
  x: drawPredictor(), seed: outcomeSeed()
}));
const testPredictors = generate(testSize);
const trainingSets = Array.from({length: Number(replications.max)}, () => generate(trainingSize));
// Replace replication 48, whose x = 12 training point dominates the default OLS fit.
trainingSets[47] = generate(trainingSize);
const maxX = d3.max(testPredictors, row => row.x);
const denseGrid = d3.range(101).map(i => i * maxX / 100);
const points = predict => denseGrid.map(x => ({x, y: predict(x)}));
const xDomain = [-0.25, maxX + 0.25];
const yDomain = [-7, 10];
const xLabel = `Predictor ${math('x')} →`;
const yLabel = `↑ Count ${math('y')}`;
const definitions = [
  {id: 'ols', name: 'OLS', fit: fitOLS},
  {id: 'poisson', name: 'Poisson GLM', fit: fitPoisson}
];
let experiment;
let round;
let run;
let painters = [];

function fitOLS(data) {
  const meanX = d3.mean(data, row => row.x);
  const meanY = d3.mean(data, row => row.y);
  const spread = d3.sum(data, ({x}) => (x - meanX) ** 2);
  const slope = spread ? d3.sum(data, ({x, y}) => (x - meanX) * (y - meanY)) / spread : 0;
  return x => meanY + slope * (x - meanX);
}

function fitPoisson(data) {
  const total = d3.sum(data, row => row.y);
  if (!total || data.every(({x}) => x === data[0].x)) return () => total / data.length;
  const observedMean = d3.sum(data, ({x, y}) => x * y) / total;
  const weight = (b, x) => Math.exp(b * x);
  const sumWeights = b => d3.sum(data, ({x}) => weight(b, x));
  // After profiling out the intercept, the score matches the mean predictor per event.
  let low = -8;
  let high = 8;
  for (let i = 0; i < 45; i += 1) {
    const mid = (low + high) / 2;
    const fittedMean = d3.sum(data, ({x}) => x * weight(mid, x)) / sumWeights(mid);
    if (fittedMean < observedMean) low = mid;
    else high = mid;
  }
  const b = (low + high) / 2;
  const scale = total / sumWeights(b);
  return x => scale * weight(b, x);
}

function draw({id, name, fits}) {
  const {dots, means} = experiment;
  const host = byId(`${id}-plot`);
  const width = host.clientWidth;
  const height = 275;
  const chart = Plot.plot({
    ariaLabel: `${name} fitted means and true means versus the same observed test counts`,
    width, height, marginLeft: 40, marginRight: 15, marginTop: 24, marginBottom: 45,
    style: {background: 'transparent', fontFamily: 'inherit', fontSize: 12},
    x: {domain: xDomain, tickFormat: x => Number.isInteger(x) ? x : '', label: null},
    y: {domain: yDomain, grid: true, label: null},
    marks: [
      Plot.ruleY([0], {stroke: '#87928a'}),
      Plot.dot(dots, {
        x: 'x', y: 'y', r: 'frequency', fill: ink, fillOpacity: 0.42,
        title: ({x, y, frequency}) => `Predictor ${x}, count ${y} (${frequency} test observations)`
      }),
      Plot.lineY(means, {x: 'x', y: 'y', stroke: trueColor, strokeWidth: 2.2})
    ]
  });
  axisMath(chart, xLabel, {x: 4, y: height - 22, width: width - 19, align: 'right'});
  axisMath(chart, yLabel, {x: 4, width: width - 8});
  host.replaceChildren(chart);
  return replicateCurves(chart, fits.map(fit => fit.curve), fittedColor);
}

function prepare() {
  stop();
  round = 0;
  const b = slope.valueAsNumber;
  const trueMean = x => Math.exp(-0.9 + b * x);
  const observe = ({x, seed}) => ({
    x, y: d3.randomPoisson.source(d3.randomLcg(seed))(trueMean(x))()
  });
  const test = testPredictors.map(observe);
  const training = trainingSets.map(sample => sample.map(observe));
  const dots = d3.rollups(test, group => group.length, row => row.x, row => row.y)
    .flatMap(([x, yy]) => yy.map(([y, frequency]) => ({x, y, frequency})));
  const means = points(trueMean);
  const models = definitions.map(({id, name, fit}) => ({id, name, fits: training.map(sample => {
    const predict = fit(sample);
    return {
      curve: points(predict),
      rmse: Math.sqrt(d3.mean(test, ({x, y}) => (y - predict(x)) ** 2)),
      negative: test.filter(({x}) => predict(x) < 0).length
    };
  })}));
  experiment = {dots, means, models};
  byId('glm-slope-value').value = b.toFixed(2);
  render();
}

function render() {
  byId('glm-replications-value').value = replications.value;
  painters = experiment.models.map(draw);
  paintRound(round);
}

function paintRound(current) {
  round = current;
  const total = replications.valueAsNumber;
  byId('glm-count').value = `${round}/${total} replications`;
  live.disabled = total === 0;
  step.disabled = round === total;
  for (const paint of painters) paint(round);
  const [ols, poisson] = experiment.models.map(({id, fits}) => {
    const score = byId(`${id}-score`);
    if (!round) {
      score.textContent = 'Mean test RMSE —';
      return null;
    }
    const rmse = d3.mean(fits.slice(0, round), fit => fit.rmse).toFixed(2);
    score.innerHTML = `<strong>Mean test RMSE: ${rmse}</strong> · Latest negative predictions ${fits[round - 1].negative}/${testSize}`;
    return Number(rmse);
  });
  const winner = ols < poisson ? 'OLS' : 'Poisson GLM';
  byId('glm-comparison').textContent = !round || round < total ? '' : ols === poisson
    ? 'Both models have the same test RMSE to two decimal places.'
    : `${winner} has the lower mean test RMSE across ${total} replications.`;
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
slope.addEventListener('input', prepare);
byId('glm-reset').addEventListener('click', () => {
  slope.value = slope.defaultValue;
  replications.value = replications.defaultValue;
  prepare();
});
replications.addEventListener('input', () => {
  round = 0;
  stop();
  render();
});
window.addEventListener('resize', render);
prepare();
