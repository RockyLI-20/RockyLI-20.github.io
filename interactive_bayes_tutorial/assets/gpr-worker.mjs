import './vendor/d3-7.9.0.min.js';
import {fitBayesianOls, fitGaussianProcess, noiseSd, trueMean} from './gpr-math.mjs?v=80707faa0a4e';

const {d3} = globalThis;
const testSize = 25;
const trainingSize = 50;
const maxReplications = 100;
const intervalZ = 1.959963984540054;
const xDomain = [-4, 4];
const predictorGrid = d3.range(-40, 41).map(i => i / 10);
const random = d3.randomLcg(620603);
const sampleX = d3.randomUniform.source(random)(...xDomain);
const sampleError = d3.randomNormal.source(random)(0, noiseSd);
const sample = size => Array.from({length: size}, () => ({x: sampleX(), error: sampleError()}));
const testSample = sample(testSize);
const trainingSets = Array.from({length: maxReplications}, () => sample(trainingSize));
const fitters = [
  {id: 'ols', fit: fitBayesianOls},
  {id: 'gp', fit: fitGaussianProcess}
];

function evaluateModel({predict}, test) {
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

function simulate({beta, replications}) {
  const observe = ({x, error}) => ({x, y: trueMean(x, beta) + error});
  const test = testSample.map(observe);
  const truth = predictorGrid.map(x => ({x, y: trueMean(x, beta)}));
  const training = trainingSets.slice(0, replications).map(set => set.map(observe));
  const fits = fitters.map(({fit}) => training.map(data => evaluateModel(fit(data), test)));
  const allPoints = [...test, ...truth, ...fits.flatMap(series => series.flatMap(item => item.predictions))];
  const [min, max] = d3.extent(allPoints, point => point.y);
  const padding = (max - min) * 0.05;
  return {test, truth, yDomain: [min - padding, max + padding], fits};
}

self.onmessage = ({data}) => {
  try {
    self.postMessage({id: data.id, ...simulate(data)});
  } catch {
    self.postMessage({id: data.id, error: true});
  }
};
