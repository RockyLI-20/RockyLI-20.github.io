import './vendor/d3-7.9.0.min.js';
import {countRegressionFits, countLogLikelihood, countPredictionInterval} from './count-math.mjs?v=f5b5d6c1eecc';

const {d3} = globalThis;
const trainingSize = 50;
const testSize = 25;

function simulate({seed, dispersion, slope, replications}) {
  const random = d3.randomLcg(seed);
  const normal = d3.randomNormal.source(random)(0, Math.sqrt(2));
  const trueMean = x => Math.exp(1 + slope * x);
  const sample = size => Array.from({length: size}, () => {
    const x = normal();
    const draw = d3.randomLcg(random());
    const rate = d3.randomGamma.source(draw)(dispersion, trueMean(x) / dispersion)();
    return {x, y: d3.randomPoisson.source(draw)(rate)()};
  });
  const training = sample(trainingSize);
  const test = sample(testSize);
  const xDomain = d3.extent([...training, ...test], row => row.x);
  const [left, right] = xDomain;
  const truth = d3.range(101).map(i => {
    const x = left + (right - left) * i / 100;
    return {x, y: trueMean(x)};
  });
  const fits = [[], []];
  for (let round = 0; round < replications; round += 1) {
    const data = round === 0 ? training : sample(trainingSize);
    const models = countRegressionFits(data);
    models.forEach((model, i) => {
      const curve = truth.map(({x}) => ({x, y: model.mean(x)}));
      const interval = mean => countPredictionInterval(mean, model.phi);
      const covered = test.filter(({x, y}) => {
        const [lower, upper] = interval(model.mean(x));
        return lower <= y && y <= upper;
      }).length / testSize;
      fits[i].push({curve, covered, logLikelihood: countLogLikelihood(test, model), phi: model.phi});
    });
  }
  return {test, truth, xDomain, fits};
}

self.onmessage = ({data}) => {
  try {
    self.postMessage({id: data.id, ...simulate(data)});
  } catch {
    self.postMessage({id: data.id, error: true});
  }
};
