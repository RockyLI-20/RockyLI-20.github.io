import './vendor/d3-7.9.0.min.js';
import {poissonGroupMeans} from './glmm-math.mjs?v=76ca70c27606';

const {d3} = globalThis;
const groupCount = 5;
const testSize = 40;
const simulationCount = 30;
const models = ['glm', 'glmm'];

function compareModels(seed, between, slope) {
  const random = d3.randomLcg(seed);
  const normal = d3.randomNormal.source(random)();
  const sizes = d3.shuffler(random)(d3.range(5, 31)).slice(0, groupCount);
  const groups = sizes.map(n => ({n, z: normal()}));
  const test = Array.from({length: testSize}, normal);
  const meanCount = (x, z) => Math.exp(-0.5 + slope * x + between * z);
  const truth = groups.map(({z}) => d3.mean(test, x => meanCount(x, z)));

  const fits = Array.from({length: simulationCount}, () => {
    const replicate = d3.randomLcg(random());
    const drawX = d3.randomNormal.source(replicate)();
    const training = groups.flatMap(({n, z}, group) => Array.from({length: n}, () => {
      const x = drawX();
      const poisson = d3.randomPoisson.source(d3.randomLcg(replicate()));
      return {group, x, y: poisson(meanCount(x, z))()};
    }));
    return poissonGroupMeans(training, test, groupCount);
  });

  const points = groups.map(({n}, j) => ({
    label: `Group ${j + 1} (n = ${n})`,
    truth: truth[j],
    ...Object.fromEntries(models.map(model => {
      const values = fits.map(fit => fit[model][j]);
      return [model, {mean: d3.mean(values), min: d3.min(values), max: d3.max(values)}];
    }))
  }));
  const rmses = Object.fromEntries(models.map(model => [model, d3.mean(fits, fit =>
    Math.sqrt(d3.mean(fit[model], (prediction, j) => (prediction - truth[j]) ** 2)))]));
  const domain = [0, d3.max(points, row => Math.max(row.truth, row.glm.max, row.glmm.max)) * 1.05];
  return {points, rmses, domain};
}

self.onmessage = ({data: {id, seed, between, slope}}) => {
  try {
    self.postMessage({id, ...compareModels(seed, between, slope)});
  } catch {
    self.postMessage({id, error: true});
  }
};
