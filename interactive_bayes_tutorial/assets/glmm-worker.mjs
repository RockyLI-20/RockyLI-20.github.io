import './vendor/d3-7.9.0.min.js';
import {poissonGroupMeans} from './glmm-math.mjs?v=f5b5d6c1eecc';

const {d3} = globalThis;
const groupCount = 5;
const testSize = 25;
const models = ['glm', 'glmm'];

function compareModels(seed, between, slope, replications) {
  const random = d3.randomLcg(seed);
  const normal = d3.randomNormal.source(random)();
  const sizes = d3.shuffler(random)([5, 7, 9, 12, 17]);
  const groups = sizes.map(n => ({n, z: normal()}));
  const test = Array.from({length: testSize}, normal);
  const meanCount = (x, z) => Math.exp(-0.5 + slope * x + between * z);
  const truth = groups.map(({z}) => d3.mean(test, x => meanCount(x, z)));

  const initial = groups.map(({n}, j) => ({label: `Group ${j + 1} (n = ${n})`, truth: truth[j]}));
  const fits = Array.from({length: replications}, () => {
    const replicate = d3.randomLcg(random());
    const drawX = d3.randomNormal.source(replicate)();
    const training = groups.flatMap(({n, z}, group) => Array.from({length: n}, () => {
      const x = drawX();
      const poisson = d3.randomPoisson.source(d3.randomLcg(replicate()));
      return {group, x, y: poisson(meanCount(x, z))()};
    }));
    return poissonGroupMeans(training, test, groupCount);
  });

  const steps = fits.map((_, index) => {
    const completed = fits.slice(0, index + 1);
    const points = initial.map((point, j) => ({
      ...point,
      ...Object.fromEntries(models.map(model => {
        const values = completed.map(fit => fit[model][j]);
        return [model, {mean: d3.mean(values), min: d3.min(values), max: d3.max(values)}];
      }))
    }));
    const rmses = Object.fromEntries(models.map(model => [model, d3.mean(completed, fit =>
      Math.sqrt(d3.mean(fit[model], (prediction, j) => (prediction - truth[j]) ** 2)))]));
    return {points, rmses};
  });
  const points = steps.at(-1)?.points ?? initial;
  const domain = [0, d3.max(points, row => Math.max(row.truth, row.glm?.max ?? 0, row.glmm?.max ?? 0)) * 1.05];
  return {steps, domain, initial, fits};
}

self.onmessage = ({data: {id, seed, between, slope, replications}}) => {
  try {
    self.postMessage({id, ...compareModels(seed, between, slope, replications)});
  } catch {
    self.postMessage({id, error: true});
  }
};
