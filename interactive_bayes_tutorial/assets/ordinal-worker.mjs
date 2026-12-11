import './vendor/d3-7.9.0.min.js';
import {fitCumulativeLogit, fitMultinomialLogit, ordinalCutpoints} from './ordinal-math.mjs?v=b2dea509b014';

const {d3} = globalThis;
const trainingSize = 50;
const testSize = 50;
const maxReplications = 100;
const defaultSeed = 6257;
const doseGrid = d3.range(-35, 36).map(i => i / 10);

const random = d3.randomLcg(defaultSeed);
const normal = d3.randomNormal.source(random)(0, 1.25);
// Coupled latent draws (x, eps) keep the severe threshold Z > 2.0 identical across J = 2..5.
const drawSample = n => Array.from({length: n}, () => {
  const u = Math.max(1e-12, Math.min(1 - 1e-12, random()));
  return {x: normal(), eps: Math.log(u / (1 - u))};
});
const testSample = drawSample(testSize);
const trainingSets = Array.from({length: maxReplications}, () => drawSample(trainingSize));

function cumulativeAt(probs, levels) {
  const cum = new Array(levels - 1);
  let acc = 0;
  for (let j = 0; j < levels - 1; j += 1) {
    acc += probs[j];
    cum[j] = acc;
  }
  return cum;
}

function simulate({beta, levels, replications}) {
  const cuts = ordinalCutpoints(levels);
  const observe = ({x, eps}) => {
    const z = beta * x + eps;
    let y = levels - 1;
    for (let j = 0; j < cuts.length; j += 1) {
      if (z <= cuts[j]) { y = j; break; }
    }
    return {x, y};
  };
  const test = testSample.map(observe);
  const fits = trainingSets.slice(0, replications).map(raw => {
    const training = raw.map(observe);
    const ord = fitCumulativeLogit(training, levels);
    const mult = fitMultinomialLogit(training, levels);
    return {
      ordered: {
        testLL: ord.logLikelihood(test),
        trainLL: ord.logLikelihood(training),
        curve: doseGrid.map(x => ({x, cum: cumulativeAt(ord.predict(x), levels)}))
      },
      multinomial: {
        testLL: mult.logLikelihood(test),
        trainLL: mult.logLikelihood(training),
        curve: doseGrid.map(x => ({x, cum: cumulativeAt(mult.predict(x), levels)}))
      }
    };
  });
  return {fits, levels, beta};
}

self.onmessage = ({data}) => {
  try {
    self.postMessage({id: data.id, ...simulate(data)});
  } catch {
    self.postMessage({id: data.id, error: true});
  }
};
