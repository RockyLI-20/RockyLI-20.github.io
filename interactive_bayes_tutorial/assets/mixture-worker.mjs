import './vendor/d3-7.9.0.min.js';
import {
  drawMixtureFromRaw,
  fitSingleNormal,
  mixtureDensity,
  mixtureDomain,
  mixtureLogLikelihood,
  posteriorMeanMixture,
  runGibbsMixture,
  trueMixtureSpec
} from './mixture-math.mjs?v=b2dea509b014';

const {d3} = globalThis;
const trainSize = 140;
const testSize = 100;
const maxReplications = 100;
const gibbsIterations = 75;
const gibbsBurnIn = 35;
const gridPoints = 111;
const xGrid = Array.from({length: gridPoints}, (_, i) =>
  mixtureDomain[0] + (mixtureDomain[1] - mixtureDomain[0]) * (i / (gridPoints - 1))
);

const random = d3.randomLcg(620641);
const stdNormal = d3.randomNormal.source(random)(0, 1);
const makeRaw = n => Array.from({length: n}, () => ({u: random(), z: stdNormal()}));
const testRaw = makeRaw(testSize);
const trainRaws = Array.from({length: maxReplications}, () => makeRaw(trainSize));

function simulate({k, separation, replications}) {
  const truthSpec = trueMixtureSpec(k, separation);
  const test = drawMixtureFromRaw(testRaw, truthSpec);
  const truthCurve = xGrid.map(x => ({x, y: mixtureDensity(x, truthSpec)}));

  const fits = trainRaws.slice(0, replications).map((raw, idx) => {
    const train = drawMixtureFromRaw(raw, truthSpec);
    const single = fitSingleNormal(train);
    const repRng = d3.randomLcg(620641 + (idx + 1) * 97);
    const states = runGibbsMixture(train, k, gibbsIterations, repRng, {ordered: true, initMode: 'quantile'});
    const mixture = posteriorMeanMixture(states, gibbsBurnIn);
    return {
      single: {
        testLL: mixtureLogLikelihood(test, single) / test.length,
        curve: xGrid.map(x => ({x, y: mixtureDensity(x, single)}))
      },
      mixture: {
        testLL: mixtureLogLikelihood(test, mixture) / test.length,
        curve: xGrid.map(x => ({x, y: mixtureDensity(x, mixture)}))
      }
    };
  });
  return {k, separation, truthCurve, fits};
}

self.onmessage = ({data}) => {
  try {
    self.postMessage({id: data.id, ...simulate(data)});
  } catch {
    self.postMessage({id: data.id, error: true});
  }
};
