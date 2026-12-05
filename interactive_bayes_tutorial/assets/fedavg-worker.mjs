import {accuracy, batchesPerRound, displayedWeights, fitRound, initialParameters, partitionClients, predictExample, readMnistSubset, representativeImages} from './fedavg-math.mjs?v=cac5f4cf0ba4';

let dataset;
let currentRun;
let clients;
let examples;
let weights;
let localUpdates;

async function loadDataset() {
  const response = await fetch(new URL('./mnist-0-4-v1.bin', import.meta.url));
  if (!response.ok) throw new Error('The MNIST subset could not be loaded.');
  return readMnistSubset(await response.arrayBuffer());
}

self.onmessage = async ({data}) => {
  const {type, runId} = data;
  try {
    if (type === 'configure') {
      currentRun = runId;
      dataset ??= loadDataset();
      const mnist = await dataset;
      if (runId !== currentRun) return;
      clients = partitionClients(data.clientCount, data.mode);
      examples = representativeImages(mnist.train, clients);
      localUpdates = batchesPerRound(data.roundBudget);
      weights = initialParameters();
      const initialAccuracy = accuracy(weights, mnist.test);
      const serverWeights = displayedWeights(weights);
      self.postMessage({
        type: 'ready', runId, examples: mnist.examples,
        clientImages: examples.map(({pixels}) => pixels),
        metrics: {
          round: 0,
          accuracy: initialAccuracy,
          local: clients.map(() => initialAccuracy),
          serverWeights,
          clientWeights: clients.map(() => serverWeights),
          predictions: examples.map(example => predictExample(weights, mnist.train, example))
        }
      });
    } else if (runId === currentRun) {
      const result = fitRound(await dataset, weights, clients, data.round, examples, localUpdates);
      weights = result.weights;
      self.postMessage({type: 'round', runId, metrics: result.metrics});
    }
  } catch (error) {
    if (type === 'configure') dataset = undefined;
    self.postMessage({type: 'error', runId, message: error.message});
  }
};
