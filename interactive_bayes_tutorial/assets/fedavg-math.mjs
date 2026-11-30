export const classCount = 5;
export const trainPerLabel = 1000;
export const testPerLabel = 250;
export const imageSide = 14;
export const roundLimits = {min: 10, max: 70, initial: 50};
export const weightPixels = [[5, 5], [7, 7], [10, 10]];
const imageSize = imageSide * imageSide;
const originalImageSize = 28 * 28;
const modelWidth = imageSize + 1;
const batchSize = 32;
const trainingBatches = 100;
const nextSeed = seed => (Math.imul(1664525, seed) + 1013904223) >>> 0;

export function batchesPerRound(roundBudget) {
  return Math.max(2, Math.ceil(trainingBatches / roundBudget));
}

export function readMnistSubset(buffer) {
  const bytes = new Uint8Array(buffer);
  const trainEnd = classCount * trainPerLabel * imageSize;
  const testEnd = trainEnd + classCount * testPerLabel * imageSize;
  if (bytes.length !== testEnd + 3 * originalImageSize) throw new Error('The MNIST subset is incomplete.');
  return {
    train: Float32Array.from(bytes.subarray(0, trainEnd), pixel => pixel / 255),
    test: Float32Array.from(bytes.subarray(trainEnd, testEnd), pixel => pixel / 255),
    examples: bytes.slice(testEnd)
  };
}

export function partitionClients(clientCount, mode) {
  const ownerShare = {iid: 0, mild: 0.48, strong: 0.90}[mode];
  const clients = Array.from({length: clientCount}, () => ({
    rows: [], counts: Array(classCount).fill(0)
  }));
  for (let label = 0; label < classCount; label++) {
    const owner = label === 0 ? 0 : 1 + (label - 1) % (clientCount - 1);
    let first = 0;
    let share = 0;
    for (const [index, client] of clients.entries()) {
      share += mode === 'iid' ? 1 / clientCount :
        index === owner ? ownerShare : (1 - ownerShare) / (clientCount - 1);
      const end = Math.round(share * trainPerLabel);
      client.counts[label] = end - first;
      for (let row = first; row < end; row++) client.rows.push(label * trainPerLabel + row);
      first = end;
    }
  }
  return clients;
}

export function initialParameters() {
  let seed = 6206;
  return Float64Array.from({length: classCount * modelWidth}, () => {
    seed = nextSeed(seed);
    return (seed / 4294967296 * 2 - 1) * 0.16;
  });
}

export function displayedWeights(weights) {
  return weightPixels.map(([row, column]) => weights[(row - 1) * imageSide + column - 1]);
}

function predictScores(weights, features, row, scores) {
  let best = 0;
  const start = row * imageSize;
  for (let label = 0; label < classCount; label++) {
    const base = label * modelWidth;
    let score = weights[base + imageSize];
    for (let p = 0; p < imageSize; p++) score += weights[base + p] * features[start + p];
    scores[label] = score;
    if (score > scores[best]) best = label;
  }
  return best;
}

export function accuracy(weights, test) {
  const scores = new Float64Array(classCount);
  const sampleSize = classCount * testPerLabel;
  let correct = 0;
  for (let row = 0; row < sampleSize; row++) {
    const predicted = predictScores(weights, test, row, scores);
    if (predicted === Math.floor(row / testPerLabel)) correct++;
  }
  return correct / sampleSize;
}

export function representativeImages(train, clients) {
  return clients.map(({rows, counts}, index) => {
    let label = index;
    for (const [digit, count] of counts.entries()) {
      if (count > counts[label]) label = digit;
    }
    const candidates = rows.filter(row => Math.floor(row / trainPerLabel) === label);
    const mean = new Float64Array(imageSize);
    for (const row of candidates) {
      for (let p = 0; p < imageSize; p++) mean[p] += train[row * imageSize + p] / candidates.length;
    }
    let row = candidates[0];
    let closest = Infinity;
    for (const candidate of candidates) {
      const gap = distance(mean, train.subarray(candidate * imageSize, (candidate + 1) * imageSize));
      if (gap < closest) {
        row = candidate;
        closest = gap;
      }
    }
    return {row, label, pixels: train.slice(row * imageSize, (row + 1) * imageSize)};
  });
}

function probabilities(scores, max) {
  let total = 0;
  for (let k = 0; k < classCount; k++) {
    scores[k] = Math.exp(scores[k] - max);
    total += scores[k];
  }
  for (let k = 0; k < classCount; k++) scores[k] /= total;
}

export function predictExample(weights, train, {row, label}) {
  const scores = new Float64Array(classCount);
  const digit = predictScores(weights, train, row, scores);
  probabilities(scores, scores[digit]);
  return {digit, label, confidence: scores[digit], trueProbability: scores[label]};
}

function fitClient(global, train, rows, seed, learningRate, localUpdates) {
  const weights = global.slice();
  const gradients = new Float64Array(weights.length);
  const scores = new Float64Array(classCount);
  const order = rows.slice();
  for (let i = order.length - 1; i > 0; i--) {
    seed = nextSeed(seed);
    const j = Math.floor(seed / 4294967296 * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  for (let start = 0; start < localUpdates * batchSize; start += batchSize) {
    gradients.fill(0);
    for (let i = start; i < start + batchSize; i++) {
      const row = order[i];
      const label = Math.floor(row / trainPerLabel);
      const best = predictScores(weights, train, row, scores);
      probabilities(scores, scores[best]);
      for (let k = 0; k < classCount; k++) {
        const error = scores[k] - (k === label);
        const base = k * modelWidth;
        for (let p = 0; p < imageSize; p++) {
          gradients[base + p] += error * train[row * imageSize + p];
        }
        gradients[base + imageSize] += error;
      }
    }
    const step = learningRate / batchSize;
    for (let p = 0; p < weights.length; p++) weights[p] -= step * gradients[p];
  }
  return weights;
}

export function averageParameters(updates, sampleSizes) {
  const average = new Float64Array(updates[0].length);
  const total = sampleSizes.reduce((sum, size) => sum + size, 0);
  for (const [index, update] of updates.entries()) {
    const weight = sampleSizes[index] / total;
    for (let p = 0; p < average.length; p++) average[p] += weight * update[p];
  }
  return average;
}

function distance(a, b) {
  let squared = 0;
  for (let p = 0; p < a.length; p++) squared += (a[p] - b[p]) ** 2;
  return Math.sqrt(squared);
}

export function fitRound(dataset, global, clients, round, examples, localUpdates) {
  const completed = round * localUpdates;
  const warmup = Math.min(1, (completed / 48) ** 2);
  const cooldown = Math.max(0, Math.min(1, (trainingBatches - completed) / 24));
  const learningRate = 0.02 + (0.02 + 0.48 * warmup) * cooldown;
  const updates = clients.map(({rows}, index) =>
    fitClient(global, dataset.train, rows, 6206 + round * 31 + index, learningRate, localUpdates));
  const weights = averageParameters(updates, clients.map(({rows}) => rows.length));
  return {
    weights,
    metrics: {
      round,
      accuracy: accuracy(weights, dataset.test),
      local: updates.map(model => accuracy(model, dataset.test)),
      serverWeights: displayedWeights(weights),
      clientWeights: updates.map(displayedWeights),
      predictions: updates.map((model, index) => predictExample(model, dataset.train, examples[index])),
      drift: updates.map(model => distance(model, weights)),
      serverMove: distance(weights, global)
    }
  };
}
