import {batchesPerRound, imageSide, partitionClients, roundLimits, weightPixels} from './fedavg-math.mjs?v=fd74b1af52b5';
import {math} from './math.mjs?v=fd74b1af52b5';

const {d3, Plot} = window;
const element = name => document.getElementById('fed-' + name);
const lab = document.getElementById('federated-learning');
const clientInput = element('clients');
const roundInput = element('rounds');
Object.assign(roundInput, {min: roundLimits.min, max: roundLimits.max, value: roundLimits.initial});
const radios = [...document.querySelectorAll('[name="fed-mode"]')];
const live = element('live');
const pause = element('pause');
const step = element('step');
const reset = element('reset');
const status = element('status');
const accuracyChart = element('accuracy');
const distances = element('distances');
const clientNodes = element('network-clients');
const networkLinks = element('links');
const serverStage = element('server-stage');
const percent = value => (value * 100).toFixed(1) + '%';
const mode = () => radios.find(radio => radio.checked).value;
const budget = () => +roundInput.value;
const latest = () => history.at(-1);
const defaultDistance = distances.innerHTML;
const shareLabel = d3.format('.1~%');
const clientColors = ['var(--posterior)', 'var(--prior)', 'var(--evidence)', '#506c85', '#786131'];
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const weightPositions = [15.7, 50, 84.3];
const weightConnections = weightPositions.flatMap(y => weightPositions.map(to =>
  `M4 ${y} 50 ${to} M50 ${y} 96 ${to}`)).join(' ');
const weightMarkup = `<svg class="fed-weight-links" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
  <path d="${weightConnections}" vector-effect="non-scaling-stroke"/>
  ${weightPositions.map(y => `<circle cx="4" cy="${y}" r="1.7"/><circle cx="96" cy="${y}" r="1.7"/>`).join('')}
</svg>` + weightPixels.map(([row, column], index) =>
  `<span class="fed-weight-node" title="Digit 0 weight for pixel row ${row}, column ${column}">${math(`w_${index + 1}`)}<output>–</output></span>`).join('');
element('server-weights').innerHTML = weightMarkup;
const serverWeightOutputs = element('server-weights').querySelectorAll('output');
const signed = d3.format('+.3f');
const feedback = {
  iid: 'IID gives each client a similar mix of digits. Look for fast gains and relatively small distances between the fitted client models and the server.',
  mild: 'Some digits are more common on particular clients. Check whether their local models move farther away from the new server model.',
  strong: 'Clients specialize in different digits. Compare how far their local models drift and how well they classify the shared test set. The aggregated model can still improve as the clients contribute complementary information.'
};

let worker;
let runId = 0;
let ready = false;
let pending = false;
let running = false;
let timer;
let frame;
let history = [];
let chartWidth;
let previews = [];
let packets = [];
let exchangeTimers = [];

function updateButtons() {
  const busy = pending || running;
  const finished = latest()?.round === budget();
  live.disabled = step.disabled = !ready || busy || finished;
  pause.disabled = !running;
  reset.disabled = false;
  for (const control of [clientInput, roundInput, ...radios]) control.disabled = busy;
}

function drawDistributions() {
  const clients = partitionClients(+clientInput.value, mode());
  element('distribution').innerHTML = `<div class="fed-client-grid fed-label-grid" style="--fed-client-count:${clients.length}">${clients.map(({rows, counts}, index) => {
    const shares = counts.map(count => count / rows.length);
    const labels = shares.map((share, digit) => `Digit ${digit}: ${shareLabel(share)}`);
    return `<div class="fed-distribution-client">
      <figure class="fed-label-card">
        <figcaption>Client ${index + 1}</figcaption>
        <div class="fed-label-columns" role="img" aria-label="Client ${index + 1} label shares. ${labels.join(', ')}">
          ${shares.map((share, digit) => `<div class="fed-digit-column fed-digit-${digit}" style="--fed-share:${share * 100}%">
            <div class="fed-digit-track"><span class="fed-digit-bar"></span><span class="fed-digit-percent">${shareLabel(share)}</span></div>
            <span class="fed-digit-tick">${digit}</span>
          </div>`).join('')}
        </div>
      </figure>
      <p class="fed-sample-size">Sample size: <strong>${rows.length.toLocaleString('en')}</strong></p>
    </div>`;
  }).join('')}</div>`;
}

function drawNetwork() {
  const count = +clientInput.value;
  const positions = Array.from({length: count}, (_, index) => (index + 0.5) / count * 100);
  clientNodes.style.setProperty('--fed-client-count', count);
  clientNodes.innerHTML = positions.map((_, index) => `<div class="fed-client-node" style="--fed-series:${clientColors[index]}">
    <div class="fed-client-name">
      <svg viewBox="0 0 24 20" aria-hidden="true"><rect x="2" y="2" width="20" height="13" rx="1"/><path d="M8 18h8m-4-3v3"/></svg>
      <strong>Client ${index + 1}</strong>
    </div>
    <div class="fed-weights" role="group" aria-label="Client ${index + 1} layer weights">${weightMarkup}</div>
    <span class="fed-image-label">Target</span>
    <div class="fed-target fed-digit-image"><canvas width="${imageSide}" height="${imageSide}" role="img" aria-label="Target image"></canvas></div>
    <span class="fed-image-label">Prediction</span>
    <div class="fed-preview fed-digit-image"><canvas width="${imageSide}" height="${imageSide}" role="img" aria-label="Prediction preview"></canvas></div>
    <span class="fed-prediction"></span>
  </div>`).join('');
  networkLinks.innerHTML = `<svg viewBox="0 0 100 100" preserveAspectRatio="none">${positions.map(x =>
    `<line x1="50" y1="0" x2="${x}" y2="100" vector-effect="non-scaling-stroke"/>`).join('')}</svg>
    ${positions.map(x => `<span class="fed-packet" data-x="${x}%"></span>`).join('')}`;
  previews = [...clientNodes.children].map(node => ({
    target: node.querySelector('.fed-target canvas'),
    canvas: node.querySelector('.fed-preview canvas'),
    weights: node.querySelectorAll('.fed-weights output'),
    prediction: node.querySelector('.fed-prediction')
  }));
  packets = [...networkLinks.querySelectorAll('.fed-packet')];
}

function drawWeights(outputs, weights) {
  outputs.forEach((output, index) => { output.value = signed(weights[index]); });
}

function drawModelState({serverWeights, clientWeights, predictions, round}) {
  drawWeights(serverWeightOutputs, serverWeights);
  previews.forEach(({weights}, index) => drawWeights(weights, clientWeights[index]));
  drawPredictions(predictions);
  serverStage.textContent = `Global model · Round ${round}`;
}

function clearExchange() {
  exchangeTimers.forEach(clearTimeout);
  exchangeTimers = [];
  for (const packet of packets) packet.getAnimations().forEach(animation => animation.cancel());
}

function animatePackets(upload) {
  for (const packet of packets) {
    const server = {left: '50%', top: '0%'};
    const client = {left: packet.dataset.x, top: '100%'};
    const backgroundColor = upload ? 'var(--evidence)' : 'var(--posterior)';
    packet.animate((upload ? [client, server] : [server, client]).map(position =>
      ({...position, backgroundColor, opacity: 0.9})), {duration: 200});
  }
}

function animateExchange(previous, current) {
  if (reducedMotion.matches) return;
  drawWeights(serverWeightOutputs, previous.serverWeights);
  previews.forEach(({weights}) => drawWeights(weights, previous.serverWeights));
  serverStage.textContent = `Broadcasting · Round ${current.round}`;
  animatePackets(false);
  exchangeTimers = [
    setTimeout(() => {
      previews.forEach(({weights}, index) => drawWeights(weights, current.clientWeights[index]));
      drawPredictions(current.predictions);
      serverStage.textContent = `Receiving updates · Round ${current.round}`;
      animatePackets(true);
    }, 205),
    setTimeout(() => {
      exchangeTimers = [];
      drawModelState(current);
    }, 410)
  ];
}

function drawDigit(canvas, pixels, multiplier = 1) {
  const context = canvas.getContext('2d');
  const image = context.createImageData(canvas.width, canvas.height);
  for (let i = 0; i < pixels.length; i++) {
    const pixel = 255 - pixels[i] * multiplier;
    image.data.set([pixel, pixel, pixel, 255], i * 4);
  }
  context.putImageData(image, 0, 0);
}

function drawPredictions(predictions) {
  predictions.forEach(({digit, label, confidence, trueProbability}, index) => {
    const {canvas, prediction} = previews[index];
    const blur = 3.8 * Math.max(0, Math.min(1, (0.8 - trueProbability) / 0.6));
    const description = `Model probability for the target digit ${label}: ${percent(trueProbability)}.`;
    canvas.style.setProperty('--fed-blur', `${blur}px`);
    canvas.setAttribute('aria-label', description);
    canvas.title = description;
    prediction.textContent = `Predicts ${digit} · ${percent(confidence)}`;
  });
}

function drawExamples(examples) {
  document.querySelectorAll('.fed-examples canvas').forEach((canvas, index) => {
    drawDigit(canvas, examples.subarray(index * 784, (index + 1) * 784));
  });
}

function drawAccuracy() {
  chartWidth = accuracyChart.clientWidth;
  const locals = history.flatMap(({round, local}) =>
    local.map((accuracy, client) => ({round, client, accuracy})));
  accuracyChart.replaceChildren(Plot.plot({
    ariaLabel: 'Accuracy on the shared MNIST test set by communication round',
    width: Math.max(280, chartWidth),
    height: 285,
    marginLeft: 54,
    x: {domain: [0, budget()], label: 'Communication round', ticks: 6},
    y: {domain: [0, 1], label: 'Test accuracy', tickFormat: '.0%', grid: true},
    color: {domain: d3.range(+clientInput.value), range: clientColors},
    marks: [
      Plot.ruleY([0.2], {stroke: 'var(--muted)', strokeDasharray: '1,4', strokeOpacity: 0.5}),
      Plot.lineY(locals, {x: 'round', y: 'accuracy', stroke: 'client', strokeWidth: 1.75}),
      Plot.lineY(history, {x: 'round', y: 'accuracy', stroke: 'var(--ink)', strokeWidth: 2.5, strokeDasharray: '7,4'}),
      Plot.dot(latest() ? [latest()] : [], {x: 'round', y: 'accuracy', fill: 'var(--ink)', r: 3.5})
    ]
  }));
}

function renderRound() {
  frame = undefined;
  const current = latest();
  element('round').textContent = `Round ${current?.round ?? 0} / ${budget()}`;
  element('accuracy-value').innerHTML = current ? `<li class="fed-overall">Overall ${percent(current.accuracy)}</li>
    ${current.local.map((value, index) => `<li style="--fed-series:${clientColors[index]}">Client ${index + 1} ${percent(value)}</li>`).join('')}` : '';
  if (current && !exchangeTimers.length) drawModelState(current);
  distances.innerHTML = current?.round ? `<dl>
    ${current.drift.map((value, i) => `<div><dt>Client ${i + 1} to server</dt><dd>${value.toFixed(3)}</dd></div>`).join('')}
    <div class="fed-server-move"><dt>Server change from last round</dt><dd>${current.serverMove.toFixed(3)}</dd></div>
  </dl>` : defaultDistance;
  const earlier = history[Math.max(0, history.length - 6)];
  const delta = current?.round ? (current.accuracy - earlier.accuracy) * 100 : 0;
  const change = current?.round
    ? ` Server accuracy changed by ${delta >= 0 ? '+' : '−'}${Math.abs(delta).toFixed(1)} percentage points from round ${earlier.round} to round ${current.round}.`
    : '';
  element('takeaway').textContent = feedback[mode()] + change;
  drawAccuracy();
}

function queueRender() {
  frame ??= requestAnimationFrame(renderRound);
}

function receive({data}) {
  if (data.runId !== runId) return;
  pending = false;
  if (data.type === 'error') {
    ready = false;
    running = false;
    status.textContent = data.message + ' Select Reset to try again.';
    updateButtons();
    return;
  }
  const previous = latest();
  history.push(data.metrics);
  if (data.type === 'ready') {
    ready = true;
    drawExamples(data.examples);
    data.clientImages.forEach((pixels, index) => {
      const {canvas, target} = previews[index];
      drawDigit(target, pixels, 255);
      drawDigit(canvas, pixels, 255);
      target.setAttribute('aria-label', `Target digit ${data.metrics.predictions[index].label}`);
    });
    status.textContent = 'Ready to train.';
  } else {
    if (running) animateExchange(previous, data.metrics);
    if (data.metrics.round === budget()) {
      running = false;
      status.textContent = 'Training complete.';
    } else if (running) {
      timer = setTimeout(requestRound, 620);
    } else {
      status.textContent = `Stopped at round ${data.metrics.round}.`;
    }
  }
  updateButtons();
  queueRender();
}

function configure() {
  clearExchange();
  clearTimeout(timer);
  runId++;
  ready = pending = false;
  running = false;
  history = [];
  element('clients-value').value = clientInput.value;
  element('rounds-value').value = roundInput.value;
  element('local-batches').value = batchesPerRound(budget());
  status.textContent = 'Preparing the training split…';
  serverStage.textContent = 'Global model';
  serverWeightOutputs.forEach(output => { output.value = '–'; });
  drawDistributions();
  drawNetwork();
  updateButtons();
  queueRender();
  if (!worker) {
    const url = new URL('./fedavg-worker.mjs', import.meta.url);
    url.search = new URL(import.meta.url).search;
    worker = new Worker(url, {type: 'module'});
    worker.onmessage = receive;
    worker.onerror = () => {
      worker.terminate();
      worker = undefined;
      receive({data: {type: 'error', runId, message: 'The training worker could not start.'}});
    };
  }
  worker.postMessage({type: 'configure', runId, clientCount: +clientInput.value, mode: mode(), roundBudget: budget()});
}

function requestRound() {
  clearExchange();
  const round = latest().round + 1;
  pending = true;
  if (!running) status.textContent = `Training round ${round}…`;
  worker.postMessage({type: 'round', runId, round});
  updateButtons();
}

function play() {
  running = true;
  status.textContent = 'Playing one communication round at a time…';
  requestRound();
}

live.addEventListener('click', play);
step.addEventListener('click', requestRound);
reset.addEventListener('click', configure);
pause.addEventListener('click', () => {
  clearTimeout(timer);
  running = false;
  status.textContent = pending ? 'Pausing after the current round…' : `Paused at round ${latest().round}.`;
  updateButtons();
});
clientInput.addEventListener('input', configure);
roundInput.addEventListener('input', configure);
for (const radio of radios) radio.addEventListener('change', configure);
new ResizeObserver(() => {
  if (lab.open && accuracyChart.clientWidth !== chartWidth) queueRender();
}).observe(accuracyChart);

function openLab() {
  if (!lab.open) return;
  lab.removeEventListener('toggle', openLab);
  configure();
}

lab.addEventListener('toggle', openLab);
openLab();
